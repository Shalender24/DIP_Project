"""Icosahedral spherical mesh generation and bipartite grid-mesh graph construction."""

import logging
from pathlib import Path
from typing import Dict, Any, Tuple, List, Set, Optional
import numpy as np
import torch
from scipy.spatial import cKDTree

from src.common.geometry import latlon_to_cartesian

logger = logging.getLogger(__name__)


def generate_icosahedron() -> Tuple[np.ndarray, np.ndarray]:
    """Generate 12 vertices and 20 triangular faces of a regular icosahedron."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    vertices = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]
    ], dtype=np.float32)
    # Normalize vertices to unit sphere
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)

    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
    ], dtype=np.int64)

    return vertices, faces


def subdivide_icosahedron(
    base_vertices: np.ndarray,
    base_faces: np.ndarray,
    levels: int = 4,
    multimesh: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide icosahedron faces recursively to create refined spherical mesh.

    Args:
        base_vertices: Base icosahedron vertices (12, 3).
        base_faces: Base icosahedron triangular faces (20, 3).
        levels: Refinement levels (level 4 yields 2,562 vertices).
        multimesh: If True, include edges from all intermediate refinement levels.

    Returns:
        vertices: Final vertices on unit sphere (N_mesh, 3).
        faces: Final triangular faces (F_mesh, 3).
        edge_index: Bidirectional mesh edges of shape (2, E_mesh).
    """
    vertices = list(base_vertices)
    faces = list(base_faces)
    edge_midpoints: Dict[Tuple[int, int], int] = {}

    all_level_edges: Set[Tuple[int, int]] = set()

    def get_undirected_edges(face_list: List[Any]) -> Set[Tuple[int, int]]:
        edges = set()
        for f in face_list:
            edges.add((min(f[0], f[1]), max(f[0], f[1])))
            edges.add((min(f[1], f[2]), max(f[1], f[2])))
            edges.add((min(f[2], f[0]), max(f[2], f[0])))
        return edges

    if multimesh:
        all_level_edges.update(get_undirected_edges(faces))

    for lvl in range(levels):
        new_faces: List[List[int]] = []

        def get_midpoint(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key in edge_midpoints:
                return edge_midpoints[key]
            mid = (vertices[i] + vertices[j]) / 2.0
            mid /= np.linalg.norm(mid)
            idx = len(vertices)
            vertices.append(mid)
            edge_midpoints[key] = idx
            return idx

        for a, b, c in faces:
            ab = get_midpoint(a, b)
            bc = get_midpoint(b, c)
            ca = get_midpoint(c, a)

            new_faces.append([a, ab, ca])
            new_faces.append([b, bc, ab])
            new_faces.append([c, ca, bc])
            new_faces.append([ab, bc, ca])

        faces = new_faces
        if multimesh:
            all_level_edges.update(get_undirected_edges(faces))

    if not multimesh:
        all_level_edges = get_undirected_edges(faces)

    # Convert undirected edges to bidirectional directed edges
    directed_edges: List[Tuple[int, int]] = []
    for u, v in all_level_edges:
        directed_edges.append((u, v))
        directed_edges.append((v, u))

    mesh_vertices = np.array(vertices, dtype=np.float32)
    mesh_faces = np.array(faces, dtype=np.int64)
    mesh_edges = np.array(directed_edges, dtype=np.int64).T  # Shape: (2, E)

    return mesh_vertices, mesh_faces, mesh_edges


def build_grid_nodes(n_lat: int = 121, n_lon: int = 240) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate equiangular grid coordinates and node features.

    Handles both standard grids with poles (e.g. 181x360, where lats include +/-90)
    and cell-center offset grids (e.g. 64x128).

    Returns:
        grid_xyz: 3D Cartesian coordinates (N_grid, 3) on unit sphere.
        grid_lat: Latitudes in degrees (N_grid,).
        grid_lon: Longitudes in degrees (N_grid,).
    """
    if n_lat % 2 == 1:
        # Standard equiangular grid with poles (e.g. 181 from -90 to +90)
        lats = np.linspace(-90.0, 90.0, n_lat, dtype=np.float32)
    else:
        # Half-grid offset matching conservative cell-center grid (e.g. 64)
        lats = np.linspace(-90 + 90.0 / n_lat, 90 - 90.0 / n_lat, n_lat, dtype=np.float32)
    lons = np.linspace(0, 360 - 360.0 / n_lon, n_lon, dtype=np.float32)

    grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
    grid_lat_flat = grid_lat.ravel()
    grid_lon_flat = grid_lon.ravel()

    grid_xyz = latlon_to_cartesian(grid_lat_flat, grid_lon_flat, radius=1.0).astype(np.float32)
    return grid_xyz, grid_lat_flat, grid_lon_flat


def compute_node_features(xyz: np.ndarray) -> np.ndarray:
    """Compute spherical sin/cos positional features from Cartesian unit vectors.

    Features: [sin(lat), cos(lat), sin(lon), cos(lon)].
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    # lat = arcsin(z)
    sin_lat = z
    cos_lat = np.sqrt(np.clip(1.0 - z ** 2, 0.0, 1.0))
    # lon = arctan2(y, x)
    lon_rad = np.arctan2(y, x)
    sin_lon = np.sin(lon_rad)
    cos_lon = np.cos(lon_rad)

    return np.stack([sin_lat, cos_lat, sin_lon, cos_lon], axis=-1).astype(np.float32)


def compute_edge_features(
    sender_xyz: np.ndarray,
    receiver_xyz: np.ndarray,
    edge_index: np.ndarray,
    normalizing_length: float,
) -> np.ndarray:
    """Compute relative displacement vector and Euclidean distance edge features.

    Features: [dx / d_norm, dy / d_norm, dz / d_norm, dist / d_norm].
    """
    src_idx = edge_index[0]
    dst_idx = edge_index[1]

    displacement = receiver_xyz[dst_idx] - sender_xyz[src_idx]
    dist = np.linalg.norm(displacement, axis=-1, keepdims=True)

    norm_disp = displacement / normalizing_length
    norm_dist = dist / normalizing_length

    return np.concatenate([norm_disp, norm_dist], axis=-1).astype(np.float32)


def build_bipartite_graphs(
    grid_xyz: np.ndarray,
    mesh_xyz: np.ndarray,
    mean_mesh_edge_len: float,
    k_m2g: int = 4,
    radius_scale: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct Grid->Mesh and Mesh->Grid bipartite edges.

    Args:
        grid_xyz: (N_grid, 3) coordinates.
        mesh_xyz: (N_mesh, 3) coordinates.
        mean_mesh_edge_len: Mean edge length of refined mesh.
        k_m2g: Number of nearest mesh nodes per grid node for Mesh->Grid.
        radius_scale: Multiplier for G->M radius query.

    Returns:
        g2m_edge_index: (2, E_g2m) edges from Grid to Mesh.
        m2g_edge_index: (2, E_m2g) edges from Mesh to Grid.
    """
    mesh_tree = cKDTree(mesh_xyz)
    radius = radius_scale * mean_mesh_edge_len

    # --- Grid -> Mesh ---
    g2m_src: List[int] = []
    g2m_dst: List[int] = []

    # Query mesh neighbors within radius for each grid node
    ball_neighbors = mesh_tree.query_ball_point(grid_xyz, r=radius)
    for g_idx, mesh_indices in enumerate(ball_neighbors):
        # Guarantee at least 3 connections even near poles
        if len(mesh_indices) < 3:
            _, mesh_indices = mesh_tree.query(grid_xyz[g_idx], k=3)
            mesh_indices = list(mesh_indices)
        for m_idx in mesh_indices:
            g2m_src.append(g_idx)
            g2m_dst.append(m_idx)

    # Ensure every mesh node receives at least 1 grid connection
    connected_mesh_nodes = set(g2m_dst)
    if len(connected_mesh_nodes) < len(mesh_xyz):
        grid_tree = cKDTree(grid_xyz)
        for m_idx in range(len(mesh_xyz)):
            if m_idx not in connected_mesh_nodes:
                _, nearest_g = grid_tree.query(mesh_xyz[m_idx], k=1)
                g2m_src.append(int(nearest_g))
                g2m_dst.append(m_idx)

    g2m_edge_index = np.array([g2m_src, g2m_dst], dtype=np.int64)

    # --- Mesh -> Grid ---
    # For every grid node, connect from its k_m2g nearest mesh nodes
    _, m2g_nearest = mesh_tree.query(grid_xyz, k=k_m2g)
    m2g_src: List[int] = []
    m2g_dst: List[int] = []
    for g_idx, nbrs in enumerate(m2g_nearest):
        for m_idx in nbrs:
            m2g_src.append(int(m_idx))
            m2g_dst.append(g_idx)

    m2g_edge_index = np.array([m2g_src, m2g_dst], dtype=np.int64)

    return g2m_edge_index, m2g_edge_index


def build_and_cache_mesh(
    mesh_level: int = 5,
    n_lat: Optional[int] = None,
    n_lon: Optional[int] = None,
    cache_dir: str = "data/graphs",
    multimesh: bool = True,
    k_m2g: int = 4,
    overwrite: bool = False,
) -> Path:
    """Build refined icosahedral mesh and grid bipartite connectivity, caching to disk."""
    if n_lat is None or n_lon is None:
        try:
            from src.common.config import load_config
            cfg = load_config("configs/base.yaml")
            res = cfg.get("data", {}).get("resolution", [121, 240])
            n_lat = n_lat or res[0]
            n_lon = n_lon or res[1]
        except Exception:
            n_lat = n_lat or 121
            n_lon = n_lon or 240

    cache_path = Path(cache_dir) / f"mesh_L{mesh_level}.pt"
    if cache_path.exists() and not overwrite:
        try:
            cached_meta = torch.load(cache_path, weights_only=True)
            if "grid_pos" in cached_meta and cached_meta["grid_pos"].shape[0] == (n_lat * n_lon):
                logger.info(f"Using cached graph at {cache_path} (grid {n_lat}x{n_lon}, {n_lat * n_lon} nodes)")
                return cache_path
            else:
                existing_nodes = cached_meta["grid_pos"].shape[0] if "grid_pos" in cached_meta else "unknown"
                logger.warning(
                    f"Cached graph at {cache_path} has {existing_nodes} grid nodes, but requested grid {n_lat}x{n_lon} "
                    f"requires {n_lat * n_lon} nodes. Rebuilding graph..."
                )
        except Exception as e:
            logger.warning(f"Failed to inspect existing cached graph at {cache_path} ({e}). Rebuilding...")

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating base icosahedron and subdividing to level {mesh_level}...")
    base_v, base_f = generate_icosahedron()
    mesh_xyz, mesh_faces, mesh_edge_index = subdivide_icosahedron(
        base_v, base_f, levels=mesh_level, multimesh=multimesh
    )

    # Compute mean edge length on the refined level for normalization
    # Compute on the finest level edges specifically
    _, _, finest_edge_index = subdivide_icosahedron(
        base_v, base_f, levels=mesh_level, multimesh=False
    )
    disp_finest = mesh_xyz[finest_edge_index[1]] - mesh_xyz[finest_edge_index[0]]
    mean_mesh_edge_len = float(np.mean(np.linalg.norm(disp_finest, axis=-1)))

    logger.info(f"Mesh Level {mesh_level}: {len(mesh_xyz)} nodes, {mesh_edge_index.shape[1]} directed edges.")
    logger.info(f"Mean mesh edge length: {mean_mesh_edge_len:.5f}")

    # Build grid nodes
    grid_xyz, grid_lat, grid_lon = build_grid_nodes(n_lat=n_lat, n_lon=n_lon)
    logger.info(f"Grid: {len(grid_xyz)} nodes ({n_lat}x{n_lon}).")

    # Bipartite graphs
    g2m_edge_index, m2g_edge_index = build_bipartite_graphs(
        grid_xyz, mesh_xyz, mean_mesh_edge_len, k_m2g=k_m2g
    )
    logger.info(f"Grid->Mesh edges: {g2m_edge_index.shape[1]}")
    logger.info(f"Mesh->Grid edges: {m2g_edge_index.shape[1]}")

    # Compute static features
    mesh_node_feat = compute_node_features(mesh_xyz)
    grid_node_feat = compute_node_features(grid_xyz)

    mesh_edge_feat = compute_edge_features(mesh_xyz, mesh_xyz, mesh_edge_index, mean_mesh_edge_len)
    g2m_edge_feat = compute_edge_features(grid_xyz, mesh_xyz, g2m_edge_index, mean_mesh_edge_len)
    m2g_edge_feat = compute_edge_features(mesh_xyz, grid_xyz, m2g_edge_index, mean_mesh_edge_len)

    graph_data = {
        "mesh_pos": torch.from_numpy(mesh_xyz),
        "mesh_node_feat": torch.from_numpy(mesh_node_feat),
        "mesh_edge_index": torch.from_numpy(mesh_edge_index),
        "mesh_edge_feat": torch.from_numpy(mesh_edge_feat),
        "grid_pos": torch.from_numpy(grid_xyz),
        "grid_node_feat": torch.from_numpy(grid_node_feat),
        "g2m_edge_index": torch.from_numpy(g2m_edge_index),
        "g2m_edge_feat": torch.from_numpy(g2m_edge_feat),
        "m2g_edge_index": torch.from_numpy(m2g_edge_index),
        "m2g_edge_feat": torch.from_numpy(m2g_edge_feat),
        "metadata": {
            "mesh_level": mesh_level,
            "multimesh": multimesh,
            "n_mesh_nodes": len(mesh_xyz),
            "n_grid_nodes": len(grid_xyz),
            "n_mesh_edges": mesh_edge_index.shape[1],
            "n_g2m_edges": g2m_edge_index.shape[1],
            "n_m2g_edges": m2g_edge_index.shape[1],
            "mean_mesh_edge_len": mean_mesh_edge_len,
            "k_m2g": k_m2g,
        },
    }

    torch.save(graph_data, cache_path)
    logger.info(f"Saved cached graph to {cache_path}")
    return cache_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.common.config import load_config
    try:
        cfg = load_config("configs/base.yaml")
        mesh_lvl = cfg.get("model", {}).get("mesh_level", 5)
        res = cfg.get("data", {}).get("resolution", [121, 240])
        n_lat, n_lon = res[0], res[1]
    except Exception:
        mesh_lvl, n_lat, n_lon = 5, 121, 240

    logger.info(f"Building mesh graph: Level {mesh_lvl} for grid {n_lat}x{n_lon}...")
    path = build_and_cache_mesh(mesh_level=mesh_lvl, n_lat=n_lat, n_lon=n_lon, overwrite=True)
    print(f"Graph construction complete: {path}")
