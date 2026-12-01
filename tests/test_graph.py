"""Unit tests for spherical geometry and icosahedral mesh generation."""

import numpy as np
import torch
from pathlib import Path
from src.graph.build_mesh import (
    generate_icosahedron,
    subdivide_icosahedron,
    build_grid_nodes,
    build_and_cache_mesh,
)
from src.common.geometry import lat_weights, latlon_to_cartesian


def test_icosahedron_topology():
    """Verify regular icosahedron has exactly 12 vertices and 20 faces."""
    vertices, faces = generate_icosahedron()
    assert vertices.shape == (12, 3)
    assert faces.shape == (20, 3)

    # Check unit sphere projection
    norms = np.linalg.norm(vertices, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_lat_weights():
    """Verify latitude weights normalize to mean 1.0."""
    lats = np.linspace(-90, 90, 64)
    w = lat_weights(lats)
    assert len(w) == 64
    assert np.all(w >= 0.0)
    assert np.isclose(np.mean(w), 1.0)


def test_subdivide_icosahedron_l4():
    """Verify level 4 refined icosahedron has 2,562 nodes on unit sphere."""
    base_v, base_f = generate_icosahedron()
    mesh_v, mesh_f, mesh_e = subdivide_icosahedron(base_v, base_f, levels=4, multimesh=True)

    assert len(mesh_v) == 2562
    norms = np.linalg.norm(mesh_v, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    # Verify edge indices are valid
    assert mesh_e.shape[0] == 2
    assert mesh_e.min() == 0
    assert mesh_e.max() == 2561

    # Verify no self-loops
    assert not np.any(mesh_e[0] == mesh_e[1])


def test_grid_nodes_geometry():
    """Verify 64x128 grid geometry is on unit sphere."""
    grid_xyz, grid_lat, grid_lon = build_grid_nodes(64, 128)
    assert len(grid_xyz) == 8192
    assert len(grid_lat) == 8192
    assert len(grid_lon) == 8192

    norms = np.linalg.norm(grid_xyz, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_cached_graph_connectivity():
    """Verify cached Level 4 graph connectivity and lack of isolated nodes."""
    graph_path = Path("data/graphs/mesh_L4.pt")
    if not graph_path.exists():
        graph_path = build_and_cache_mesh(mesh_level=4)

    graph = torch.load(graph_path, weights_only=True)

    # Check shapes
    assert graph["mesh_pos"].shape == (2562, 3)
    assert graph["grid_pos"].shape == (8192, 3)
    assert graph["mesh_node_feat"].shape == (2562, 4)
    assert graph["grid_node_feat"].shape == (8192, 4)

    g2m_idx = graph["g2m_edge_index"].numpy()
    m2g_idx = graph["m2g_edge_index"].numpy()
    mesh_idx = graph["mesh_edge_index"].numpy()

    # Verify ranges
    assert g2m_idx[0].min() >= 0 and g2m_idx[0].max() < 8192
    assert g2m_idx[1].min() >= 0 and g2m_idx[1].max() < 2562

    assert m2g_idx[0].min() >= 0 and m2g_idx[0].max() < 2562
    assert m2g_idx[1].min() >= 0 and m2g_idx[1].max() < 8192

    # Verify every grid node connects to >= 3 mesh nodes in G->M
    g2m_degrees = np.bincount(g2m_idx[0], minlength=8192)
    assert np.all(g2m_degrees >= 3), f"Minimum G2M degree is {g2m_degrees.min()} < 3"

    # Verify no isolated mesh nodes in G->M
    connected_mesh_nodes = set(g2m_idx[1])
    assert len(connected_mesh_nodes) == 2562, "Found isolated mesh nodes in G->M!"

    # Verify every grid node receives >= 3 mesh inputs in M->G
    m2g_degrees = np.bincount(m2g_idx[1], minlength=8192)
    assert np.all(m2g_degrees >= 3), f"Minimum M2G degree is {m2g_degrees.min()} < 3"

    # Verify no isolated mesh nodes in Mesh->Mesh
    mesh_degrees = np.bincount(mesh_idx[0], minlength=2562)
    assert np.all(mesh_degrees > 0), "Found isolated mesh nodes in Mesh->Mesh!"

    # Verify edge features have no NaNs
    for feat_key in ["mesh_edge_feat", "g2m_edge_feat", "m2g_edge_feat"]:
        feat = graph[feat_key]
        assert not torch.isnan(feat).any()
        assert not torch.isinf(feat).any()
