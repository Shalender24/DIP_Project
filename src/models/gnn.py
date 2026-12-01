"""Weather Graph Neural Network architecture (Encoder -> Processor -> Decoder)."""

from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch
import torch.nn as nn

from src.models.layers import MLP, InteractionLayer
from src.graph.build_mesh import build_and_cache_mesh


class WeatherGNN(nn.Module):
    """Encoder-Processor-Decoder Graph Neural Network for global weather prediction.

    Follows the Keisler (2022) and GraphCast architecture:
      1. Grid Encoder: Maps (B, C_in, 64, 128) lat-lon grid + static coordinates to mesh latents.
      2. Mesh Processor: Multi-layer message passing on refined icosahedron (Level 4, 2562 nodes).
      3. Grid Decoder: Bipartite mesh-to-grid message passing and linear head to 78 residual channels.

    Controlled comparison guarantee:
      Across C0, C1, and C2, the processor, decoder, and latent dimensions are identical.
      Only the encoder's first linear projection layer changes size to accommodate C_in.
    """

    def __init__(
        self,
        in_channels: int = 156,
        out_channels: int = 78,
        hidden_dim: int = 256,
        processor_layers: int = 6,
        mesh_level: int = 5,
        graph: Optional[Union[Dict[str, torch.Tensor], str, Path]] = None,
        use_checkpointing: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.processor_layers = processor_layers
        self.mesh_level = mesh_level
        self.use_checkpointing = use_checkpointing

        # 1. Grid & Mesh input projections
        # Static grid positional features: [sin(lat), cos(lat), sin(lon), cos(lon)] -> 4 dims
        self.grid_encoder = nn.Linear(in_channels + 4, hidden_dim)
        # Static mesh positional features -> 4 dims
        self.mesh_init = nn.Linear(4, hidden_dim)

        # 2. Encoder: Grid -> Mesh bipartite interaction
        # Edge features: 3D displacement + Euclidean distance -> 4 dims
        self.g2m_layer = InteractionLayer(
            src_dim=hidden_dim,
            dst_dim=hidden_dim,
            edge_dim=4,
            out_dim=hidden_dim,
            hidden_dim=hidden_dim,
            use_layer_norm=True,
        )

        # 3. Processor: Mesh-to-mesh interaction layers
        self.processor = nn.ModuleList([
            InteractionLayer(
                src_dim=hidden_dim,
                dst_dim=hidden_dim,
                edge_dim=4,
                out_dim=hidden_dim,
                hidden_dim=hidden_dim,
                use_layer_norm=True,
            )
            for _ in range(processor_layers)
        ])

        # 4. Decoder: Mesh -> Grid bipartite interaction
        self.m2g_layer = InteractionLayer(
            src_dim=hidden_dim,
            dst_dim=hidden_dim,
            edge_dim=4,
            out_dim=hidden_dim,
            hidden_dim=hidden_dim,
            use_layer_norm=True,
        )

        # 5. Output projection head: hidden_dim -> out_channels
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_channels),
        )

        # Initialize output layer near zero for persistence identity start
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

        # Load or build spherical graph
        if graph is None:
            default_path = Path("data/graphs") / f"mesh_L{mesh_level}.pt"
            if not default_path.exists():
                default_path = build_and_cache_mesh(mesh_level=mesh_level)
            graph_data = torch.load(default_path, weights_only=True)
        elif isinstance(graph, (str, Path)):
            graph_data = torch.load(graph, weights_only=True)
        else:
            graph_data = graph

        self.load_graph(graph_data)

    def load_graph(self, graph_dict: Dict[str, Any]) -> None:
        """Register graph tensors as non-persistent module buffers."""
        buffer_names = [
            "mesh_pos", "mesh_node_feat", "mesh_edge_index", "mesh_edge_feat",
            "grid_pos", "grid_node_feat", "g2m_edge_index", "g2m_edge_feat",
            "m2g_edge_index", "m2g_edge_feat",
        ]
        for name in buffer_names:
            if name in graph_dict:
                tensor = graph_dict[name]
                if not isinstance(tensor, torch.Tensor):
                    tensor = torch.from_numpy(tensor)
                self.register_buffer(name, tensor, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, C_in, 64, 128).

        Returns:
            Residual prediction of shape (B, out_channels, 64, 128).
        """
        B, C, H, W = x.shape
        # 1. Flatten lat-lon grid: (B, C_in, 8192) -> (B, 8192, C_in)
        x_flat = x.view(B, C, H * W).permute(0, 2, 1)

        # 2. Append static positional features and project
        grid_in = torch.cat(
            [x_flat, self.grid_node_feat.unsqueeze(0).expand(B, -1, -1)],
            dim=-1,
        )
        h_grid = self.grid_encoder(grid_in)

        # 3. Initial mesh latent state
        h_mesh_0 = self.mesh_init(self.mesh_node_feat).unsqueeze(0).expand(B, -1, -1)

        # 4. Encoder: Grid -> Mesh
        h_mesh = self.g2m_layer(
            h_grid, h_mesh_0, self.g2m_edge_index, self.g2m_edge_feat
        )

        # 5. Processor: 6 mesh interaction layers
        for layer in self.processor:
            if self.use_checkpointing and self.training:
                h_mesh = torch.utils.checkpoint.checkpoint(
                    layer,
                    h_mesh,
                    h_mesh,
                    self.mesh_edge_index,
                    self.mesh_edge_feat,
                    use_reentrant=False,
                )
            else:
                h_mesh = layer(h_mesh, h_mesh, self.mesh_edge_index, self.mesh_edge_feat)

        # 6. Decoder: Mesh -> Grid
        h_grid_out = self.m2g_layer(
            h_mesh, h_grid, self.m2g_edge_index, self.m2g_edge_feat
        )

        # 7. Output residual head: (B, 8192, out_channels) -> (B, out_channels, 64, 128)
        res_flat = self.out_head(h_grid_out)
        res = res_flat.permute(0, 2, 1).view(B, self.out_channels, H, W)
        return res

    def get_parameter_breakdown(self) -> Dict[str, int]:
        """Compute parameter counts by architectural component."""
        encoder_input_params = sum(p.numel() for p in self.grid_encoder.parameters())
        encoder_mesh_init_params = sum(p.numel() for p in self.mesh_init.parameters())
        encoder_g2m_params = sum(p.numel() for p in self.g2m_layer.parameters())
        encoder_total = encoder_input_params + encoder_mesh_init_params + encoder_g2m_params

        processor_params = sum(p.numel() for p in self.processor.parameters())
        decoder_m2g_params = sum(p.numel() for p in self.m2g_layer.parameters())
        head_params = sum(p.numel() for p in self.out_head.parameters())
        decoder_total = decoder_m2g_params + head_params

        total_params = sum(p.numel() for p in self.parameters())

        return {
            "encoder_input_params": encoder_input_params,
            "encoder_g2m_params": encoder_g2m_params,
            "encoder_total": encoder_total,
            "processor_params": processor_params,
            "decoder_m2g_params": decoder_m2g_params,
            "decoder_head_params": head_params,
            "decoder_total": decoder_total,
            "total_params": total_params,
        }
