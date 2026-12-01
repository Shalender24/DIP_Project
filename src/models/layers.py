"""Neural network building blocks and interaction layers for GNN weather forecasting."""

from typing import Optional, List
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Multi-Layer Perceptron with SiLU activations and optional LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        use_layer_norm: bool = True,
        activation: type = nn.SiLU,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        curr_dim = in_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(curr_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(activation())
            curr_dim = hidden_dim

        layers.append(nn.Linear(curr_dim, out_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(out_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def create_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int = 2,
    use_layer_norm: bool = True,
) -> nn.Module:
    """Factory creating an MLP with SiLU activations and optional LayerNorm."""
    return MLP(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        num_layers=num_layers,
        use_layer_norm=use_layer_norm,
    )


class InteractionLayer(nn.Module):
    """Graph Interaction Layer for bipartite and mesh-to-mesh message passing.

    Implements:
        1. Edge message: m_{s->r} = MLP_e([h_s, h_r, e_{sr}])
        2. Aggregation: agg_r = sum_{s in N(r)} m_{s->r}
        3. Node update: h_r' = h_r + MLP_n([h_r, agg_r])
    """

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        edge_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.edge_mlp = MLP(
            in_dim=src_dim + dst_dim + edge_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=2,
            use_layer_norm=use_layer_norm,
        )
        self.node_mlp = MLP(
            in_dim=dst_dim + hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=2,
            use_layer_norm=use_layer_norm,
        )
        self.has_residual = (dst_dim == out_dim)

    def forward(
        self,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for message passing.

        Args:
            src_nodes: Source node features of shape (B, N_src, src_dim).
            dst_nodes: Destination node features of shape (B, N_dst, dst_dim).
            edge_index: Edge index tensor of shape (2, E).
            edge_feat: Static edge features of shape (E, edge_dim).

        Returns:
            Updated destination node features of shape (B, N_dst, out_dim).
        """
        B = src_nodes.size(0)
        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        # Gather node features along edges: shape (B, E, dim)
        src_e = src_nodes[:, src_idx, :]
        dst_e = dst_nodes[:, dst_idx, :]

        if edge_feat.dim() == 2:
            e_feat = edge_feat.unsqueeze(0).expand(B, -1, -1)
        else:
            e_feat = edge_feat

        # Compute edge messages
        edge_in = torch.cat([src_e, dst_e, e_feat], dim=-1)
        msg = self.edge_mlp(edge_in)

        # Sum aggregation into destination nodes
        agg = torch.zeros(
            B, dst_nodes.size(1), msg.size(-1),
            device=msg.device, dtype=msg.dtype
        )
        agg.index_add_(1, dst_idx, msg)

        # Node update
        node_in = torch.cat([dst_nodes, agg], dim=-1)
        update = self.node_mlp(node_in)

        if self.has_residual:
            return dst_nodes + update
        return update
