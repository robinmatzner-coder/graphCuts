from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _to_directed(edge_index: torch.Tensor, edge_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    reverse = torch.stack([edge_index[1], edge_index[0]], dim=0)
    directed_edges = torch.cat([edge_index, reverse], dim=1)
    directed_weights = torch.cat([edge_weight, edge_weight], dim=0)
    return directed_edges, directed_weights


class DualMessageLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.structural_message = MLP(2 * hidden_dim + 1, hidden_dim, hidden_dim, dropout=dropout)
        self.traffic_message = MLP(2 * hidden_dim + 1, hidden_dim, hidden_dim, dropout=dropout)
        self.update = MLP(3 * hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def _aggregate(
        self,
        node_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        message_network: nn.Module,
    ) -> torch.Tensor:
        src, dst = edge_index
        message_input = torch.cat(
            [node_states[src], node_states[dst], edge_weight.unsqueeze(-1)],
            dim=-1,
        )
        messages = message_network(message_input)
        aggregate = torch.zeros_like(node_states)
        aggregate.index_add_(0, dst, messages)
        return aggregate

    def forward(
        self,
        node_states: torch.Tensor,
        structural_edges: torch.Tensor,
        structural_weights: torch.Tensor,
        traffic_edges: torch.Tensor,
        traffic_weights: torch.Tensor,
    ) -> torch.Tensor:
        structural_messages = self._aggregate(
            node_states,
            structural_edges,
            structural_weights,
            self.structural_message,
        )
        traffic_messages = self._aggregate(
            node_states,
            traffic_edges,
            traffic_weights,
            self.traffic_message,
        )
        updated = self.update(torch.cat([node_states, structural_messages, traffic_messages], dim=-1))
        return self.norm(node_states + updated)


class DualChannelMPNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = MLP(input_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.layers = nn.ModuleList([DualMessageLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        structural_edges: torch.Tensor,
        traffic_edges: torch.Tensor,
        traffic_weights: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encoder(node_features)
        structural_weights = torch.ones(structural_edges.shape[1], device=node_features.device, dtype=node_features.dtype)
        structural_edges, structural_weights = _to_directed(structural_edges, structural_weights)
        traffic_edges, traffic_weights = _to_directed(traffic_edges, traffic_weights)
        for layer in self.layers:
            hidden = layer(hidden, structural_edges, structural_weights, traffic_edges, traffic_weights)
        return self.output_head(hidden).squeeze(-1)
