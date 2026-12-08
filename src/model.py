"""FastVulnGNN architecture and Focal Loss with Label Smoothing.

Implements Sections 3.3, 3.4, 3.5, and Listings 2 & 3 of FastVulnGNN.pdf.
Uses pure PyTorch index_add_ instead of torch_scatter so it runs out-of-the-box
on Arch Linux CPU-only installations without compiling C++ extensions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax


class EdgeConditionedConv(nn.Module):
    """Edge-Conditioned Convolution Layer (Section 3.3, Equations 2-3, Listing 2).

    m_ij = MLP_edge([h_i || h_j || e_ij])
    h_i' = BN(ReLU(MLP_node(h_i) + sum_{j in N(i)} m_ij)) + h_i
    """

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_dim = edge_dim

        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * in_dim + edge_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.node_mlp = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        agg = torch.zeros((num_nodes, self.out_dim), device=x.device, dtype=x.dtype)

        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg_input = torch.cat([x[src], x[dst], edge_attr], dim=-1)
            msgs = self.msg_mlp(msg_input)
            agg.index_add_(0, dst, msgs)

        out = self.bn(F.relu(self.node_mlp(x) + agg))
        if self.in_dim == self.out_dim:
            return out + x  # Residual connection
        return out


class FastVulnGNN(nn.Module):
    """Complete FastVulnGNN model (Section 3.4 & Listing 3)."""

    def __init__(
        self,
        node_feat: int = 38,
        edge_feat: int = 21,
        hidden: int = 64,
        layers: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(node_feat, hidden)
        self.convs = nn.ModuleList(
            [EdgeConditionedConv(hidden, hidden, edge_feat) for _ in range(layers)]
        )
        self.att_gate = nn.Linear(hidden, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def _attention_pool(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        scores = self.att_gate(h)  # [N, 1]
        weights = pyg_softmax(scores, batch, dim=0)  # [N, 1]
        weighted = h * weights
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        out = torch.zeros((num_graphs, h.size(1)), device=h.device, dtype=h.dtype)
        out.index_add_(0, batch, weighted)
        return out

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = self.input_proj(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)

        # Multi-scale graph readout: [MeanPool || MaxPool || AttPool] -> [B, 3*hidden]
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        att_p = self._attention_pool(h, batch)
        z_g = torch.cat([mean_p, max_p, att_p], dim=-1)

        return self.classifier(z_g)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FocalLossWithLabelSmoothing(nn.Module):
    """Binary/2-class Focal Loss with Label Smoothing (Section 3.5, Equation 8).

    L_focal = -alpha_t * (1 - p_t)^gamma * log(p_t)
    with alpha_t = alpha for vulnerable class (1), 1 - alpha for non-vulnerable (0),
    combined with label smoothing sigma = 0.05.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        num_classes = logits.size(-1)
        with torch.no_grad():
            smooth_targets = torch.full_like(logits, self.label_smoothing / num_classes)
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / num_classes)

        # Class-balancing weight alpha_t: alpha for class 1 (vul), 1 - alpha for class 0 (safe)
        class_weights = torch.tensor(
            [1.0 - self.alpha, self.alpha], device=logits.device, dtype=logits.dtype
        )
        focal_weight = (1.0 - probs).pow(self.gamma)
        loss = -(class_weights.unsqueeze(0) * smooth_targets * focal_weight * log_probs).sum(dim=-1)
        return loss.mean()
