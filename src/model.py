"""Size-invariant FastVulnGNN architecture and symmetric Focal Loss.

Debiasing upgrades over the original FastVulnGNN paper (while preserving the
lightweight ~72K CPU-only footprint and full backward compatibility via flags):
  1. `aggr="mean"` (default): degree-normalized message aggregation instead of
     raw sum (`index_add_`), preventing large/dense graphs from inflating norms.
  2. `norm="layer"` (default): `LayerNorm` instead of `BatchNorm1d`, eliminating
     train/live-Joern running-stat drift across different graph sizes.
  3. `readout="size_invariant"` (default): `[MeanPool || AttPool_head1 || AttPool_head2]`
     (192-dim) instead of `MaxPool`, removing the monotonic sqrt(ln N) size bias
     of global max pooling while retaining multi-aspect attention interpretability.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax


class EdgeConditionedConv(nn.Module):
    """Edge-Conditioned Convolution Layer with optional degree normalization & LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int,
        aggr: str = "mean",
        norm: str = "layer",
    ) -> None:
        super().__init__()
        if aggr not in {"mean", "sum"}:
            raise ValueError(f"Unsupported aggr={aggr!r}; use 'mean' or 'sum'")
        if norm not in {"layer", "batch"}:
            raise ValueError(f"Unsupported norm={norm!r}; use 'layer' or 'batch'")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_dim = edge_dim
        self.aggr = aggr

        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * in_dim + edge_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.node_mlp = nn.Linear(in_dim, out_dim)
        self.norm: nn.Module = (
            nn.LayerNorm(out_dim) if norm == "layer" else nn.BatchNorm1d(out_dim)
        )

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

            if self.aggr == "mean":
                deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
                deg.index_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
                agg = agg / deg.clamp(min=1.0).unsqueeze(-1)

        out = self.norm(F.relu(self.node_mlp(x) + agg))
        if self.in_dim == self.out_dim:
            return out + x  # Residual connection
        return out


class FastVulnGNN(nn.Module):
    """Size-invariant FastVulnGNN (with `legacy` flags for paper reproduction)."""

    def __init__(
        self,
        node_feat: int = 38,
        edge_feat: int = 21,
        hidden: int = 64,
        layers: int = 3,
        dropout: float = 0.3,
        aggr: str = "mean",
        norm: str = "layer",
        readout: str = "size_invariant",
    ) -> None:
        super().__init__()
        if readout not in {"size_invariant", "paper_max"}:
            raise ValueError(f"Unsupported readout={readout!r}")

        self.readout = readout
        self.input_proj = nn.Linear(node_feat, hidden)
        self.convs = nn.ModuleList(
            [
                EdgeConditionedConv(hidden, hidden, edge_feat, aggr=aggr, norm=norm)
                for _ in range(layers)
            ]
        )

        # Two attention heads for size-invariant readout, or one for paper_max
        self.att_gate = nn.Linear(hidden, 1)
        self.att_gate_2 = nn.Linear(hidden, 1) if readout == "size_invariant" else None

        clf_norm: nn.Module = (
            nn.LayerNorm(hidden) if norm == "layer" else nn.BatchNorm1d(hidden)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            clf_norm,
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def _attention_pool(
        self, gate: nn.Linear, h: torch.Tensor, batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = gate(h)  # [N, 1]
        weights = pyg_softmax(scores, batch, dim=0)  # [N, 1]
        weighted = h * weights
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        out = torch.zeros((num_graphs, h.size(1)), device=h.device, dtype=h.dtype)
        out.index_add_(0, batch, weighted)
        return out, weights.squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h = self.input_proj(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)

        mean_p = global_mean_pool(h, batch)
        att_p1, w1 = self._attention_pool(self.att_gate, h, batch)

        if self.readout == "size_invariant" and self.att_gate_2 is not None:
            att_p2, w2 = self._attention_pool(self.att_gate_2, h, batch)
            z_g = torch.cat([mean_p, att_p1, att_p2], dim=-1)
            att_weights = 0.5 * (w1 + w2)
        else:
            max_p = global_max_pool(h, batch)
            z_g = torch.cat([mean_p, max_p, att_p1], dim=-1)
            att_weights = w1

        logits = self.classifier(z_g)
        if return_attention:
            return logits, att_weights
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FocalLossWithLabelSmoothing(nn.Module):
    """Symmetric Focal Loss with Label Smoothing for balanced binary classification."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
        pos_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        num_classes = logits.size(-1)
        with torch.no_grad():
            smooth_targets = torch.full_like(logits, self.label_smoothing / num_classes)
            smooth_targets.scatter_(
                1,
                targets.unsqueeze(1),
                1.0 - self.label_smoothing + self.label_smoothing / num_classes,
            )

        focal_weight = (1.0 - probs).pow(self.gamma)
        if self.pos_weight is not None:
            cw = torch.tensor(
                [1.0, self.pos_weight], device=logits.device, dtype=logits.dtype
            ).unsqueeze(0)
            loss = -self.alpha * (cw * smooth_targets * focal_weight * log_probs).sum(dim=-1)
        else:
            loss = -self.alpha * (smooth_targets * focal_weight * log_probs).sum(dim=-1)
        return loss.mean()
