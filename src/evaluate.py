"""Evaluation utilities and standalone CLI evaluator for FastVulnGNN.

Computes Accuracy, Precision, Recall, F1, AUC-ROC, PR-AUC, Precision@Recall,
Confusion Matrix, inference throughput (graphs/sec), and per-CWE breakdown
matching Sections 4.3, 5.1, 5.3, 5.4, and 5.10 of FastVulnGNN.pdf.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

from .config import PipelineConfig
from .graph_features import load_split_as_pyg_list
from .model import FastVulnGNN


def precision_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float) -> float:
    """Compute highest precision achieved at recall >= target_recall."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    mask = recalls >= target_recall
    if not np.any(mask):
        return 0.0
    return float(np.max(precisions[mask]))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute all binary classification metrics reported in FastVulnGNN."""
    y_pred = (y_prob >= threshold).astype(int)
    has_both = len(np.unique(y_true)) == 2

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)) if has_both else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else 0.0,
        "precision_at_recall_0.70": precision_at_recall(y_true, y_prob, 0.70),
        "precision_at_recall_0.50": precision_at_recall(y_true, y_prob, 0.50),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "num_samples": int(len(y_true)),
    }


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: Optional[torch.nn.Module] = None,
    device: torch.device = torch.device("cpu"),
    threshold: float = 0.5,
) -> Tuple[Dict[str, Any], float, np.ndarray, np.ndarray]:
    """Run inference over a PyG DataLoader and return (metrics, avg_loss, y_true, y_prob)."""
    model.eval()
    all_true: List[int] = []
    all_prob: List[float] = []
    total_loss = 0.0
    total_graphs = 0

    t0 = time.perf_counter()
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        y = batch.y.view(-1)
        if criterion is not None:
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * y.size(0)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        all_true.extend(y.cpu().tolist())
        all_prob.extend(probs.cpu().tolist())
        total_graphs += y.size(0)
    elapsed = max(1e-6, time.perf_counter() - t0)

    y_true = np.asarray(all_true, dtype=np.int64)
    y_prob = np.asarray(all_prob, dtype=np.float64)
    metrics = compute_metrics(y_true, y_prob, threshold=threshold)
    metrics["inference_seconds"] = elapsed
    metrics["graphs_per_second"] = total_graphs / elapsed
    avg_loss = total_loss / max(1, total_graphs)
    return metrics, avg_loss, y_true, y_prob


def per_cwe_breakdown(
    data_list: List[Any],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    min_support: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Compute precision/recall/F1 grouped by CWE ID (Section 5.4, Table 5)."""
    cwe_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, data in enumerate(data_list):
        cwes = getattr(data, "cwe_ids", None) or []
        for cwe in cwes:
            if cwe:
                cwe_indices[str(cwe)].append(idx)

    y_pred = (y_prob >= threshold).astype(int)
    results: Dict[str, Dict[str, Any]] = {}
    for cwe, idxs in sorted(cwe_indices.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) < min_support:
            continue
        yt = y_true[idxs]
        yp = y_pred[idxs]
        results[cwe] = {
            "support": len(idxs),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
        }
    return results


def main() -> None:
    cfg = PipelineConfig()
    parser = argparse.ArgumentParser(description="Evaluate a trained FastVulnGNN checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt")
    parser.add_argument("--prepared-dir", type=Path, default=Path(cfg.prepared_dir))
    parser.add_argument(
        "--split",
        type=str,
        default="testing",
        choices=["training", "evaluation", "testing", "testing_imbalanced"],
    )
    parser.add_argument("--edge-filter", type=str, default=cfg.edge_filter)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-threads", type=int, default=cfg.num_threads)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    device = torch.device("cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_kwargs = ckpt.get(
        "model_kwargs",
        {
            "node_feat": cfg.node_feat_dim,
            "edge_feat": cfg.edge_feat_dim,
            "hidden": cfg.hidden_dim,
            "layers": cfg.num_layers,
            "dropout": cfg.dropout,
        },
    )
    model = FastVulnGNN(**model_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    data_list = load_split_as_pyg_list(
        prepared_dir=args.prepared_dir,
        split=args.split,
        edge_filter=args.edge_filter,
        add_reverse_edges=ckpt.get("add_reverse_edges", True),
    )
    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False, num_workers=0)

    metrics, _, y_true, y_prob = evaluate_loader(
        model, loader, criterion=None, device=device, threshold=args.threshold
    )
    cwe_stats = per_cwe_breakdown(data_list, y_true, y_prob, threshold=args.threshold)

    print(f"\n=== FastVulnGNN Evaluation ({args.split}) ===")
    print(f"  Samples:    {metrics['num_samples']}")
    print(f"  Accuracy:   {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision:  {metrics['precision'] * 100:.2f}%")
    print(f"  Recall:     {metrics['recall'] * 100:.2f}%")
    print(f"  F1 Score:   {metrics['f1']:.4f}")
    print(f"  AUC-ROC:    {metrics['auc_roc']:.4f}")
    print(f"  PR-AUC:     {metrics['pr_auc']:.4f}")
    print(f"  P@R=0.70:   {metrics['precision_at_recall_0.70']:.4f}")
    print(f"  P@R=0.50:   {metrics['precision_at_recall_0.50']:.4f}")
    cm = metrics["confusion_matrix"]
    print(f"  ConfMatrix: TP={cm['tp']}  FN={cm['fn']}  FP={cm['fp']}  TN={cm['tn']}")
    print(f"  Speed:      {metrics['graphs_per_second']:.1f} graphs/s (CPU)")

    if cwe_stats:
        print("\n  Top CWE Breakdown (support >= 5):")
        for cwe, st in list(cwe_stats.items())[:10]:
            print(
                f"    {cwe:10s} (n={st['support']:3d}): "
                f"P={st['precision']:.2f}  R={st['recall']:.2f}  F1={st['f1']:.2f}"
            )

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        with args.save_json.open("w", encoding="utf-8") as fh:
            json.dump({"metrics": metrics, "per_cwe": cwe_stats}, fh, indent=2)
        print(f"\n  Saved report to {args.save_json}")


if __name__ == "__main__":
    main()
