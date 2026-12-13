"""Evaluation utilities with built-in size-bias diagnostics for FastVulnGNN."""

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
from .graph_features import DEFAULT_HASH_DIM, load_split_as_pyg_list
from .model import FastVulnGNN


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=np.float64)
    n = len(a)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((rx * ry).sum() / denom)


def precision_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float) -> float:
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


def compute_size_bias_diagnostics(
    data_list: List[Any],
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    sizes = np.asarray([int(d.num_nodes) for d in data_list], dtype=np.float64)
    has_both = len(np.unique(y_true)) == 2
    size_auc = float(roc_auc_score(y_true, sizes)) if has_both else 0.5
    model_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.5
    corr = spearman_corr(y_prob, sizes)

    buckets: Dict[str, Dict[str, Any]] = {}
    for label, lo, hi in (("small_<100", 0, 100), ("medium_100_399", 100, 400), ("large_>=400", 400, 10**9)):
        mask = (sizes >= lo) & (sizes < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        b_auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else None
        buckets[label] = {
            "count": n,
            "vul": int((yt == 1).sum()),
            "safe": int((yt == 0).sum()),
            "auc_roc": round(b_auc, 4) if b_auc is not None else None,
            "mean_prob": round(float(yp.mean()), 4),
        }

    return {
        "size_only_auc": round(size_auc, 4),
        "model_auc": round(model_auc, 4),
        "auc_lift_over_size": round(model_auc - size_auc, 4),
        "spearman_prob_vs_nodes": round(corr, 4),
        "prob_std": round(float(np.std(y_prob)), 4),
        "by_size_bucket": buckets,
    }


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: Optional[torch.nn.Module] = None,
    device: torch.device = torch.device("cpu"),
    threshold: float = 0.5,
) -> Tuple[Dict[str, Any], float, np.ndarray, np.ndarray]:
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
        edge_filter=ckpt.get("edge_filter", args.edge_filter),
        add_reverse_edges=ckpt.get("add_reverse_edges", True),
        relative_line_num=ckpt.get("relative_line_num", True),
        use_semantic_features=ckpt.get("use_semantic_features", False),
        semantic_hash_dim=ckpt.get("semantic_hash_dim", DEFAULT_HASH_DIM),
    )
    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False, num_workers=0)

    metrics, _, y_true, y_prob = evaluate_loader(
        model, loader, criterion=None, device=device, threshold=args.threshold
    )
    size_diag = compute_size_bias_diagnostics(data_list, y_true, y_prob)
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

    print("\n  === Size-Bias Diagnostics ===")
    print(f"  Size-only AUC (num_nodes):   {size_diag['size_only_auc']:.4f}")
    print(f"  AUC lift over size:          {size_diag['auc_lift_over_size']:+.4f}")
    print(f"  Spearman(prob, num_nodes):   {size_diag['spearman_prob_vs_nodes']:+.4f}")
    for bname, binfo in size_diag["by_size_bucket"].items():
        auc_str = f"{binfo['auc_roc']:.4f}" if binfo["auc_roc"] is not None else "n/a"
        print(
            f"    {bname:15s}: n={binfo['count']:4d} (vul={binfo['vul']}, safe={binfo['safe']}) "
            f"| AUC={auc_str} | mean_prob={binfo['mean_prob']:.4f}"
        )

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
            json.dump(
                {"metrics": metrics, "size_bias": size_diag, "per_cwe": cwe_stats},
                fh,
                indent=2,
            )
        print(f"\n  Saved report to {args.save_json}")


if __name__ == "__main__":
    main()
