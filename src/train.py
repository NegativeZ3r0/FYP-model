"""Step 2 (Repeatable): CPU-optimized, size-debiased & semantically enriched FastVulnGNN training.

Defaults:
  - Size-invariant architecture: aggr="mean", norm="layer", readout="size_invariant"
  - Lightweight C/C++ semantic node features (118 dims = 38 structural + 16 security flags + 64 token hash)
  - CrossEntropyLoss(label_smoothing=0.05) — avoids the 16x gradient damping of FocalLoss(0.25, 2.0) near p=0.5
  - lr=0.001 with CosineAnnealingWarmRestarts (smoother convergence with LayerNorm + CE)

Pass `--legacy-paper-arch --no-semantic-features --loss focal --lr 0.002` to reproduce the paper baseline.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from .config import EDGE_ABLATION_PRESETS, PipelineConfig
from .evaluate import compute_size_bias_diagnostics, evaluate_loader, per_cwe_breakdown
from .graph_features import DEFAULT_HASH_DIM, get_node_feat_dim, load_split_as_pyg_list
from .model import FastVulnGNN, FocalLossWithLabelSmoothing


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_plots(
    run_dir: Path,
    history: List[Dict[str, float]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cm: Dict[str, int],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_auc = [h["val_auc"] for h in history]

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(epochs, train_loss, label="Train Loss", color="#1f77b4", marker="o", markersize=3)
    ax1.plot(epochs, val_loss, label="Val Loss", color="#d62728", marker="s", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_auc, label="Val AUC", color="#2ca02c", marker="^", markersize=3)
    ax2.set_ylabel("Validation AUC-ROC")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title("FastVulnGNN Training Dynamics")
    plt.tight_layout()
    plt.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(fpr, tpr, label="FastVulnGNN", color="#1f77b4", linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve (Test Set)")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(run_dir / "roc_curve.png", dpi=150)
        plt.close(fig)

    mat = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    im = ax.imshow(mat, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Vul", "Pred Safe"])
    ax.set_yticklabels(["Actual Vul", "Actual Safe"])
    labels_grid = [[f"TP={cm['tp']}", f"FN={cm['fn']}"], [f"FP={cm['fp']}", f"TN={cm['tn']}"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, labels_grid[i][j], ha="center", va="center", color="black", fontweight="bold")
    ax.set_title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(run_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_single_seed(
    train_data: List[Any],
    val_data: List[Any],
    test_data: List[Any],
    cfg: PipelineConfig,
    seed: int,
    run_dir: Path,
    aggr: str = "mean",
    norm: str = "layer",
    readout: str = "size_invariant",
    relative_line_num: bool = True,
    use_semantic_features: bool = True,
    semantic_hash_dim: int = DEFAULT_HASH_DIM,
    loss_type: str = "ce",
    select_metric: str = "auc",
    plot: bool = False,
) -> Dict[str, Any]:
    seed_everything(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=0, generator=g
    )
    val_loader = DataLoader(val_data, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    node_feat_dim = get_node_feat_dim(use_semantic_features, semantic_hash_dim)
    model_kwargs = {
        "node_feat": node_feat_dim,
        "edge_feat": cfg.edge_feat_dim,
        "hidden": cfg.hidden_dim,
        "layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "aggr": aggr,
        "norm": norm,
        "readout": readout,
    }
    model = FastVulnGNN(**model_kwargs).to(device)
    param_count = model.count_parameters()
    print(
        f"\n[Seed {seed}] FastVulnGNN ({param_count:,} params | node_dim={node_feat_dim}, "
        f"aggr={aggr}, norm={norm}, readout={readout}, loss={loss_type}, lr={cfg.lr})"
    )

    if loss_type == "ce":
        criterion: nn.Module = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    else:
        criterion = FocalLossWithLabelSmoothing(
            alpha=cfg.focal_alpha,
            gamma=cfg.focal_gamma,
            label_smoothing=cfg.label_smoothing,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg.t_0, T_mult=cfg.t_mult, eta_min=cfg.eta_min
    )

    best_score = -1.0
    best_val_f1 = -1.0
    best_val_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    best_ckpt_path = run_dir / "best_model.pt"
    history: List[Dict[str, float]] = []

    train_start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss = 0.0
        total_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            y = batch.y.view(-1)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item()) * y.size(0)
            total_graphs += y.size(0)

        scheduler.step(epoch)
        train_loss = running_loss / max(1, total_graphs)

        val_metrics, val_loss, _, _ = evaluate_loader(
            model, val_loader, criterion=criterion, device=device
        )
        val_f1 = val_metrics["f1"]
        val_auc = val_metrics["auc_roc"]
        cur_score = val_auc if select_metric == "auc" else val_f1

        history.append(
            {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_f1,
                "val_auc": val_auc,
            }
        )

        marker = ""
        if cur_score > best_score:
            best_score = cur_score
            best_val_f1 = val_f1
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            marker = " *"
            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "val_f1": best_val_f1,
                    "val_auc": best_val_auc,
                    "model_kwargs": model_kwargs,
                    "add_reverse_edges": cfg.add_reverse_edges,
                    "relative_line_num": relative_line_num,
                    "use_semantic_features": use_semantic_features,
                    "semantic_hash_dim": semantic_hash_dim,
                    "edge_filter": cfg.edge_filter,
                    "loss_type": loss_type,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            patience_counter += 1

        print(
            f"  Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_f1={val_f1:.4f} | val_auc={val_auc:.4f}{marker}"
        )

        if patience_counter >= cfg.early_stopping_patience:
            print(
                f"  Early stopping at epoch {epoch} "
                f"(best epoch={best_epoch}, best val_{select_metric}={best_score:.4f})"
            )
            break

    train_seconds = time.perf_counter() - train_start

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, test_loss, y_true, y_prob = evaluate_loader(
        model, test_loader, criterion=criterion, device=device
    )
    size_diag = compute_size_bias_diagnostics(test_data, y_true, y_prob)
    cwe_stats = per_cwe_breakdown(test_data, y_true, y_prob)

    result = {
        "seed": seed,
        "params": param_count,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_val_auc": best_val_auc,
        "train_seconds": train_seconds,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "size_bias": size_diag,
        "per_cwe": cwe_stats,
        "history": history,
    }

    with (run_dir / "results.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    if plot:
        save_plots(run_dir, history, y_true, y_prob, test_metrics["confusion_matrix"])

    print(
        f"[Seed {seed} Test] Acc={test_metrics['accuracy']*100:.2f}% | "
        f"P={test_metrics['precision']*100:.2f}% | R={test_metrics['recall']*100:.2f}% | "
        f"F1={test_metrics['f1']:.4f} | AUC={test_metrics['auc_roc']:.4f} | "
        f"SizeAUC={size_diag['size_only_auc']:.4f} | Lift={size_diag['auc_lift_over_size']:+.4f} | "
        f"Spearman(p,N)={size_diag['spearman_prob_vs_nodes']:+.4f} | Time={train_seconds:.1f}s"
    )
    return result


def parse_args() -> argparse.Namespace:
    cfg = PipelineConfig()
    parser = argparse.ArgumentParser(description="Train semantic + size-debiased FastVulnGNN.")
    parser.add_argument("--prepared-dir", type=Path, default=Path(cfg.prepared_dir))
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.output_dir))
    parser.add_argument(
        "--edge-filter",
        type=str,
        default=cfg.edge_filter,
        choices=sorted(EDGE_ABLATION_PRESETS.keys()),
    )
    parser.add_argument("--no-reverse-edges", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-semantic-features", action="store_true", help="Disable 80-dim C/C++ semantic features (38-dim only)")
    parser.add_argument("--semantic-hash-dim", type=int, default=DEFAULT_HASH_DIM)
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"], help="CrossEntropy (default) or Focal")
    parser.add_argument("--legacy-paper-arch", action="store_true", help="Use paper sum-aggr + BatchNorm + MaxPool + abs lineNumber")
    parser.add_argument("--select-metric", type=str, default="auc", choices=["auc", "f1"])
    parser.add_argument("--hidden-dim", type=int, default=cfg.hidden_dim)
    parser.add_argument("--num-layers", type=int, default=cfg.num_layers)
    parser.add_argument("--dropout", type=float, default=cfg.dropout)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--focal-alpha", type=float, default=cfg.focal_alpha)
    parser.add_argument("--focal-gamma", type=float, default=cfg.focal_gamma)
    parser.add_argument("--label-smoothing", type=float, default=cfg.label_smoothing)
    parser.add_argument("--max-epochs", type=int, default=cfg.max_epochs)
    parser.add_argument("--patience", type=int, default=cfg.early_stopping_patience)
    parser.add_argument("--seeds", type=int, nargs="+", default=[cfg.seed])
    parser.add_argument("--num-threads", type=int, default=cfg.num_threads)
    parser.add_argument("--single-core", action="store_true")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    threads = 1 if args.single_core else args.num_threads
    torch.set_num_threads(threads)

    aggr = "sum" if args.legacy_paper_arch else "mean"
    norm = "batch" if args.legacy_paper_arch else "layer"
    readout = "paper_max" if args.legacy_paper_arch else "size_invariant"
    relative_line_num = not args.legacy_paper_arch
    use_semantic = not args.no_semantic_features
    mode_tag = f"{'legacy' if args.legacy_paper_arch else 'debiased'}_{'sem' if use_semantic else 'struct38'}_{args.loss}"

    print(
        f"[FastVulnGNN:{mode_tag}] CPU threads={threads} | edge_filter={args.edge_filter} | "
        f"semantic={use_semantic} | loss={args.loss}"
    )

    cfg = PipelineConfig(
        prepared_dir=str(args.prepared_dir),
        output_dir=str(args.output_dir),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.patience,
        num_threads=threads,
        edge_filter=args.edge_filter,
        add_reverse_edges=not args.no_reverse_edges,
    )

    t0 = time.perf_counter()
    train_data = load_split_as_pyg_list(
        args.prepared_dir, "training", cfg.edge_filter, cfg.add_reverse_edges,
        not args.no_cache, relative_line_num, use_semantic, args.semantic_hash_dim
    )
    val_data = load_split_as_pyg_list(
        args.prepared_dir, "evaluation", cfg.edge_filter, cfg.add_reverse_edges,
        not args.no_cache, relative_line_num, use_semantic, args.semantic_hash_dim
    )
    test_data = load_split_as_pyg_list(
        args.prepared_dir, "testing", cfg.edge_filter, cfg.add_reverse_edges,
        not args.no_cache, relative_line_num, use_semantic, args.semantic_hash_dim
    )
    print(
        f"[Data] Loaded {len(train_data)} train / {len(val_data)} eval / {len(test_data)} test graphs "
        f"into RAM in {time.perf_counter() - t0:.2f}s"
    )

    all_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        run_dir = args.output_dir / f"{mode_tag}_{cfg.edge_filter}_seed{seed}"
        res = train_single_seed(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            cfg=cfg,
            seed=seed,
            run_dir=run_dir,
            aggr=aggr,
            norm=norm,
            readout=readout,
            relative_line_num=relative_line_num,
            use_semantic_features=use_semantic,
            semantic_hash_dim=args.semantic_hash_dim,
            loss_type=args.loss,
            select_metric=args.select_metric,
            plot=args.plot,
        )
        all_results.append(res)

    if len(all_results) > 1:
        accs = [r["test_metrics"]["accuracy"] * 100 for r in all_results]
        f1s = [r["test_metrics"]["f1"] for r in all_results]
        aucs = [r["test_metrics"]["auc_roc"] for r in all_results]
        corrs = [r["size_bias"]["spearman_prob_vs_nodes"] for r in all_results]
        summary = {
            "mode": mode_tag,
            "seeds": args.seeds,
            "edge_filter": cfg.edge_filter,
            "accuracy_mean_pct": float(np.mean(accs)),
            "accuracy_std_pct": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "spearman_prob_vs_nodes_mean": float(np.mean(corrs)),
        }
        summary_path = args.output_dir / f"{mode_tag}_{cfg.edge_filter}_multiseed_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print("\n=== Multi-Seed Summary ===")
        print(f"  Accuracy:      {summary['accuracy_mean_pct']:.2f}% +/- {summary['accuracy_std_pct']:.2f}%")
        print(f"  F1 Score:      {summary['f1_mean']:.4f} +/- {summary['f1_std']:.4f}")
        print(f"  AUC-ROC:       {summary['auc_mean']:.4f} +/- {summary['auc_std']:.4f}")
        print(f"  Spearman(p,N): {summary['spearman_prob_vs_nodes_mean']:+.4f}")


if __name__ == "__main__":
    main()
