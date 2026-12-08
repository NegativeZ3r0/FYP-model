"""Step 2 (Repeatable): CPU-optimized FastVulnGNN training pipeline.

Loads pre-extracted graphs from `prepared_data/{training,evaluation,testing}`
(with automatic `.pt` caching in `prepared_data/cache/`) so megavul_graph.zip
and stratification are never repeated across experiments.

Matches Section 3.5, Section 4.2, and Table 1 of FastVulnGNN.pdf:
- Hidden dim = 64, 3 EdgeConditionedConv layers, dropout = 0.3
- Focal Loss (alpha = 0.25, gamma = 2.0) + Label Smoothing (sigma = 0.05)
- AdamW (lr = 0.002, weight_decay = 1e-4)
- CosineAnnealingWarmRestarts (T_0 = 10, T_mult = 2)
- Gradient clipping (max_norm = 1.0), batch size = 64
- Early stopping on validation F1 (patience = 15)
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
from torch_geometric.loader import DataLoader

from .config import EDGE_ABLATION_PRESETS, PipelineConfig
from .evaluate import evaluate_loader, per_cwe_breakdown
from .graph_features import load_split_as_pyg_list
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
    """Save training curves, ROC curve, and confusion matrix (headless Agg)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_f1"] for h in history]

    # 1. Training curves
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(epochs, train_loss, label="Train Loss", color="#1f77b4", marker="o", markersize=3)
    ax1.plot(epochs, val_loss, label="Val Loss", color="#d62728", marker="s", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Focal Loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_f1, label="Val F1", color="#2ca02c", marker="^", markersize=3)
    ax2.set_ylabel("Validation F1")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title("FastVulnGNN Training Dynamics")
    plt.tight_layout()
    plt.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. ROC curve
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

    # 3. Confusion matrix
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
    plot: bool = False,
) -> Dict[str, Any]:
    """Train and evaluate FastVulnGNN for one random seed."""
    seed_everything(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # All graphs are cached in RAM (Section 4.2), so num_workers=0 avoids IPC overhead
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=0, generator=g
    )
    val_loader = DataLoader(val_data, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model_kwargs = {
        "node_feat": cfg.node_feat_dim,
        "edge_feat": cfg.edge_feat_dim,
        "hidden": cfg.hidden_dim,
        "layers": cfg.num_layers,
        "dropout": cfg.dropout,
    }
    model = FastVulnGNN(**model_kwargs).to(device)
    param_count = model.count_parameters()
    print(f"\n[Seed {seed}] FastVulnGNN initialized ({param_count:,} trainable parameters)")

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

    best_val_f1 = -1.0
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
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            marker = " *"
            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "val_f1": best_val_f1,
                    "model_kwargs": model_kwargs,
                    "add_reverse_edges": cfg.add_reverse_edges,
                    "edge_filter": cfg.edge_filter,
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
            print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, best val F1: {best_val_f1:.4f})")
            break

    train_seconds = time.perf_counter() - train_start

    # Reload best checkpoint and evaluate on untouched test split
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, test_loss, y_true, y_prob = evaluate_loader(
        model, test_loader, criterion=criterion, device=device
    )
    cwe_stats = per_cwe_breakdown(test_data, y_true, y_prob)

    result = {
        "seed": seed,
        "params": param_count,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "train_seconds": train_seconds,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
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
        f"Time={train_seconds:.1f}s"
    )
    return result


def parse_args() -> argparse.Namespace:
    cfg = PipelineConfig()
    parser = argparse.ArgumentParser(description="Train FastVulnGNN on prepared MegaVul splits.")
    parser.add_argument("--prepared-dir", type=Path, default=Path(cfg.prepared_dir))
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.output_dir))
    parser.add_argument(
        "--edge-filter",
        type=str,
        default=cfg.edge_filter,
        choices=sorted(EDGE_ABLATION_PRESETS.keys()),
        help="Edge subset for ablation studies (Table 6)",
    )
    parser.add_argument("--no-reverse-edges", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Skip .pt tensor cache")
    parser.add_argument("--hidden-dim", type=int, default=cfg.hidden_dim)
    parser.add_argument("--num-layers", type=int, default=cfg.num_layers)
    parser.add_argument("--dropout", type=float, default=cfg.dropout)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--focal-alpha", type=float, default=cfg.focal_alpha)
    parser.add_argument("--focal-gamma", type=float, default=cfg.focal_gamma)
    parser.add_argument("--label-smoothing", type=float, default=cfg.label_smoothing)
    parser.add_argument("--max-epochs", type=int, default=cfg.max_epochs)
    parser.add_argument("--patience", type=int, default=cfg.early_stopping_patience)
    parser.add_argument("--seeds", type=int, nargs="+", default=[cfg.seed], help="One or more random seeds")
    parser.add_argument(
        "--num-threads",
        type=int,
        default=cfg.num_threads,
        help="PyTorch CPU intra-op threads (4 recommended for i5-12450H P-cores)",
    )
    parser.add_argument("--single-core", action="store_true", help="Force 1 CPU thread (paper benchmark)")
    parser.add_argument("--plot", action="store_true", help="Save training/ROC/confusion matrix PNGs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    threads = 1 if args.single_core else args.num_threads
    torch.set_num_threads(threads)
    print(f"[FastVulnGNN] Running on CPU with {threads} thread(s) | edge_filter={args.edge_filter}")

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
        args.prepared_dir, "training", cfg.edge_filter, cfg.add_reverse_edges, not args.no_cache
    )
    val_data = load_split_as_pyg_list(
        args.prepared_dir, "evaluation", cfg.edge_filter, cfg.add_reverse_edges, not args.no_cache
    )
    test_data = load_split_as_pyg_list(
        args.prepared_dir, "testing", cfg.edge_filter, cfg.add_reverse_edges, not args.no_cache
    )
    print(
        f"[Data] Loaded {len(train_data)} train / {len(val_data)} eval / {len(test_data)} test graphs "
        f"into RAM in {time.perf_counter() - t0:.2f}s"
    )

    all_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        run_dir = args.output_dir / f"{cfg.edge_filter}_seed{seed}"
        res = train_single_seed(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            cfg=cfg,
            seed=seed,
            run_dir=run_dir,
            plot=args.plot,
        )
        all_results.append(res)

    if len(all_results) > 1:
        accs = [r["test_metrics"]["accuracy"] * 100 for r in all_results]
        f1s = [r["test_metrics"]["f1"] for r in all_results]
        aucs = [r["test_metrics"]["auc_roc"] for r in all_results]
        summary = {
            "seeds": args.seeds,
            "edge_filter": cfg.edge_filter,
            "accuracy_mean_pct": float(np.mean(accs)),
            "accuracy_std_pct": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
        }
        summary_path = args.output_dir / f"{cfg.edge_filter}_multiseed_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print("\n=== Multi-Seed Summary ===")
        print(f"  Accuracy: {summary['accuracy_mean_pct']:.2f}% +/- {summary['accuracy_std_pct']:.2f}%")
        print(f"  F1 Score: {summary['f1_mean']:.4f} +/- {summary['f1_std']:.4f}")
        print(f"  AUC-ROC:  {summary['auc_mean']:.4f} +/- {summary['auc_std']:.4f}")


if __name__ == "__main__":
    main()
