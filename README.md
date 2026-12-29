# FastVulnGNN Size-Bias / Debiasing Study (`debiasing` branch)

Controlled investigation testing whether **FastVulnGNN** genuinely learns vulnerability patterns from Code Property Graphs (CPGs) or acts primarily as a **graph-size filter** on randomly balanced MegaVul splits.

Reference architecture:
> Elalfy et al., *"Efficient Software Vulnerability Detection Using Edge-Conditioned Graph Neural Networks on Heterogeneous Code Property Graphs"*, Information 2026, 17, 793.

---

## Key Finding

Under the paper's random 1:1 balancing protocol (`prepared_data/`), FastVulnGNN performs **no better than predicting `num_nodes` alone** and correlates almost monotonically with graph size (**Spearman ρ = +0.970 to +0.995**). Once graph sizes are matched 1-to-1 (`prepared_data_debiased/`), the exact paper architecture collapses to chance (**AUC = 0.491–0.507**).

### Dataset Size Skew (`num_nodes` alone)

| Dataset | Split | Graphs | `vul` mean nodes | `safe` mean nodes | Size-only AUC |
|---|---|---:|---:|---:|---:|
| `prepared_data` (random 1:1) | training | 3,112 | 504.5 | 200.1 | **0.7748** |
| `prepared_data` (random 1:1) | evaluation | 670 | 657.1 | 292.6 | **0.7957** |
| `prepared_data` (random 1:1) | testing | 660 | 504.2 | 194.6 | **0.7861** |
| `prepared_data_debiased` (`size_matched`) | training | 3,068 | 487.8 | 484.3 | **0.5009** |
| `prepared_data_debiased` (`size_matched`) | evaluation | 670 | 657.1 | 656.7 | **0.5001** |
| `prepared_data_debiased` (`size_matched`) | testing | 636 | 478.6 | 474.7 | **0.5008** |

### Controlled Results & Linear Baselines

| Experiment | Eval Split | Arch / Features | Test Acc | Test F1 | Test AUC | `SizeAUC` | Lift vs Size | Spearman ρ(`p`, `N`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `num_nodes` alone | `prepared_data` | scalar heuristic | — | — | **0.7861** | 0.7861 | 0.0000 | +1.0000 |
| `num_edges` alone | `prepared_data` | scalar heuristic | — | — | **0.7857** | 0.7861 | −0.0004 | — |
| `LogReg(mean node feat)` | `prepared_data` | no GNN, 38-dim | — | — | 0.7756 | 0.7861 | −0.0105 | — |
| `LogReg(sum node feat)` | `prepared_data` | no GNN, 38-dim | — | — | 0.7765 | 0.7861 | −0.0096 | — |
| Baseline seed 42 (`alpha=0.25`) | `prepared_data` | Paper (`sum`/`BN`/`Max`, 38-dim) | 71.97% | 0.7193 | 0.7763 | 0.7861 | −0.0098 | **+0.9704** |
| Baseline seeds 43–46 (`alpha=0.50`) | `prepared_data` | Paper (`sum`/`BN`/`Max`, 38-dim) | 65.15–66.21% | 0.5022–0.5265 | 0.7747–0.7836 | 0.7861 | −0.0114 to −0.0025 | **+0.9722 to +0.9953** |
| Baseline cross-eval (5 seeds) | `prepared_data_debiased` | Paper weights unchanged | 49.21–50.63% | 0.4007–0.5861 | **0.4987–0.5070** | 0.5008 | −0.0021 to +0.0062 | **+0.9653 to +0.9896** |
| Legacy trained on debiased (seed 42) | `prepared_data_debiased` | Paper (`sum`/`BN`/`Max`, 38-dim, focal `α=0.25`) | 50.31% | 0.5062 | **0.4909** | 0.5008 | −0.0099 | −0.3777 |
| Debiased arch, structural (seed 42) | `prepared_data_debiased` | `mean`/`LN`/`2×Att`, 38-dim relline, focal | 50.00%\* | 0.6667\* | **0.5393** | 0.5008 | +0.0385 | +0.1420 |
| Debiased arch, semantic (seed 42) | `prepared_data_debiased` | `mean`/`LN`/`2×Att`, 118-dim sem, CE | 50.00%\* | 0.6667\* | **0.5485** | 0.5008 | +0.0477 | −0.1142 |
| `LogReg(mean node feat)` | `prepared_data_debiased` | no GNN, 38-dim relline | — | — | 0.5299 | 0.5008 | +0.0291 | — |
| `LogReg(mean node feat)` | `prepared_data_debiased` | no GNN, 118-dim sem | — | — | **0.5487** | 0.5008 | +0.0479 | — |

\* Both debiased GNN runs selected an early checkpoint by `val_auc` with near-constant probabilities (`prob_std = 0.0001` and `0.0007`, all slightly above `0.50`), so threshold-`0.5` metrics collapse to all-positive (`TN=0, FP=318, R=1.0`). Use **AUC-ROC** for comparing these runs.

### Takeaways
1. **Random-balanced MegaVul leaks labels through graph size.** Baseline checkpoints assign monotonically rising probabilities by node count (`small_<100`: ~0.30–0.40 → `medium_100_399`: ~0.38–0.50 → `large_>=400`: ~0.56–0.65) even when `vul` and `safe` sizes are matched — where within-bucket AUC on medium and large graphs is ~0.50.
2. **Removing size bias collapses the paper architecture to chance.** Training the exact paper architecture (`sum`/`BatchNorm`/`MaxPool`, 38-dim absolute line numbers, focal `α=0.25`) from scratch on `prepared_data_debiased` yielded **AUC = 0.4909**.
3. **Lightweight debiasing + semantic features recover only ~0.05 AUC, matching a bag-of-node-features baseline.** `FastVulnGNN` with `mean` aggregation, `LayerNorm`, dual-head attention readout, relative line numbers, and 80-dim semantic features reached **AUC = 0.5485**, indistinguishable from `LogReg` on mean-pooled 118-dim node features with no graph edges (**0.5487**).

---

## Methodological Caveats

- **Symmetric vs. asymmetric Focal Loss:** `main` implements paper Eq. (8) with `α_t = α` (vul) and `1 - α` (safe). This branch's `FocalLossWithLabelSmoothing` uses a single scalar `self.alpha` for both classes (appropriate for 1:1 balanced splits, where `α=0.50` vs `0.25` only rescales the loss magnitude).
- **Default `--prepared-dir`:** `src/train.py` still defaults to `prepared_data` (the biased split). Always pass `--prepared-dir prepared_data_debiased` explicitly when running debiasing experiments.
- **Validation org count:** Greedy organization partitioning (`partition_orgs_disjoint`) assigned only **9 orgs** to `evaluation` (vs. 154 in `training` and 29 in `testing`), shifting `evaluation` mean size to ~657 nodes vs. ~485 (train) and ~477 (test).
- **CPU runtime note:** On an Intel Core i5-12450H, `--num-threads 4` (the 4 P-cores) is optimal (~50s/epoch on 3,068 debiased graphs).

---

## Reproducing the Study

### 1. Environment Setup (Arch Linux, CPU-Only)

```bash
cd FYP-model
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Build the Size-Matched Dataset

```bash
python -m src.prepare_dataset \
  --dataset-dir dataset \
  --prepared-dir prepared_data_debiased \
  --num-orgs 200 \
  --sampling-strategy size_matched \
  --max-size-ratio-diff 0.25 \
  --seed 42
```

Verify the pipeline tests:

```bash
python -m tests.test_pipeline
```

### 3. Run the Controlled Study Commands

```bash
# A. Exact paper architecture trained from scratch on size-matched graphs (AUC = 0.4909)
python -m src.train \
  --prepared-dir prepared_data_debiased \
  --output-dir runs_legacy_on_debiased \
  --legacy-paper-arch --no-semantic-features --loss focal \
  --focal-alpha 0.25 --lr 0.002 --patience 15 \
  --seeds 42 --num-threads 4 --plot

# B. Size-invariant architecture, 38-dim structural features, focal loss (AUC = 0.5393)
python -m src.train \
  --prepared-dir prepared_data_debiased \
  --output-dir runs_debiased \
  --no-semantic-features --loss focal \
  --seeds 42 --num-threads 4 --plot

# C. Size-invariant architecture, 118-dim semantic features, CE loss (AUC = 0.5485)
python -m src.train \
  --prepared-dir prepared_data_debiased \
  --output-dir runs_semantic_debiased \
  --num-threads 4 --plot
```

### 4. Standalone Evaluation with Size-Bias Diagnostics

```bash
python -m src.evaluate \
  --checkpoint runs_legacy_on_debiased/legacy_struct38_focal_all_seed42/best_model.pt \
  --prepared-dir prepared_data_debiased \
  --split testing
```

---

## Citation & Attribution

> **Note:** This repository provides an independent CPU-optimized PyTorch implementation created for an academic project. I am not the author of the original FastVulnGNN paper or its findings.

```bibtex
@article{elalfy2026fastvulngnn,
  author  = {Elalfy, Ahmed M. and Ebrahim, Gamal A. and Mansour, Marvy Badr Monir},
  title   = {Efficient Software Vulnerability Detection Using Edge-Conditioned Graph Neural Networks on Heterogeneous Code Property Graphs},
  journal = {Information},
  volume  = {17},
  number  = {8},
  pages   = {793},
  year    = {2026},
  doi     = {10.3390/info17080793}
}
```
