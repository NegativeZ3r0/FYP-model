# FastVulnGNN Training Pipeline for MegaVul (CPU-Only / Arch Linux)

Implementation of the **FastVulnGNN** architecture and **MegaVul** organization-stratified pipeline from:
> Elalfy et al., *"Efficient Software Vulnerability Detection Using Edge-Conditioned Graph Neural Networks on Heterogeneous Code Property Graphs"*, Information 2026, 17, 793.

Designed specifically for **16 GB RAM** and **CPU-only training** (e.g., Intel Core i5-12450H on Arch Linux):
- **Never decompresses `megavul_graph.zip`**: indexes the zip central directory, streams `megavul_simple.json` with O(1) RAM, and extracts only the stratified/deduplicated graphs into `prepared_data/{training,evaluation,testing}/<org>/`.
- **Zero-dependency scatter**: uses native PyTorch `index_add_` inside `EdgeConditionedConv`, avoiding `torch-scatter` C++ compilation issues on Arch Linux.
- **Instant subsequent iterations**: once `prepared_data/` is built, all future training runs load pre-extracted graphs and cached `.pt` tensors in under a second.

## 1. Directory Placement

Place the [MegaVul dataset](https://github.com/icyrockton/megavul) according to following directory structure directly inside your `FYP-model/` directory so the layout looks like:

```text
FYP-model/
├── dataset/
│   ├── megavul_graph.zip
│   ├── megavul_simple.json
│   └── SPECIFICATION.md
├── src/
│   ├── config.py
│   ├── streaming_json.py
│   ├── prepare_dataset.py
│   ├── graph_features.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## 2. Arch Linux CPU-Only Environment Setup

```bash
cd FYP-model
python -m venv .venv
source .venv/bin/activate

# Install CPU-only PyTorch first (saves ~2 GB disk and avoids CUDA bloat)
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r requirements.txt
```

## 3. Step 1 — One-Time Dataset Preparation & Stratification

This selectively extracts only the chosen graphs from `dataset/megavul_graph.zip` into `prepared_data/training/<org>/`, `prepared_data/evaluation/<org>/`, and `prepared_data/testing/<org>/` with zero organization-level leakage and AST-hash deduplication:

```bash
python -m src.prepare_dataset \
  --dataset-dir dataset \
  --prepared-dir prepared_data \
  --num-orgs 200 \
  --seed 42
```

- Peak RAM stays under ~500 MB even on the full `megavul_simple.json`.
- Add `--keep-natural-imbalance-test` if you also want to evaluate PR-AUC under the natural ~1:16 class imbalance (Paper Section 5.10).
- Once `prepared_data/manifest.json` exists, re-running skips preparation unless you pass `--force`.

## 4. Step 2 — Train FastVulnGNN (Repeatable)

```bash
# Default run (4 P-core threads for Intel Core i5-12450H, saves plots & best_model.pt)
python -m src.train --prepared-dir prepared_data --output-dir runs --num-threads 4 --plot

# Reproduce 5-seed evaluation (Paper Table 11)
python -m src.train --prepared-dir prepared_data --output-dir runs --seeds 42 43 44 45 46 --num-threads 4

# Edge-type ablation study (Paper Table 6: all | ast | cfg | dataflow | ast_cfg | ast_cfg_df)
python -m src.train --prepared-dir prepared_data --output-dir runs --edge-filter ast_cfg_df

# Reproduce single-core CPU benchmark (Paper Section 4.2)
python -m src.train --prepared-dir prepared_data --output-dir runs --single-core

# Training on size unbiased graphs
python -m src.train \
    --prepared-dir prepared_data_debiased\
    --output-dir runs_semantic_debiased \
    --num-threads 4 --plot

```

## 5. Step 3 — Standalone Evaluation

```bash
python -m src.evaluate \
  --checkpoint runs/all_seed42/best_model.pt \
  --prepared-dir prepared_data \
  --split testing
```

---


## Citation & Attribution

> **Note:** This repository provides an independent CPU-optimized PyTorch implementation and pre-trained checkpoint created for an academic project. I am not the author of the original FastVulnGNN paper or its findings.

If you use this architecture or model, please cite the original FastVulnGNN paper:

```bibtex
@article{elalfy2026fastvulngnn,
  author  = {Elalfy, Ahmed M. and Ebrahim, Gamal A. and Mansour, Marvy Badr Monir},
  title   = {Efficient Software Vulnerability Detection Using Edge-Conditioned Graph Neural Networks on Heterogeneous Code Property Graphs},
  journal = {Information},
  volume  = {17},
  number  = {8},
  pages   = {793},
  year    = {2026},
  doi     = {10.3390/info17080793},
  url     = {https://doi.org}
}
```
