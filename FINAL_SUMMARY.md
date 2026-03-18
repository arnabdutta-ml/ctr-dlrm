# CTR-DLRM Project — Final Summary

## What We Built

A complete, portfolio-ready **Click-Through Rate prediction system** using Meta's DLRM architecture — from raw data to production serving — trained on the full **Criteo Display Advertising dataset (45.8 million rows)**.

---

## Results on Full Criteo Dataset

| Model | Test AUC-ROC | Test Log Loss | Accuracy | Precision | Recall | F1 |
|-------|-------------|---------------|----------|-----------|--------|-----|
| Logistic Regression | 0.6943 | 0.5267 | 75.0% | 0.566 | 0.161 | 0.250 |
| XGBoost | 0.7641 | 0.4821 | 77.4% | 0.658 | 0.270 | 0.382 |
| **DLRM** | **0.8050** | **0.4486** | **79.1%** | **0.663** | **0.396** | **0.496** |

- **LR → XGBoost**: +0.070 AUC — tree-based interactions help significantly
- **XGBoost → DLRM**: +0.041 AUC — dot-product interactions on learned embeddings provide further lift
- DLRM nearly **doubles recall** vs XGBoost (0.396 vs 0.270) at similar precision
- Calibration error of only 0.6% (predicted CTR 25.98% vs actual 25.38%)

---

## Architecture

```
Dense Features (13)  →  Bottom MLP (13→128→64→32)  →  Dense Embedding (32-d)
                                                              │
                                                              ▼
Sparse Features (26) →  26 Embedding Tables (10K×32)  →  Dot Interaction (378 terms)  →  Top MLP (410→256→128→1)  →  P(click)
```

8.47M parameters | Trained in ~2h 50m on Apple MPS GPU | 1 epoch on 36.7M training rows

---

## Project Structure — 44 Python files, 4,607 lines of code

```
ctr-dlrm/
├── src/
│   ├── data/           preprocess.py, dataloader.py, download.py
│   ├── features/       dense.py (log-transform + normalize), sparse.py (MurmurHash3)
│   ├── models/         baseline_lr.py, baseline_xgb.py, dlrm.py
│   │   └── components/ embedding.py, mlp.py, interaction.py
│   ├── training/       trainer.py (dual optimizer), metrics.py, early_stopping.py
│   ├── evaluation/     evaluate.py (plots), compare.py (side-by-side)
│   └── serving/        app.py (FastAPI), schemas.py, predictor.py
├── scripts/            train.py, evaluate.py, serve.py, export_model.py, generate_sample.py
├── dashboard/          Streamlit app (3 pages: EDA, metrics, live predictions)
├── notebooks/          5 Jupyter notebooks (EDA → baselines → DLRM → comparison → error analysis)
├── tests/              6 test files, 92 tests — all passing
├── configs/            small.yaml, default.yaml, production.yaml, cpu_full.yaml
├── docs/               architecture.md, training_guide.md, deployment_guide.md
├── Dockerfile          + docker-compose.yml
├── README.md           Polished with real results and quickstart
└── CHANGELOG.md        Version history
```

---

## Build Phases — 14 Commits

| Phase | What | Tests Added |
|-------|------|-------------|
| 0 | Project scaffolding — directories, configs, empty files | — |
| 1 | Data pipeline — preprocessing, feature processors, DataLoader | 23 |
| 2 | Baselines — Logistic Regression, XGBoost, metrics | 13 |
| 3 | DLRM — embedding/MLP/interaction, trainer, CLI | 31 |
| 4 | Evaluation — plots, model comparison, latency benchmarking | 13 |
| 5 | Serving — FastAPI (/predict, /batch, /health, /metrics) | 12 |
| 6 | Dashboard — 3-page Streamlit app, docs, model export | — |
| 7 | README, 5 Jupyter notebooks, cleanup | — |
| 8 | Chunked preprocessing, full Criteo training, real results | — |
| **Total** | | **92 tests** |

---

## Key Technical Decisions

- **Dual Adagrad optimizers**: lr=0.1 for embeddings, lr=0.01 for MLPs (per Meta's paper)
- **BCEWithLogitsLoss**: numerically stable (sigmoid applied internally)
- **MurmurHash3 feature hashing**: maps high-cardinality categoricals (some >10M unique) to fixed 10K index spaces
- **Time-based split**: no shuffling (Criteo is chronologically ordered)
- **Chunked preprocessing**: two-pass processing at 1M rows per chunk for the 45.8M-row dataset
- **Apple MPS GPU**: used for training acceleration on Mac

---

## How to Run

```bash
# Install
pip install -r requirements.txt

# Quick test (synthetic sample)
python scripts/generate_sample.py
python -m src.data.preprocess --input data/sample/train_sample.csv --output data/processed/ --sample
python scripts/train.py --model dlrm --config configs/small.yaml --data data/processed/

# Full Criteo dataset
kaggle datasets download -d mrkmakr/criteo-dataset -p data/raw/
unzip data/raw/criteo-dataset.zip -d data/raw/
python -m src.data.preprocess --input data/raw/dac/train.txt --output data/processed/ --full
python scripts/train.py --model dlrm --config configs/cpu_full.yaml --data data/processed/

# Serve
python scripts/serve.py --mock

# Dashboard
streamlit run dashboard/app.py

# Tests
pytest tests/ -v
```

---

## Generated Artifacts

- 18 evaluation plots (ROC, PR, calibration, prediction distribution for each model + overlays)
- Comparison JSON with all metrics
- Training history JSON
- Model checkpoints (best + latest)
- Feature importance chart (XGBoost)

---

## GitHub

All code pushed to `https://github.com/arnabdutta-ml/ctr-dlrm` — 14 commits, clean history.
