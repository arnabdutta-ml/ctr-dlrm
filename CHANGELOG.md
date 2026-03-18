# Changelog

## v1.1.0 — Full Criteo Training Results (2026-03-18)

Trained all models on the full Criteo dataset (45.8M rows, 36.7M train / 4.6M val / 4.6M test):

| Model | Test AUC-ROC | Test Log Loss | Test Accuracy |
|-------|-------------|---------------|---------------|
| Logistic Regression | 0.6943 | 0.5267 | 75.0% |
| XGBoost | 0.7641 | 0.4821 | 77.4% |
| **DLRM** | **0.8050** | **0.4486** | **79.1%** |

- Added chunked preprocessing for full dataset (two-pass, 1M rows at a time)
- Optimized sparse feature hashing (column-vectorized)
- Added CPU-friendly training config with 10K embedding buckets
- Trained DLRM on Apple MPS GPU (1 epoch, ~2h 50m)
- Generated full evaluation plots and comparison artifacts

## v1.0.0 — Initial Release (2026-03-17)

Complete CTR prediction system using Meta's DLRM architecture, from raw data to production serving.

### Architecture

```
Dense Features (13)  →  Bottom MLP (13→256→128→64)  →  Dense Embedding
                                                              │
Sparse Features (26) →  26 Embedding Tables (index→64-d)  →  Dot Interaction (378 terms)  →  Top MLP  →  P(click)
```

### Phases

| Phase | Description |
|-------|-------------|
| 0 | Project scaffolding — all directories, configs, empty files |
| 1 | Data pipeline — preprocessing, feature processors, DataLoader |
| 2 | Baselines — Logistic Regression, XGBoost, metrics module |
| 3 | DLRM — embedding/MLP/interaction components, trainer, CLI |
| 4 | Evaluation — plots (ROC, PR, calibration), model comparison |
| 5 | Serving — FastAPI with /predict, /batch, /health, /metrics |
| 6 | Dashboard — 3-page Streamlit app, docs, model export |
| 7 | README, notebooks, cleanup |

### Components

- **Data pipeline**: Criteo TSV loader, time-based split, dense log-transform + normalize, sparse MurmurHash3 feature hashing
- **Models**: Logistic Regression baseline, XGBoost baseline, full DLRM (embedding tables, bottom/top MLP, dot-product interaction)
- **Training**: Dual Adagrad optimizers (lr=0.1 sparse, lr=0.01 dense), gradient clipping, linear warmup, early stopping, checkpointing
- **Evaluation**: ROC/PR/calibration/prediction distribution plots, side-by-side model comparison, latency benchmarking
- **Serving**: FastAPI with single + batch prediction, health check, metrics tracking, Pydantic validation, CORS, Docker support
- **Dashboard**: 3-page Streamlit app (data explorer, model metrics, live predictions with batch CSV upload)
- **Notebooks**: 5 Jupyter notebooks (EDA, baselines, DLRM training, model comparison, error analysis)
- **Docs**: Architecture deep dive, training guide, deployment guide

### Test Suite — 92 Tests

| File | Count | Covers |
|------|-------|--------|
| test_data.py | 23 | Dense/sparse processors, preprocessing, DataLoader shapes |
| test_baselines.py | 13 | Metrics computation, LR train/predict/save, XGBoost + feature importance |
| test_model.py | 20 | Embeddings, MLPs, dot interaction, full DLRM forward/backward/save |
| test_training.py | 11 | Early stopping, loss reduction, gradient flow, checkpointing |
| test_evaluation.py | 13 | Plot generation, comparison table, latency measurement |
| test_api.py | 12 | All endpoints, input validation (422), probability ranges |

### Key Technical Decisions

- **Dual optimizers**: Adagrad with separate learning rates for sparse (0.1) and dense (0.01) parameters, per Meta's paper
- **BCEWithLogitsLoss**: numerically stable binary cross-entropy (sigmoid applied internally)
- **Feature hashing**: MurmurHash3 maps high-cardinality categoricals to fixed index spaces
- **Time-based split**: no shuffling before split (preserves Criteo's temporal ordering)
- **Mock predictor**: allows serving layer to work without a trained model for development
