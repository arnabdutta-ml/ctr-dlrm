# 🎯 Ad Click-Through Rate Prediction with DLRM

> Predicting ad clicks using Meta's Deep Learning Recommendation Model (DLRM) architecture,
> trained on the Criteo Display Advertising dataset.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-92%20passing-brightgreen)

## 🏗️ Architecture

```
Dense Features (13)  ──→  Bottom MLP (13→256→128→64)  ──→  Dense Embedding (64-d)
                                                                    │
                                                                    ▼
Sparse Features (26) ──→  26 Embedding Tables (index→64-d) ──→  Dot Interaction  ──→  Top MLP  ──→  P(click)
                                                                  (378 + 64 = 442)    (442→512→256→1)
```

DLRM processes **heterogeneous features** through parallel pathways:
1. **Dense features** pass through a bottom MLP to produce a 64-dim embedding
2. **Sparse features** are looked up in 26 separate embedding tables
3. All 27 vectors interact via **pairwise dot products** (378 interaction terms) — the key innovation over simple concatenation
4. A top MLP predicts click probability from the interaction features

This explicit second-order interaction mimics factorization machines within a deep learning framework.

## 📊 Results

Trained and evaluated on the full Criteo Display Advertising dataset (45.8M rows):

| Model | AUC-ROC | Log Loss | Accuracy | Precision | Recall | F1 |
|-------|---------|----------|----------|-----------|--------|-----|
| Logistic Regression | 0.6943 | 0.5267 | 75.0% | 0.566 | 0.161 | 0.250 |
| XGBoost | 0.7641 | 0.4821 | 77.4% | 0.658 | 0.270 | 0.382 |
| **DLRM (ours)** | **0.8050** | **0.4486** | **79.1%** | **0.663** | **0.396** | **0.496** |

## 🔑 Key Takeaways

- **LR → XGBoost (+0.070 AUC)**: Tree-based models capture non-linear feature interactions that linear models miss
- **XGBoost → DLRM (+0.041 AUC)**: DLRM's dot-product interaction layer on learned embeddings provides further lift, nearly doubling recall (0.396 vs 0.270) at similar precision
- **Well-calibrated**: DLRM predicts 25.98% CTR vs 25.38% actual — only 0.6% calibration error
- Dual learning rates are critical: embeddings need 10x higher LR (0.1) than MLPs (0.01) for convergence
- **Business framing**: A 0.04 AUC improvement at Meta's scale of ~10B daily ad impressions translates to significant revenue impact through better ad targeting

## 🚀 Quick Start

### Install

```bash
git clone https://github.com/arnabdutta-ml/ctr-dlrm.git
cd ctr-dlrm
pip install -r requirements.txt
```

### Prepare Data

```bash
# Generate synthetic sample (for development)
python scripts/generate_sample.py

# Preprocess
python -m src.data.preprocess --input data/sample/train_sample.csv --output data/processed/ --sample
```

For the full Criteo dataset (~11GB):

```bash
bash data/download.sh
python -m src.data.preprocess --input data/raw/train.txt --output data/processed/
```

### Train

```bash
# Baselines
python scripts/train.py --model lr --data data/processed/
python scripts/train.py --model xgb --data data/processed/

# DLRM (sample data)
python scripts/train.py --model dlrm --config configs/small.yaml --data data/processed/

# DLRM (full dataset, GPU)
python scripts/train.py --model dlrm --config configs/default.yaml --device cuda
```

### Evaluate

```bash
python scripts/evaluate.py --data data/processed/ --models checkpoints/ --output results/
```

### Serve

```bash
# With trained model
python scripts/serve.py --model-path checkpoints/best_model.pt

# Mock mode (no model needed)
python scripts/serve.py --mock
```

API available at `http://localhost:8000`. Try it:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"dense_features": [1,2,3,4,5,6,7,8,9,10,11,12,13],
       "sparse_features": ["a","b","c","d","e","f","g","h","i","j","k","l","m",
                            "n","o","p","q","r","s","t","u","v","w","x","y","z"]}'
```

### Dashboard

```bash
streamlit run dashboard/app.py
```

### Docker

```bash
docker-compose up --build
```

## 📁 Project Structure

```
ctr-dlrm/
├── configs/                    # YAML training configs (small, default, production)
├── dashboard/                  # Streamlit dashboard (3 pages)
│   └── pages/                  #   data explorer, model metrics, live predictions
├── data/
│   ├── sample/                 # Synthetic sample dataset (1K rows)
│   └── download.sh             # Criteo dataset download script
├── docs/                       # Architecture, training, and deployment guides
├── scripts/
│   ├── train.py                # CLI: train LR, XGBoost, or DLRM
│   ├── evaluate.py             # CLI: evaluate and compare models
│   ├── serve.py                # CLI: launch FastAPI server
│   └── export_model.py         # Export model for deployment
├── src/
│   ├── data/                   # Preprocessing pipeline and DataLoader
│   ├── features/               # Dense and sparse feature processors
│   ├── models/
│   │   ├── baseline_lr.py      # Logistic Regression baseline
│   │   ├── baseline_xgb.py     # XGBoost baseline
│   │   ├── dlrm.py             # DLRM model (main implementation)
│   │   └── components/         # Embedding, MLP, interaction layers
│   ├── training/               # Trainer, metrics, early stopping
│   ├── evaluation/             # Evaluation pipeline and model comparison
│   └── serving/                # FastAPI app, schemas, predictor
├── tests/                      # 92 tests across 6 test files
├── Dockerfile                  # Containerized deployment
├── docker-compose.yml          # Multi-service orchestration
└── requirements.txt            # Python dependencies
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src
```

92 tests covering:
- Data pipeline (preprocessing, feature processors, DataLoader)
- Model architecture (embeddings, MLPs, interaction layer, full DLRM)
- Training loop (loss reduction, gradient flow, checkpointing)
- Baseline models (LR, XGBoost)
- Evaluation pipeline (metrics, plots, comparison)
- API endpoints (predict, batch, health, metrics, validation)

## 🔬 Technical Deep Dive

See [docs/architecture.md](docs/architecture.md) for detailed documentation of the DLRM architecture, data flow, and parameter analysis.

## 📚 References

- **DLRM Paper**: [arXiv:1906.00091](https://arxiv.org/abs/1906.00091)
- **Meta's Official DLRM Repo**: [github.com/facebookresearch/dlrm](https://github.com/facebookresearch/dlrm)
- **Criteo Dataset**: [Kaggle Competition](https://www.kaggle.com/c/criteo-display-ad-challenge)
- **TorchRec**: [github.com/pytorch/torchrec](https://github.com/pytorch/torchrec)

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
