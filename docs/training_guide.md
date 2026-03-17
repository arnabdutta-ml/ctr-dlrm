# Training Guide

## Prerequisites

```bash
pip install -r requirements.txt
```

## Step 1: Prepare Data

### Option A: Use synthetic sample (for development)

```bash
python scripts/generate_sample.py
python -m src.data.preprocess --input data/sample/train_sample.csv --output data/processed/ --sample
```

### Option B: Use full Criteo dataset

```bash
bash data/download.sh
python -m src.data.preprocess --input data/raw/train.txt --output data/processed/
```

## Step 2: Train Baseline Models

```bash
# Logistic Regression
python scripts/train.py --model lr --data data/processed/

# XGBoost
python scripts/train.py --model xgb --data data/processed/
```

## Step 3: Train DLRM

### Quick test (sample data)

```bash
python scripts/train.py --model dlrm --config configs/small.yaml --data data/processed/
```

### Full training

```bash
python scripts/train.py --model dlrm --config configs/default.yaml --device cuda
```

### Resume from checkpoint

```bash
python scripts/train.py --model dlrm --config configs/default.yaml --resume checkpoints/latest.pt
```

## Step 4: Evaluate

```bash
python scripts/evaluate.py --data data/processed/ --models checkpoints/ --output results/
```

## Configuration

Training is configured via YAML files in `configs/`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.embedding_dim` | 64 | Embedding vector size |
| `training.learning_rate_dense` | 0.01 | LR for MLP parameters |
| `training.learning_rate_sparse` | 0.1 | LR for embedding parameters |
| `training.epochs` | 3 | Number of training epochs |
| `data.batch_size` | 2048 | Training batch size |
| `early_stopping.patience` | 3 | Epochs to wait before stopping |

## Tips

- Criteo converges fast — 3 epochs is usually sufficient
- If loss becomes NaN, reduce learning rates
- Monitor validation AUC; training AUC will be optimistic
- Use `configs/small.yaml` for rapid iteration, `configs/default.yaml` for final training
