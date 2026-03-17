# PROJECT PROMPT: Ad Click-Through Rate Prediction with Meta's DLRM Architecture

## Overview

Build a complete, portfolio-ready CTR (Click-Through Rate) prediction system using Meta's DLRM (Deep Learning Recommendation Model) architecture. This project predicts the probability that a user will click on a display ad, using the industry-standard Criteo dataset. The goal is to create a production-quality project that demonstrates end-to-end ML engineering skills suitable for ML roles at FAANG companies (especially Meta).

The project should progress from baseline models to a full DLRM implementation, include a serving layer, and be polished enough for a recruiter to review.

---

## Project Structure

Create the following directory layout:

```
ctr-dlrm/
├── README.md                    # Polished project README (see Section 9)
├── LICENSE                      # MIT License
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Containerized deployment
├── docker-compose.yml           # Multi-service orchestration
├── .gitignore
├── setup.py                     # Package setup
│
├── configs/
│   ├── default.yaml             # Default training config
│   ├── small.yaml               # Quick training config (for testing)
│   └── production.yaml          # Full training config
│
├── data/
│   ├── download.sh              # Script to download Criteo dataset
│   ├── README.md                # Data documentation
│   └── sample/                  # Small sample for quick testing
│       └── train_sample.csv
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py          # Criteo dataset downloader
│   │   ├── preprocess.py        # Feature engineering & preprocessing
│   │   └── dataloader.py        # PyTorch DataLoader for Criteo
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── dense.py             # Dense (numerical) feature processing
│   │   └── sparse.py            # Sparse (categorical) feature hashing/encoding
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline_lr.py       # Logistic Regression baseline
│   │   ├── baseline_xgb.py      # XGBoost baseline
│   │   ├── dlrm.py              # DLRM model (main implementation)
│   │   └── components/
│   │       ├── __init__.py
│   │       ├── embedding.py     # Embedding tables for sparse features
│   │       ├── mlp.py           # Bottom MLP and Top MLP
│   │       └── interaction.py   # Feature interaction layer (dot product)
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py           # Training loop with logging
│   │   ├── metrics.py           # AUC, log loss, accuracy
│   │   └── early_stopping.py    # Early stopping callback
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluate.py          # Model evaluation pipeline
│   │   └── compare.py           # Compare all models (LR vs XGB vs DLRM)
│   │
│   └── serving/
│       ├── __init__.py
│       ├── app.py               # FastAPI serving application
│       ├── schemas.py           # Pydantic request/response schemas
│       └── predictor.py         # Model loading and inference
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis
│   ├── 02_baseline_models.ipynb # Baseline experiments
│   ├── 03_dlrm_training.ipynb   # DLRM training walkthrough
│   ├── 04_model_comparison.ipynb # Results comparison
│   └── 05_error_analysis.ipynb  # Deep dive into model errors
│
├── scripts/
│   ├── train.py                 # Main training script (CLI)
│   ├── evaluate.py              # Evaluation script
│   ├── serve.py                 # Launch FastAPI server
│   └── export_model.py          # Export model for serving
│
├── dashboard/
│   ├── app.py                   # Streamlit dashboard
│   ├── pages/
│   │   ├── data_explorer.py     # EDA visualizations
│   │   ├── model_metrics.py     # Training metrics & comparisons
│   │   └── live_predict.py      # Interactive prediction demo
│   └── assets/
│       └── architecture.png     # DLRM architecture diagram
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py             # Data pipeline tests
│   ├── test_model.py            # Model architecture tests
│   ├── test_training.py         # Training loop tests
│   └── test_api.py              # API endpoint tests
│
└── docs/
    ├── architecture.md          # Detailed architecture documentation
    ├── training_guide.md        # How to train from scratch
    └── deployment_guide.md      # How to deploy
```

---

## Section 1: Dataset — Criteo Display Advertising Challenge

### Source
- **Primary**: Kaggle Criteo Display Advertising Challenge
  - URL: https://www.kaggle.com/c/criteo-display-ad-challenge
- **Alternative**: Criteo 1TB Click Logs on HuggingFace
  - URL: https://huggingface.co/datasets/criteo/CriteoClickLogs
- For development/testing, use the Kaggle version (~11GB, ~45.8M rows)

### Dataset Details
- **Rows**: ~45,840,617 training examples
- **Label**: Binary (1 = ad clicked, 0 = not clicked)
- **Dense features**: 13 columns (I1–I13) — integer/count features (numerical)
- **Sparse features**: 26 columns (C1–C26) — categorical features hashed to 32-bit hex strings
- **Class distribution**: ~25% positive (clicked), ~75% negative (not clicked) — already subsampled
- **Missing values**: Present in both dense and sparse columns — fields are empty when missing
- **Format**: TSV (tab-separated), no header row

### Download Script (`data/download.sh`)
```bash
#!/bin/bash
# Download Criteo Kaggle dataset
# Option 1: From Kaggle (requires kaggle CLI + API key)
kaggle competitions download -c criteo-display-ad-challenge -p data/raw/

# Option 2: Direct download
wget https://s3-eu-west-1.amazonaws.com/criteo-labs/dac.tar.gz -P data/raw/
tar -xzf data/raw/dac.tar.gz -C data/raw/
```

### Preprocessing Pipeline (`src/data/preprocess.py`)

Implement the following steps:

1. **Load data**: Read TSV with pandas or use chunked reading for memory efficiency
2. **Column naming**: Assign names — `label`, `I1`..`I13` (dense), `C1`..`C26` (sparse)
3. **Handle missing dense values**: Fill with 0 or column median (track which strategy used)
4. **Log-transform dense features**: Apply `log(x + 1)` for count features (reduces skew)
5. **Normalize dense features**: StandardScaler or MinMaxScaler — save the scaler for serving
6. **Handle missing sparse values**: Fill with a dedicated "missing" token string
7. **Hash sparse features**: Apply feature hashing to map high-cardinality categoricals to fixed-size index space
   - Use a configurable hash bucket size (default: 1,000,000 per feature, or tune per feature based on cardinality)
   - Store the hash function parameters for reproducibility
8. **Train/validation/test split**: 
   - Since data is chronologically ordered, use a time-based split
   - Train: first 80% of rows
   - Validation: next 10%
   - Test: final 10%
   - **Do NOT shuffle** before splitting (preserves temporal ordering)
9. **Save processed data**: Store as `.npz` or `.parquet` for fast reloading
10. **Create a small sample**: Save first 100,000 rows as `data/sample/train_sample.csv` for rapid development

### PyTorch DataLoader (`src/data/dataloader.py`)

```python
# Implement a custom Dataset class that:
# - Loads preprocessed data from disk efficiently (memory-mapped if possible)
# - Returns a dict with keys: 'dense_features', 'sparse_features', 'label'
# - dense_features: FloatTensor of shape (13,)
# - sparse_features: LongTensor of shape (26,) — indices into embedding tables
# - label: FloatTensor of shape (1,) — 0.0 or 1.0
# - Supports configurable batch_size (default 2048 for training)
# - Uses num_workers=4 and pin_memory=True for GPU training
```

---

## Section 2: Feature Engineering

### Dense Features (`src/features/dense.py`)

```python
class DenseFeatureProcessor:
    """
    Process the 13 dense (integer/count) features.
    
    Steps:
    1. Fill missing values (strategy: 'zero' or 'median')
    2. Log-transform: log(x + 1) — since these are count features
    3. Normalize: StandardScaler (zero mean, unit variance)
    
    Must support:
    - fit(data) — learn statistics from training data
    - transform(data) — apply to any split
    - save(path) / load(path) — persist for serving
    """
```

### Sparse Features (`src/features/sparse.py`)

```python
class SparseFeatureProcessor:
    """
    Process the 26 sparse (categorical) features.
    
    Each categorical column has very high cardinality (some >10M unique values).
    We use feature hashing to map them to a fixed index space.
    
    Steps:
    1. Fill missing values with '__MISSING__' token
    2. Apply MurmurHash3 (or similar) to map hex strings → integer indices
    3. Modulo by hash_bucket_size to get final embedding table index
    
    Config:
    - hash_bucket_sizes: list of 26 integers, one per feature
      - Default: all 1,000,000 (good balance of memory vs collisions)
      - Can be tuned per-feature based on cardinality analysis in EDA
    
    Must support:
    - transform(data) — stateless (hashing is deterministic)
    - get_embedding_table_sizes() — returns list of (num_embeddings,) for each feature
    - save_config(path) / load_config(path) — persist hash config for serving
    """
```

---

## Section 3: Model Implementations

### 3.1 Baseline — Logistic Regression (`src/models/baseline_lr.py`)

```python
"""
Simple logistic regression baseline using scikit-learn.

Feature engineering for LR:
- Dense features: log-transformed + normalized (same as DLRM pipeline)
- Sparse features: one-hot or hashed feature vectors (use sklearn's HashingVectorizer)

Target AUC: ~0.78 (this sets the floor)
Log the following metrics: AUC-ROC, log loss, accuracy, precision, recall

Use sklearn.linear_model.LogisticRegression with:
- solver='lbfgs' or 'saga' for large datasets
- max_iter=100
- C=1.0 (can tune)

If the full dataset doesn't fit in memory for sklearn, subsample to ~5M rows
or use SGDClassifier with log loss for out-of-core training.
"""
```

### 3.2 Baseline — XGBoost (`src/models/baseline_xgb.py`)

```python
"""
XGBoost gradient boosting baseline.

Feature engineering for XGBoost:
- Dense features: log-transformed (no normalization needed for tree models)
- Sparse features: label-encoded integer indices (trees handle categoricals natively)

Target AUC: ~0.79-0.80

Use xgboost.XGBClassifier with:
- n_estimators=200
- max_depth=8
- learning_rate=0.1
- subsample=0.8
- colsample_bytree=0.8
- eval_metric='auc'
- early_stopping_rounds=10
- tree_method='hist' (fast for large data)
- enable_categorical=True (if using XGBoost >= 1.6)

Log feature importance (top 20 features) for analysis.
"""
```

### 3.3 DLRM Model (`src/models/dlrm.py`)

This is the core of the project. Implement DLRM from scratch in PyTorch. **Annotate every component with clear docstrings explaining WHY, not just what.**

Reference paper: "Deep Learning Recommendation Model for Personalization and Recommendation Systems" (arXiv:1906.00091)

#### Architecture Components

**Embedding Tables** (`src/models/components/embedding.py`):
```python
class SparseEmbedding(nn.Module):
    """
    Embedding tables for sparse categorical features.
    
    Each of the 26 sparse features gets its own embedding table.
    Input: integer indices (after feature hashing)
    Output: dense embedding vectors
    
    Architecture:
    - 26 separate nn.EmbeddingBag layers (one per sparse feature)
    - Each maps: index → embedding vector of size `embedding_dim`
    - Use mode='sum' for multi-hot features (or 'mean')
    - Initialize with uniform distribution: Xavier/Glorot init
    
    Parameters:
    - embedding_table_sizes: list of 26 integers (from SparseFeatureProcessor)
    - embedding_dim: int (default 64, configurable: 16, 32, 64, 128)
    
    Forward:
    - Input: LongTensor of shape (batch_size, 26)
    - Output: list of 26 tensors, each of shape (batch_size, embedding_dim)
    
    IMPORTANT: This is where most of the model parameters live.
    For 26 tables × 1M entries × 64 dim = ~6.6B parameters (if full size).
    In practice, use smaller hash buckets for portfolio project.
    """
```

**Bottom MLP** (`src/models/components/mlp.py`):
```python
class BottomMLP(nn.Module):
    """
    Processes dense (numerical) features into an embedding-sized vector.
    
    Purpose: Transform the 13 dense features into the same dimensional space
    as the sparse embeddings, so they can interact in the interaction layer.
    
    Architecture:
    - Input: (batch_size, 13) — the 13 dense features
    - Linear(13, 256) → ReLU
    - Linear(256, 128) → ReLU  
    - Linear(128, embedding_dim) → ReLU
    - Output: (batch_size, embedding_dim)
    
    The output dimension MUST match the sparse embedding_dim so that
    dot products in the interaction layer are valid.
    
    Configurable: layer sizes via config (default: [256, 128, embedding_dim])
    Use nn.Sequential with Linear + ReLU pairs.
    Apply batch normalization optionally (configurable).
    """
```

**Top MLP**:
```python
class TopMLP(nn.Module):
    """
    Final prediction layers that take interaction features and predict P(click).
    
    Architecture:
    - Input: concatenation of interaction output + bottom MLP output
      - Interaction output size = (num_sparse + 1) * (num_sparse + 2) / 2
        (upper triangle of dot product matrix including self-interactions)
        For 26 sparse + 1 dense = 27 vectors → 27*28/2 = 378 interaction features
        Plus the bottom MLP output (embedding_dim) concatenated
    - Linear(input_dim, 512) → ReLU
    - Linear(512, 256) → ReLU
    - Linear(256, 1) → Sigmoid
    - Output: (batch_size, 1) — probability of click
    
    Configurable: layer sizes via config (default: [512, 256, 1])
    """
```

**Feature Interaction Layer** (`src/models/components/interaction.py`):
```python
class DotInteraction(nn.Module):
    """
    Computes pairwise dot products between all feature vectors.
    
    This is the KEY innovation of DLRM — instead of simple concatenation,
    DLRM computes explicit second-order feature interactions via dot products.
    
    Input: 
    - bottom_mlp_output: (batch_size, embedding_dim) — from dense features
    - sparse_embeddings: list of 26 tensors, each (batch_size, embedding_dim)
    
    Process:
    1. Stack all 27 vectors: (batch_size, 27, embedding_dim)
    2. Compute batch matrix multiplication: 
       interactions = torch.bmm(stacked, stacked.transpose(1, 2))
       Result: (batch_size, 27, 27) — pairwise dot products
    3. Extract upper triangle (including diagonal) to avoid redundancy:
       Use torch.triu_indices to get indices
       Result: (batch_size, 378) — flattened interaction features
    4. Concatenate with bottom MLP output: (batch_size, 378 + embedding_dim)
    
    Output: (batch_size, 378 + embedding_dim)
    
    WHY dot products?
    - Captures second-order feature interactions explicitly
    - Mimics factorization machines but within a deep learning framework
    - More expressive than simple concatenation
    - Computationally efficient via batch matrix multiply
    """
```

**Full DLRM Assembly** (`src/models/dlrm.py`):
```python
class DLRM(nn.Module):
    """
    Deep Learning Recommendation Model.
    
    Full forward pass:
    1. Dense features → Bottom MLP → dense_embedding (batch, emb_dim)
    2. Sparse features → Embedding Tables → list of 26 × (batch, emb_dim)
    3. [dense_embedding] + sparse_embeddings → DotInteraction → (batch, interaction_dim)
    4. interaction_output → Top MLP → sigmoid → P(click) (batch, 1)
    
    Loss: Binary Cross-Entropy (BCELoss or BCEWithLogitsLoss)
    Optimizer: Adagrad (as used in Meta's implementation)
      - lr=0.1 for embeddings (sparse parameters)
      - lr=0.01 for MLP parameters (dense parameters)
      - This dual learning rate is important for convergence
    
    Default config:
    - embedding_dim: 64
    - bottom_mlp_sizes: [256, 128, 64]
    - top_mlp_sizes: [512, 256, 1]
    - hash_bucket_sizes: [1000000] * 26 (or tuned per feature)
    - learning_rate_dense: 0.01
    - learning_rate_sparse: 0.1
    - batch_size: 2048
    """
    
    def __init__(self, config):
        # Initialize all components
        pass
    
    def forward(self, dense_features, sparse_features):
        # Full forward pass as described above
        # Return logits (pre-sigmoid) if using BCEWithLogitsLoss
        # Or return probabilities if using BCELoss
        pass
```

---

## Section 4: Training Pipeline

### Trainer (`src/training/trainer.py`)

```python
"""
Training loop with the following features:

1. Mixed precision training (torch.cuda.amp) for speed — optional, configurable
2. Gradient clipping (max_norm=1.0)
3. Learning rate scheduling:
   - Warmup for first 1000 steps (linear warmup)
   - Then constant or cosine decay
4. Dual optimizer setup:
   - Adagrad for embedding parameters (lr=0.1)
   - Adagrad (or Adam) for MLP parameters (lr=0.01)
5. Logging to console + optionally to Weights & Biases (wandb):
   - Log every 1000 steps: loss, AUC, learning rate
   - Log every epoch: validation AUC, validation loss
6. Checkpointing:
   - Save best model (by validation AUC)
   - Save latest model (for resuming)
   - Save optimizer state for resuming
7. Early stopping:
   - Monitor validation AUC
   - Patience: 3 epochs
   - Min delta: 0.0001
8. Progress tracking:
   - Use tqdm for progress bars
   - Show: epoch, step, loss, AUC, time/step

Training config (via YAML):
- epochs: 3 (Criteo converges fast)
- batch_size: 2048
- eval_every_n_steps: 5000
- save_dir: checkpoints/
- device: 'cuda' if available, else 'cpu'
- seed: 42 (for reproducibility)
"""
```

### Metrics (`src/training/metrics.py`)

```python
"""
Implement the following metrics:

1. AUC-ROC (primary metric) — use sklearn.metrics.roc_auc_score
2. Log Loss (Binary Cross-Entropy) — use sklearn.metrics.log_loss
3. Accuracy 
4. Precision / Recall / F1 at threshold 0.5
5. Calibration: mean predicted prob vs actual CTR

All metrics should:
- Support batched computation (accumulate predictions, compute at end)
- Be loggable as a dictionary
- Include confidence intervals via bootstrap (optional, for final evaluation)
"""
```

### Training Script (`scripts/train.py`)

```python
"""
CLI training script. Usage examples:

# Train DLRM with default config
python scripts/train.py --model dlrm --config configs/default.yaml

# Train on small sample for testing
python scripts/train.py --model dlrm --config configs/small.yaml --data data/sample/

# Train baseline models
python scripts/train.py --model lr
python scripts/train.py --model xgb

# Resume training from checkpoint
python scripts/train.py --model dlrm --resume checkpoints/latest.pt

Arguments:
- --model: 'lr', 'xgb', 'dlrm'
- --config: path to YAML config
- --data: path to data directory
- --resume: path to checkpoint
- --device: 'cuda' or 'cpu'
- --seed: random seed (default 42)
- --wandb: enable W&B logging (flag)
- --experiment-name: name for this run
"""
```

---

## Section 5: Evaluation & Model Comparison

### Evaluation Pipeline (`src/evaluation/evaluate.py`)

```python
"""
Evaluate a trained model on the test set.

Output:
1. All metrics from Section 4 metrics
2. ROC curve (save as PNG)
3. Precision-Recall curve (save as PNG)
4. Calibration plot (save as PNG)
5. Prediction distribution histogram (save as PNG)
6. Per-feature importance analysis (for XGBoost)
7. Embedding visualization via t-SNE (for DLRM — sample 10K points)
8. Save all results to JSON for comparison
"""
```

### Model Comparison (`src/evaluation/compare.py`)

```python
"""
Compare all three models side-by-side.

Generate a comparison table:
| Model              | AUC-ROC | Log Loss | Accuracy | Params  | Inference (ms) |
|--------------------|---------|----------|----------|---------|----------------|
| Logistic Regression| 0.780   | 0.470    | 0.769    | 39      | 0.1            |
| XGBoost            | 0.795   | 0.458    | 0.778    | ~200 trees| 1.2          |
| DLRM (ours)        | 0.805   | 0.445    | 0.785    | ~2.5M   | 2.3            |

(These are approximate target numbers — your actual results may vary slightly)

Also generate:
- Overlay ROC curves for all 3 models on one plot
- Bar chart comparing AUC across models
- Inference latency comparison
- Memory footprint comparison
"""
```

---

## Section 6: Serving Layer

### FastAPI Application (`src/serving/app.py`)

```python
"""
FastAPI serving application for real-time CTR prediction.

Endpoints:

1. POST /predict
   - Input: JSON with dense_features (list of 13 floats) and sparse_features (list of 26 strings)
   - Output: {"click_probability": 0.73, "model_version": "dlrm-v1", "latency_ms": 2.3}
   
2. POST /predict/batch
   - Input: JSON with list of ad feature sets
   - Output: list of predictions
   
3. GET /health
   - Returns model status, version, uptime
   
4. GET /metrics
   - Returns serving metrics: request count, avg latency, p99 latency

Features:
- Load model once at startup (in lifespan event)
- Preprocessing pipeline included (feature hashing, normalization)
- Input validation via Pydantic schemas
- Request logging
- Error handling with meaningful messages
- CORS enabled for dashboard access
"""
```

### Pydantic Schemas (`src/serving/schemas.py`)

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class AdFeatures(BaseModel):
    dense_features: List[float] = Field(..., min_length=13, max_length=13, 
        description="13 numerical features (I1-I13)")
    sparse_features: List[str] = Field(..., min_length=26, max_length=26,
        description="26 categorical features (C1-C26) as hex strings")

class PredictionResponse(BaseModel):
    click_probability: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    latency_ms: float

class BatchPredictionRequest(BaseModel):
    ads: List[AdFeatures]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded: bool
    uptime_seconds: float
```

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
COPY checkpoints/ checkpoints/

EXPOSE 8000
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yml

```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./checkpoints:/app/checkpoints
    environment:
      - MODEL_PATH=/app/checkpoints/best_model.pt
      - DEVICE=cpu
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  dashboard:
    build:
      context: .
      dockerfile: Dockerfile.dashboard
    ports:
      - "8501:8501"
    depends_on:
      - api
    environment:
      - API_URL=http://api:8000
```

---

## Section 7: Streamlit Dashboard

### Dashboard App (`dashboard/app.py`)

Build a multi-page Streamlit dashboard with three pages:

**Page 1: Data Explorer** (`dashboard/pages/data_explorer.py`)
- Show dataset statistics (num rows, class balance, missing value rates)
- Dense feature distributions (histograms for I1–I13)
- Sparse feature cardinality bar chart
- Correlation heatmap for dense features
- Sample data viewer (first 100 rows)

**Page 2: Model Metrics** (`dashboard/pages/model_metrics.py`)
- Side-by-side comparison table (LR vs XGBoost vs DLRM)
- Interactive ROC curve overlay (plotly)
- Training loss curve over epochs/steps
- AUC progression during training
- Confusion matrix at different thresholds (with a slider)
- Feature importance from XGBoost

**Page 3: Live Predictions** (`dashboard/pages/live_predict.py`)
- Input form: 13 number inputs for dense features, 26 text inputs for sparse features
- "Predict" button that calls the FastAPI endpoint
- Display: click probability with a gauge chart
- Pre-filled example buttons: "High CTR Example", "Low CTR Example", "Random Sample"
- Batch upload: CSV upload → predictions for all rows → download results

---

## Section 8: Testing

### Test Suite

```python
# tests/test_data.py
"""
- Test data download script creates expected files
- Test preprocessing handles missing values correctly
- Test preprocessing output shapes match expectations
- Test train/val/test split ratios are correct
- Test dataloader returns correct tensor shapes and dtypes
- Test sample data can be loaded and processed
"""

# tests/test_model.py
"""
- Test DLRM forward pass with random input produces correct output shape
- Test bottom MLP output dimension matches embedding_dim
- Test each embedding table output matches embedding_dim
- Test interaction layer output dimension is correct (378 + emb_dim)
- Test model produces probabilities in [0, 1] range
- Test model can handle a full batch (2048)
- Test model can be saved and loaded
- Test model parameter count matches expectations
"""

# tests/test_training.py
"""
- Test one training step reduces loss
- Test gradient flow (no dead layers)
- Test checkpoint save/load preserves weights exactly
- Test early stopping triggers after patience epochs
- Test metrics computation matches sklearn
"""

# tests/test_api.py
"""
- Test /health returns 200
- Test /predict with valid input returns valid response
- Test /predict with invalid input returns 422 with helpful error
- Test /predict/batch works with multiple inputs
- Test prediction values are in [0, 1]
- Test latency is reported in response
"""
```

Run with: `pytest tests/ -v --cov=src`

---

## Section 9: README.md

Create a polished README with these sections:

```markdown
# 🎯 Ad Click-Through Rate Prediction with DLRM

> Predicting ad clicks using Meta's Deep Learning Recommendation Model (DLRM) architecture, 
> trained on the Criteo Display Advertising dataset.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 🏗️ Architecture

[Include DLRM architecture diagram here — create with matplotlib or mermaid]

Brief explanation of how DLRM processes dense + sparse features through 
embedding tables, feature interaction, and top MLP to produce click predictions.

## 📊 Results

| Model | AUC-ROC | Log Loss | Params | Inference |
|-------|---------|----------|--------|-----------|
| Logistic Regression | 0.78x | 0.47x | 39 | <1ms |
| XGBoost | 0.79x | 0.45x | ~50K | ~1ms |
| **DLRM (ours)** | **0.80x** | **0.44x** | **~2.5M** | ~2ms |

## 🔑 Key Takeaways

- DLRM's dot-product interaction layer captures second-order feature 
  interactions that baselines miss
- [Insert 2-3 specific findings from your experiments]
- Business framing: "A 0.01 AUC improvement at Meta's scale of ~10B daily
  ad impressions translates to significant revenue impact"

## 🚀 Quick Start

### Install
git clone ... && pip install -r requirements.txt

### Train
python scripts/train.py --model dlrm --config configs/default.yaml

### Serve
docker-compose up

### Dashboard  
streamlit run dashboard/app.py

## 📁 Project Structure
[abbreviated tree]

## 🔬 Technical Deep Dive
Link to docs/architecture.md

## 📚 References
- DLRM Paper: arXiv:1906.00091
- Meta's DLRM repo: github.com/facebookresearch/dlrm
- Criteo Dataset: kaggle.com/c/criteo-display-ad-challenge
```

---

## Section 10: Configuration Files

### `configs/default.yaml`
```yaml
# Default training configuration
data:
  path: "data/processed/"
  batch_size: 2048
  num_workers: 4
  pin_memory: true

features:
  dense_dim: 13
  sparse_features: 26
  hash_bucket_sizes: [1000000, 1000000, 1000000, 1000000, 1000000,
                      1000000, 1000000, 1000000, 1000000, 1000000,
                      1000000, 1000000, 1000000, 1000000, 1000000,
                      1000000, 1000000, 1000000, 1000000, 1000000,
                      1000000, 1000000, 1000000, 1000000, 1000000,
                      1000000]
  missing_value_strategy: "zero"  # or "median"

model:
  embedding_dim: 64
  bottom_mlp_sizes: [256, 128, 64]
  top_mlp_sizes: [512, 256, 1]
  interaction_type: "dot"  # or "cat" for concatenation (ablation)
  dropout: 0.0

training:
  epochs: 3
  learning_rate_dense: 0.01
  learning_rate_sparse: 0.1
  optimizer: "adagrad"
  weight_decay: 0.0
  gradient_clip_norm: 1.0
  warmup_steps: 1000
  eval_every_n_steps: 5000
  seed: 42

early_stopping:
  enabled: true
  patience: 3
  min_delta: 0.0001
  monitor: "val_auc"

checkpointing:
  save_dir: "checkpoints/"
  save_best: true
  save_latest: true

logging:
  log_every_n_steps: 1000
  wandb: false
  experiment_name: "dlrm-criteo"
```

### `configs/small.yaml`
```yaml
# Quick testing config — use with data/sample/
data:
  path: "data/sample/"
  batch_size: 256
  num_workers: 2
  pin_memory: false

features:
  dense_dim: 13
  sparse_features: 26
  hash_bucket_sizes: [10000, 10000, 10000, 10000, 10000,
                      10000, 10000, 10000, 10000, 10000,
                      10000, 10000, 10000, 10000, 10000,
                      10000, 10000, 10000, 10000, 10000,
                      10000, 10000, 10000, 10000, 10000,
                      10000]
  missing_value_strategy: "zero"

model:
  embedding_dim: 16
  bottom_mlp_sizes: [64, 32, 16]
  top_mlp_sizes: [128, 64, 1]
  interaction_type: "dot"
  dropout: 0.0

training:
  epochs: 5
  learning_rate_dense: 0.01
  learning_rate_sparse: 0.1
  optimizer: "adagrad"
  weight_decay: 0.0
  gradient_clip_norm: 1.0
  warmup_steps: 100
  eval_every_n_steps: 500
  seed: 42

early_stopping:
  enabled: false

checkpointing:
  save_dir: "checkpoints/"
  save_best: true
  save_latest: true

logging:
  log_every_n_steps: 100
  wandb: false
  experiment_name: "dlrm-criteo-small"
```

---

## Section 11: Requirements

### `requirements.txt`
```
# Core ML
torch>=2.0.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
xgboost>=2.0.0

# Data
pyarrow>=14.0.0
mmh3>=4.0.0  # MurmurHash3 for feature hashing

# Training
tqdm>=4.65.0
pyyaml>=6.0.0
wandb>=0.15.0  # optional, for experiment tracking

# Serving
fastapi>=0.100.0
uvicorn>=0.23.0
pydantic>=2.0.0

# Dashboard
streamlit>=1.28.0
plotly>=5.18.0
altair>=5.0.0

# Visualization & Analysis
matplotlib>=3.7.0
seaborn>=0.12.0

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0
httpx>=0.25.0  # for testing FastAPI

# Utilities
python-dotenv>=1.0.0
```

---

## Section 12: Implementation Order (Step by Step)

Follow this exact order to build the project incrementally. Each step should result in runnable, testable code before moving to the next.

### Phase 1: Foundation (Day 1-2)
1. Set up project structure (all directories, empty `__init__.py` files)
2. Create `requirements.txt` and install dependencies
3. Write `data/download.sh` and download dataset (or create sample)
4. Implement `src/data/preprocess.py` — get data loading and preprocessing working
5. Implement `src/data/dataloader.py` — verify batch shapes are correct
6. Create `notebooks/01_eda.ipynb` — understand the data

### Phase 2: Baselines (Day 3-4)
7. Implement `src/features/dense.py` and `src/features/sparse.py`
8. Implement `src/models/baseline_lr.py` — train, evaluate, log AUC
9. Implement `src/models/baseline_xgb.py` — train, evaluate, log AUC
10. Create `notebooks/02_baseline_models.ipynb` — document baseline results
11. Implement `src/training/metrics.py`

### Phase 3: DLRM (Day 5-8)
12. Implement `src/models/components/embedding.py`
13. Implement `src/models/components/mlp.py` (Bottom + Top MLP)
14. Implement `src/models/components/interaction.py` (DotInteraction)
15. Assemble `src/models/dlrm.py` — test forward pass with random data
16. Write `tests/test_model.py` — verify all shapes and ranges
17. Implement `src/training/trainer.py` — training loop
18. Implement `src/training/early_stopping.py`
19. Create `scripts/train.py` — CLI entry point
20. Train DLRM on sample data first, then full dataset
21. Create `notebooks/03_dlrm_training.ipynb`

### Phase 4: Evaluation (Day 9-10)
22. Implement `src/evaluation/evaluate.py`
23. Implement `src/evaluation/compare.py`
24. Generate all comparison plots and tables
25. Create `notebooks/04_model_comparison.ipynb`
26. Create `notebooks/05_error_analysis.ipynb`

### Phase 5: Production (Day 11-13)
27. Implement `src/serving/schemas.py`
28. Implement `src/serving/predictor.py`
29. Implement `src/serving/app.py`
30. Write `tests/test_api.py`
31. Create `Dockerfile` and `docker-compose.yml`
32. Test serving pipeline end-to-end

### Phase 6: Dashboard & Polish (Day 14)
33. Build `dashboard/app.py` with all three pages
34. Write `README.md` with results, architecture diagram, and instructions
35. Write `docs/architecture.md`
36. Create config files
37. Final cleanup: linting, type hints, docstrings
38. Run full test suite: `pytest tests/ -v --cov=src`

---

## Section 13: Key Technical Notes

### Performance Tips
- Use `torch.cuda.amp` mixed precision if GPU is available
- For the Criteo dataset, data loading is often the bottleneck — use `num_workers=4` and `pin_memory=True`
- If memory is limited, process data in chunks and save as memory-mapped files
- For serving, use `torch.jit.script` or `torch.jit.trace` for faster inference
- Batch inference is much faster than single-sample — expose a batch endpoint

### Common Pitfalls
- **Don't shuffle the data before time-based split** — Criteo is chronologically ordered
- **Don't use the same learning rate for embeddings and MLPs** — embeddings need higher LR
- **Watch for NaN losses** — can happen with bad initialization or too-high learning rate
- **Sparse feature cardinality varies wildly** — some columns have <100 unique values, others >10M
- **The interaction layer output is quadratic in the number of features** — 27 features → 378 interaction terms

### What Makes This Portfolio-Ready
1. **Annotated code**: Every class and function has clear docstrings explaining the WHY
2. **Model progression**: LR → XGBoost → DLRM shows systematic thinking
3. **Production serving**: FastAPI + Docker shows you can ship, not just train
4. **Business framing**: README ties AUC improvements to ad revenue impact
5. **Reproducibility**: Configs, seeds, requirements, Dockerfile
6. **Testing**: Actual unit tests, not just notebooks
7. **Live demo**: Streamlit dashboard makes it tangible

---

## Section 14: Reference Links

- **DLRM Paper**: https://arxiv.org/abs/1906.00091
- **Meta's Official DLRM Repo**: https://github.com/facebookresearch/dlrm
- **Meta's DLRM Datasets**: https://github.com/facebookresearch/dlrm_datasets
- **TorchRec (Meta's production recsys library)**: https://github.com/meta-pytorch/torchrec
- **NVIDIA DLRM Implementation**: https://github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/Recommendation/DLRM
- **Criteo Kaggle Competition**: https://www.kaggle.com/c/criteo-display-ad-challenge
- **Criteo 1TB Dataset**: https://huggingface.co/datasets/criteo/CriteoClickLogs
- **Criteo Dataset Analysis**: https://www.shaped.ai/blog/criteo-dataset-tackling-large-scale-click-through-rate-prediction
