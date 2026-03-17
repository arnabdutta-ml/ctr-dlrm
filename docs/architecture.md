# DLRM Architecture

## Overview

The Deep Learning Recommendation Model (DLRM) is Meta's architecture for CTR prediction, described in [arXiv:1906.00091](https://arxiv.org/abs/1906.00091). It processes heterogeneous inputs (dense numerical + sparse categorical features) through parallel pathways that converge at a feature interaction layer.

## Data Flow

```
Input Layer
├── Dense Features (13 floats)
│   └── Bottom MLP: 13 → 256 → 128 → 64
│       └── Dense Embedding (batch, 64)
│
└── Sparse Features (26 categorical indices)
    └── 26 Embedding Tables: index → 64-dim vector
        └── 26 × Sparse Embedding (batch, 64)

Interaction Layer
├── Stack all 27 vectors: (batch, 27, 64)
├── Pairwise dot products: (batch, 27, 27)
├── Upper triangle extraction: (batch, 378)
└── Concatenate with dense embedding: (batch, 442)

Prediction Layer
└── Top MLP: 442 → 512 → 256 → 1 → sigmoid → P(click)
```

## Key Components

### Bottom MLP (`src/models/components/mlp.py`)

Projects 13 dense features into the same dimensional space as sparse embeddings. This alignment is necessary for the dot-product interaction layer to compute meaningful similarities.

### Embedding Tables (`src/models/components/embedding.py`)

Each of the 26 sparse features has its own embedding table. Feature hashing maps high-cardinality hex strings to fixed-size index spaces. Xavier initialization ensures stable training.

### Dot-Product Interaction (`src/models/components/interaction.py`)

The core innovation of DLRM. Instead of concatenating all features (which only allows the top MLP to learn interactions implicitly), DLRM computes **explicit pairwise dot products** between all 27 feature vectors. This is equivalent to a factorization machine operating on learned embeddings.

For 27 vectors, we get 27×28/2 = 378 interaction terms (upper triangle of the dot-product matrix).

### Top MLP

Takes the 378 interaction features + 64-dim dense embedding (442 total) and predicts P(click) through fully-connected layers.

## Training Details

- **Loss**: BCEWithLogitsLoss (numerically stable binary cross-entropy)
- **Optimizer**: Adagrad with dual learning rates
  - Embeddings (sparse): lr=0.1
  - MLPs (dense): lr=0.01
- **Gradient clipping**: max_norm=1.0
- **Warmup**: Linear warmup over first 1000 steps

## Parameter Distribution

With default settings (embedding_dim=64, hash_buckets=1M per feature):
- Embedding tables: ~1.6B parameters (26 × 1M × 64) — **dominates**
- Bottom MLP: ~37K parameters
- Top MLP: ~360K parameters
- Interaction layer: 0 learnable parameters (pure computation)

For the portfolio version with smaller hash buckets (10K), total is ~16M parameters.
