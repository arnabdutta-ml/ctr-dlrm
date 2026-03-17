# Data

## Criteo Display Advertising Challenge Dataset

- **Source**: [Kaggle](https://www.kaggle.com/c/criteo-display-ad-challenge)
- **Rows**: ~45.8M training examples
- **Label**: Binary (1 = clicked, 0 = not clicked)
- **Dense features**: 13 columns (I1–I13) — integer/count features
- **Sparse features**: 26 columns (C1–C26) — categorical features (32-bit hex strings)

## Directory Structure

```
data/
├── raw/          # Original downloaded data (not tracked in git)
├── processed/    # Preprocessed data ready for training (not tracked in git)
└── sample/       # Small sample for rapid development (tracked in git)
```

## Download

```bash
bash data/download.sh
```

## Preprocessing

```bash
python -m src.data.preprocess --input data/raw/train.txt --output data/processed/
```
