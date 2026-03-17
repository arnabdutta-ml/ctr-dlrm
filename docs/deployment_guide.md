# Deployment Guide

## Local Development

### Start the API server

```bash
# With a trained model
python scripts/serve.py --model-path checkpoints/best_model.pt --processor-dir data/processed/

# With mock predictor (no model needed)
python scripts/serve.py --mock
```

The API will be available at `http://localhost:8000`.

### Start the dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard available at `http://localhost:8501`.

## Docker Deployment

### Build and run

```bash
docker-compose up --build
```

This starts:
- **API**: `http://localhost:8000`
- **Dashboard**: `http://localhost:8501`

### API only

```bash
docker build -t ctr-dlrm .
docker run -p 8000:8000 -v $(pwd)/checkpoints:/app/checkpoints ctr-dlrm
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/predict` | Single ad prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/health` | Health check |
| GET | `/metrics` | Serving metrics |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dense_features": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    "sparse_features": ["abc123", "def456", "gh7890", "ij1234", "kl5678",
                         "mn9012", "op3456", "qr7890", "st1234", "uv5678",
                         "wx9012", "yz3456", "ab7890", "cd1234", "ef5678",
                         "gh9012", "ij3456", "kl7890", "mn1234", "op5678",
                         "qr9012", "st3456", "uv7890", "wx1234", "yz5678",
                         "ab9012"]
  }'
```

## Model Export

```bash
# Export state dict
python scripts/export_model.py --checkpoint checkpoints/best_model.pt --output model_export.pt

# Export TorchScript (for C++ inference)
python scripts/export_model.py --checkpoint checkpoints/best_model.pt --output model.ts --torchscript
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `checkpoints/best_model.pt` | Path to model checkpoint |
| `PROCESSOR_DIR` | `data/processed/` | Path to preprocessor configs |
| `DEVICE` | `cpu` | Inference device (`cpu` or `cuda`) |
| `USE_MOCK_PREDICTOR` | `false` | Use mock predictor for testing |
| `EMBEDDING_DIM` | `64` | Embedding dimension (must match trained model) |
