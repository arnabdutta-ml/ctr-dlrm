"""FastAPI serving application for real-time CTR prediction."""

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.serving.predictor import DLRMPredictor, MockPredictor
from src.serving.schemas import (
    AdFeatures,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    MetricsResponse,
    PredictionResponse,
)

# Global state
predictor = None
start_time = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup, clean up on shutdown."""
    global predictor, start_time
    start_time = time.time()

    model_path = os.environ.get("MODEL_PATH", "checkpoints/best_model.pt")
    processor_dir = os.environ.get("PROCESSOR_DIR", "data/processed/")
    device = os.environ.get("DEVICE", "cpu")
    use_mock = os.environ.get("USE_MOCK_PREDICTOR", "false").lower() == "true"

    if use_mock or not os.path.exists(model_path):
        print("Using mock predictor (no trained model found)")
        predictor = MockPredictor()
    else:
        # Parse config from environment or use defaults
        embedding_dim = int(os.environ.get("EMBEDDING_DIM", "64"))
        predictor = DLRMPredictor(
            model_path=model_path,
            processor_dir=processor_dir,
            embedding_table_sizes=[1_000_000] * 26,
            embedding_dim=embedding_dim,
            device=device,
        )
        print(f"Loaded DLRM model from {model_path}")

    yield

    predictor = None


app = FastAPI(
    title="CTR Prediction API",
    description="Real-time Click-Through Rate prediction using DLRM",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: AdFeatures) -> PredictionResponse:
    """Predict click probability for a single ad."""
    prob, latency_ms = predictor.predict_single(
        request.dense_features, request.sparse_features
    )
    return PredictionResponse(
        click_probability=prob,
        model_version=predictor.model_version,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict click probabilities for a batch of ads."""
    dense_batch = [ad.dense_features for ad in request.ads]
    sparse_batch = [ad.sparse_features for ad in request.ads]

    start = time.perf_counter()
    probs = predictor.predict(dense_batch, sparse_batch)
    total_latency = (time.perf_counter() - start) * 1000
    per_item_latency = total_latency / max(len(probs), 1)

    predictions = [
        PredictionResponse(
            click_probability=p,
            model_version=predictor.model_version,
            latency_ms=round(per_item_latency, 3),
        )
        for p in probs
    ]
    return BatchPredictionResponse(predictions=predictions)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_version=predictor.model_version if predictor else "none",
        model_loaded=predictor is not None,
        uptime_seconds=round(time.time() - start_time, 1) if start_time else 0,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    """Return serving metrics."""
    if predictor is None:
        return MetricsResponse(
            total_requests=0, avg_latency_ms=0.0, p99_latency_ms=0.0
        )
    m = predictor.get_metrics()
    return MetricsResponse(**m)
