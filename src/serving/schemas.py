"""Pydantic request/response schemas for the serving API."""

from pydantic import BaseModel, Field


class AdFeatures(BaseModel):
    dense_features: list[float] = Field(
        ...,
        min_length=13,
        max_length=13,
        description="13 numerical features (I1-I13)",
    )
    sparse_features: list[str] = Field(
        ...,
        min_length=26,
        max_length=26,
        description="26 categorical features (C1-C26) as hex strings",
    )


class PredictionResponse(BaseModel):
    click_probability: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    ads: list[AdFeatures]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded: bool
    uptime_seconds: float


class MetricsResponse(BaseModel):
    total_requests: int
    avg_latency_ms: float
    p99_latency_ms: float
