from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    customer_id: str = Field(min_length=8, max_length=64)


class PredictionResponse(BaseModel):
    customer_id: str
    predicted_spend_next_30d: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    detail: str
