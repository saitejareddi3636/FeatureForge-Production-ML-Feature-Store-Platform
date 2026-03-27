from __future__ import annotations

import logging
from typing import Protocol

from fastapi import FastAPI, HTTPException

from src.api.schemas import HealthResponse, PredictionRequest, PredictionResponse
from src.inference.predictor import SpendPredictor
from src.utils.config import Settings
from src.utils.logging import configure_logging

settings = Settings()
configure_logging(settings.log_level)
LOGGER = logging.getLogger(__name__)


class PredictorLike(Protocol):
    def predict_customer(self, customer_id: str) -> float:
        ...


def create_app(boot_predictor: bool = True, predictor_instance: PredictorLike | None = None) -> FastAPI:
    app = FastAPI(title="Feature Store Spend Predictor", version="0.1.0")
    app.state.predictor = predictor_instance

    @app.on_event("startup")
    def startup_event() -> None:
        if app.state.predictor is None and boot_predictor:
            app.state.predictor = SpendPredictor(settings=settings)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        try:
            predictor = app.state.predictor
            if predictor is None:
                raise RuntimeError("Predictor is not initialized")
            pred = predictor.predict_customer(payload.customer_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Unhandled prediction failure for customer_id=%s", payload.customer_id)
            raise HTTPException(status_code=500, detail="Prediction failed unexpectedly") from exc

        return PredictionResponse(
            customer_id=payload.customer_id,
            predicted_spend_next_30d=round(pred, 3),
        )

    return app


app = create_app()
