from __future__ import annotations

import logging
import time
from uuid import uuid4
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import ErrorResponse, HealthResponse, PredictionRequest, PredictionResponse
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
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor_instance
        app.state.predictor_error = None
        if app.state.predictor is None and boot_predictor:
            try:
                app.state.predictor = SpendPredictor(settings=settings)
                LOGGER.info("Predictor initialized successfully")
            except Exception as exc:
                app.state.predictor_error = str(exc)
                LOGGER.exception("Predictor failed during startup: %s", exc)
        yield

    app = FastAPI(title="Feature Store Spend Predictor", version="0.1.0", lifespan=lifespan)
    app.state.predictor = predictor_instance
    app.state.predictor_error = None

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = str(uuid4())
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        LOGGER.info(
            "request_complete request_id=%s method=%s path=%s status=%s latency_ms=%s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        model_loaded = app.state.predictor is not None and app.state.predictor_error is None
        return HealthResponse(status="ok" if model_loaded else "degraded", model_loaded=model_loaded)

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    def predict(payload: PredictionRequest) -> PredictionResponse:
        try:
            predictor = app.state.predictor
            if app.state.predictor_error:
                raise RuntimeError(f"Predictor unavailable: {app.state.predictor_error}")
            if predictor is None:
                raise RuntimeError("Predictor is not initialized")
            pred = predictor.predict_customer(payload.customer_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Unhandled prediction failure for customer_id=%s", payload.customer_id)
            raise HTTPException(status_code=500, detail="Prediction failed unexpectedly") from exc

        return PredictionResponse(
            customer_id=payload.customer_id,
            predicted_spend_next_30d=round(pred, 3),
        )

    return app


app = create_app()
