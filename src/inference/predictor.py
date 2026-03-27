from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from feast import FeatureStore

from src.inference.contracts import FEATURE_COLUMNS, feast_feature_refs
from src.utils.config import Settings

LOGGER = logging.getLogger(__name__)


class SpendPredictor:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store = FeatureStore(repo_path=str(settings.resolve(settings.feast_repo_path)))
        model_dir = settings.resolve(settings.model_dir)
        self._meta = self._load_meta(model_dir / "model_meta.json")
        self._preprocessor = self._load_artifact(model_dir / "preprocessor.joblib")
        self._regressor = self._load_artifact(model_dir / "regressor.joblib")

        features = self._meta.get("features", [])
        if features != FEATURE_COLUMNS:
            raise ValueError(
                "Model metadata feature contract does not match inference feature contract. Retrain or update contracts."
            )

    @staticmethod
    def _load_artifact(path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Required inference artifact not found at {path}. Run training first.")
        return joblib.load(path)

    @staticmethod
    def _load_meta(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Model metadata not found at {path}. Run training first.")
        return json.loads(path.read_text(encoding="utf-8"))

    def predict_customer(self, customer_id: str) -> float:
        rows = [{"customer_id": customer_id}]
        online = self._store.get_online_features(features=feast_feature_refs(), entity_rows=rows).to_dict()
        values: dict[str, Any] = {}
        for col in FEATURE_COLUMNS:
            pulled = online.get(col)
            values[col] = pulled[0] if pulled else None
        if any(v is None for v in values.values()):
            raise ValueError(
                "Online features are missing for customer_id. Ensure feature keys/timestamps are valid and run materialization."
            )
        frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        transformed = self._preprocessor.transform(frame)
        pred = float(self._regressor.predict(transformed)[0])
        return pred
