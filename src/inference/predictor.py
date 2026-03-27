from __future__ import annotations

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
        self._model = self._load_model(settings.resolve(settings.model_dir) / "spend_model.joblib")

    @staticmethod
    def _load_model(path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found at {path}. Run training first.")
        return joblib.load(path)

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
        pred = float(self._model.predict(frame)[0])
        return pred
