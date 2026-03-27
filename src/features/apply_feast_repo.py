from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pandas as pd

from src.utils.config import Settings
from src.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "customer_id",
    "event_timestamp",
    "total_spend_90d",
    "order_count_90d",
    "avg_order_value_90d",
    "avg_delivery_delay_days",
    "avg_payment_installments",
    "avg_payment_type_count",
    "recency_days",
}


def _validate_feature_parquet(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing engineered feature parquet at {path}. Run feature pipeline first.")
    frame = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Feature parquet is missing expected columns: {sorted(missing)}")
    if frame["customer_id"].isna().any():
        raise ValueError("Feature parquet contains null customer_id values")
    if frame["event_timestamp"].isna().any():
        raise ValueError("Feature parquet contains null event_timestamp values")


def run() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    feature_path = settings.resolve(settings.processed_data_dir) / "customer_features.parquet"
    repo_path = settings.resolve(settings.feast_repo_path)

    _validate_feature_parquet(feature_path)
    LOGGER.info("Applying Feast repo at %s", repo_path)
    subprocess.run(["feast", "apply"], cwd=repo_path, check=True)
    LOGGER.info("Feast apply complete")


if __name__ == "__main__":
    run()
