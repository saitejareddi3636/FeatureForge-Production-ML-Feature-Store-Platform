from __future__ import annotations

import logging
from datetime import datetime, timezone

from feast import FeatureStore

from src.utils.config import Settings, load_project_config
from src.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def run() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    config = load_project_config()
    store = FeatureStore(repo_path=str(settings.resolve(settings.feast_repo_path)))
    reference_raw = config["feature_pipeline"]["point_in_time_reference"]
    start_date = datetime.fromisoformat(reference_raw)
    if start_date.tzinfo is None:
        start_date = start_date.replace(tzinfo=timezone.utc)
    end_date = datetime.now(tz=timezone.utc)
    if start_date >= end_date:
        raise ValueError("Invalid materialization window: start_date must be before current time")
    LOGGER.info("Materializing Feast features from %s to %s", start_date.isoformat(), end_date.isoformat())
    store.materialize(start_date=start_date, end_date=end_date)
    LOGGER.info("Materialization complete")


if __name__ == "__main__":
    run()
