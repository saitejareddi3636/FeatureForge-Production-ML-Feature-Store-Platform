from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.utils.config import Settings, load_project_config
from src.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def _must_exist(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input file: {path}")


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed reading CSV {path}: {exc}") from exc


def _normalize_orders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df


def run() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    config = load_project_config()

    raw_dir = settings.resolve(settings.raw_data_dir)
    processed_dir = settings.resolve(settings.processed_data_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    files = config["data"]
    input_paths = {name: raw_dir / filename for name, filename in files.items()}
    for path in input_paths.values():
        _must_exist(path)

    LOGGER.info("Starting ingestion from %s", raw_dir)
    customers = _read_csv(input_paths["customers_csv"])
    orders = _normalize_orders(_read_csv(input_paths["orders_csv"]))
    order_items = _read_csv(input_paths["order_items_csv"])
    order_payments = _read_csv(input_paths["order_payments_csv"])

    customers.to_parquet(processed_dir / "customers.parquet", index=False)
    orders.to_parquet(processed_dir / "orders.parquet", index=False)
    order_items.to_parquet(processed_dir / "order_items.parquet", index=False)
    order_payments.to_parquet(processed_dir / "order_payments.parquet", index=False)
    LOGGER.info("Ingestion complete. Wrote parquet tables to %s", processed_dir)


if __name__ == "__main__":
    run()
