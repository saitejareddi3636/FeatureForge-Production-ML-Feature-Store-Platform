from __future__ import annotations

import logging
from datetime import datetime

from src.features.customer_features import build_customer_feature_frame, default_point_in_time
from src.features.spark_session import create_spark_session
from src.utils.config import Settings, load_project_config
from src.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def run() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    project_config = load_project_config()

    processed_dir = settings.resolve(settings.processed_data_dir)
    reference_raw = project_config["feature_pipeline"].get("point_in_time_reference")
    reference_time = datetime.fromisoformat(reference_raw) if reference_raw else default_point_in_time()

    spark = create_spark_session(settings)
    try:
        customers = spark.read.parquet(str(processed_dir / "customers.parquet"))
        orders = spark.read.parquet(str(processed_dir / "orders.parquet"))
        order_items = spark.read.parquet(str(processed_dir / "order_items.parquet"))
        order_payments = spark.read.parquet(str(processed_dir / "order_payments.parquet"))

        features_df, labels_df = build_customer_feature_frame(
            customers=customers,
            orders=orders,
            order_items=order_items,
            order_payments=order_payments,
            point_in_time_reference=reference_time,
            target_horizon_days=int(project_config["feature_pipeline"].get("target_horizon_days", 30)),
        )
        features_path = processed_dir / "customer_features.parquet"
        labels_path = processed_dir / "customer_labels.parquet"
        features_df.write.mode("overwrite").parquet(str(features_path))
        labels_df.write.mode("overwrite").parquet(str(labels_path))
        LOGGER.info("Wrote feature frame to %s and labels to %s", features_path, labels_path)
    finally:
        spark.stop()


if __name__ == "__main__":
    run()
