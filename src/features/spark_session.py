from __future__ import annotations

from pyspark.sql import SparkSession

from src.utils.config import Settings


def create_spark_session(settings: Settings) -> SparkSession:
    return (
        SparkSession.builder.appName(settings.spark_app_name)
        .master(settings.spark_master)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
