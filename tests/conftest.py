from __future__ import annotations

import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    try:
        session = (
            SparkSession.builder.master("local[1]")
            .appName("tests")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"Skipping Spark tests: {exc}")
    else:
        yield session
        session.stop()
