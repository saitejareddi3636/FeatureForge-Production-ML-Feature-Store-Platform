from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: str = Field(default="dev", alias="ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    project_root: Path = Field(default=Path("."), alias="PROJECT_ROOT")
    raw_data_dir: Path = Field(default=Path("data/raw"), alias="RAW_DATA_DIR")
    processed_data_dir: Path = Field(default=Path("data/processed"), alias="PROCESSED_DATA_DIR")
    model_dir: Path = Field(default=Path("artifacts/models"), alias="MODEL_DIR")
    spark_app_name: str = Field(default="feature-store-platform", alias="SPARK_APP_NAME")
    spark_master: str = Field(default="local[*]", alias="SPARK_MASTER")
    mlflow_tracking_uri: str = Field(default="file:./mlruns", alias="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(
        default="customer_spend_prediction",
        alias="MLFLOW_EXPERIMENT_NAME",
    )
    feast_repo_path: Path = Field(default=Path("feast_repo"), alias="FEAST_REPO_PATH")
    feast_entity_key: str = Field(default="customer_id", alias="FEAST_ENTITY_KEY")
    feast_online_store_path: Path = Field(
        default=Path("feast_repo/data/online_store.db"),
        alias="FEAST_ONLINE_STORE_PATH",
    )
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    def resolve(self, value: Path) -> Path:
        return (self.project_root / value).resolve()


def load_project_config(path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)
