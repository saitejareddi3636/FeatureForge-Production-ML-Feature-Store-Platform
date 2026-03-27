from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from feast import FeatureStore
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from src.inference.contracts import FEATURE_COLUMNS, TARGET_COLUMN, feast_feature_refs
from src.training.preprocessing import build_preprocessor
from src.utils.config import Settings, load_project_config
from src.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def _load_training_frame(settings: Settings) -> pd.DataFrame:
    labels_path = settings.resolve(settings.processed_data_dir) / "customer_labels.parquet"
    labels = pd.read_parquet(labels_path)
    if labels.empty:
        raise ValueError("No labels found in customer_labels.parquet")

    store = FeatureStore(repo_path=str(settings.resolve(settings.feast_repo_path)))
    entity_df = labels[["customer_id", "event_timestamp"]].copy()
    offline = store.get_historical_features(entity_df=entity_df, features=feast_feature_refs()).to_df()

    frame = labels.merge(offline, on=["customer_id", "event_timestamp"], how="inner")
    if frame.empty:
        raise ValueError("Historical feature retrieval produced empty training set")
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing expected features from Feast: {missing}")
    return frame


def _persist_artifacts(
    model_dir: Path,
    preprocessor: ColumnTransformer,
    regressor: RandomForestRegressor,
    run_id: str,
    tracking_uri: str,
    metrics: dict[str, float],
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_path = model_dir / "preprocessor.joblib"
    regressor_path = model_dir / "regressor.joblib"
    pipeline_path = model_dir / "spend_model.joblib"
    meta_path = model_dir / "model_meta.json"

    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(regressor, regressor_path)
    joblib.dump(Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)]), pipeline_path)
    meta_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "mlflow_uri": tracking_uri,
                "features": FEATURE_COLUMNS,
                "artifacts": {
                    "preprocessor": str(preprocessor_path),
                    "regressor": str(regressor_path),
                    "pipeline": str(pipeline_path),
                },
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def run() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    cfg = load_project_config()
    training_cfg = cfg["training"]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    frame = _load_training_frame(settings)
    x = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=training_cfg.get("test_size", 0.2),
        random_state=training_cfg.get("random_state", 42),
    )

    preprocessor = build_preprocessor()
    regressor = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])

    with mlflow.start_run() as run_ctx:
        train_x = preprocessor.fit_transform(x_train)
        test_x = preprocessor.transform(x_test)
        regressor.fit(train_x, y_train)
        preds = regressor.predict(test_x)
        metrics = {
            "mae": mean_absolute_error(y_test, preds),
            "rmse": mean_squared_error(y_test, preds, squared=False),
            "r2": r2_score(y_test, preds),
        }
        mlflow.log_params(
            {
                "model": "RandomForestRegressor",
                "n_estimators": 300,
                "test_size": training_cfg.get("test_size", 0.2),
                "random_state": training_cfg.get("random_state", 42),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        model_dir = settings.resolve(settings.model_dir)
        _persist_artifacts(
            model_dir=model_dir,
            preprocessor=preprocessor,
            regressor=regressor,
            run_id=run_ctx.info.run_id,
            tracking_uri=settings.mlflow_tracking_uri,
            metrics=metrics,
        )
        LOGGER.info("Training complete. Metrics=%s artifact_dir=%s", metrics, model_dir)


if __name__ == "__main__":
    run()
