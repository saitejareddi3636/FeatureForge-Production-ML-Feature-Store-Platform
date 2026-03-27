# Olist Customer Spend Feature Store Platform

Production-style end-to-end feature platform for customer spend prediction using Olist Brazil e-commerce data.

## Problem statement

Brazil e-commerce transaction data is rich but noisy. The goal is to build a production-oriented ML feature platform that predicts **customer spend in the next 30 days** using historical order behavior, while keeping training and serving feature logic consistent.

## Overview

This repository implements a realistic local ML platform:
- batch ingestion from raw CSV to parquet
- PySpark feature engineering at customer grain
- Feast offline + online feature serving
- MLflow experiment tracking
- sklearn regression training with reusable preprocessing artifacts
- FastAPI online inference service
- Dockerized local runtime

## Architecture

1. Raw Olist CSV files are loaded from `data/raw`.
2. Ingestion writes cleaned parquet tables under `data/processed`.
3. Spark feature pipeline writes:
   - `data/processed/customer_features.parquet`
   - `data/processed/customer_labels.parquet`
4. Feast defines `customer_id` entity + `customer_features` view over parquet.
5. Feast materializes features to local online store.
6. Training fetches historical features from Feast, trains model, logs to MLflow.
7. API loads trained artifacts, fetches online features, returns predictions.

```mermaid
flowchart LR
    A[Raw Olist CSV files] --> B[Ingestion Python]
    B --> C[Processed Parquet tables]
    C --> D[PySpark Feature Engineering]
    D --> E[customer_features.parquet / customer_labels.parquet]
    E --> F[Feast Offline + Online Store]
    F --> G[Training: sklearn + MLflow]
    G --> H[Model Artifacts: preprocessor + regressor]
    F --> I[FastAPI Inference]
    H --> I
    I --> J[Prediction Response]
```

## Stack

- Python 3.11
- PySpark
- Feast
- MLflow
- scikit-learn
- FastAPI
- Docker / docker-compose
- Parquet

## Prerequisites

- macOS or Linux
- Python 3.11+
- Java runtime (required by Spark)
- Docker (optional, for containerized API)

## Data setup

Place these raw files into `data/raw`:
- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`

## Local developer workflow

```bash
make init
make install
```

Run pipeline:

```bash
make ingest
make features
make feast-apply
make feast-materialize
make train
```

Optional one-shot:

```bash
make run-all
```

Run API:

```bash
make serve
```

Health check:

```bash
curl http://localhost:8000/health
```

Prediction request:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"customer_id":"c4ca4238a0b923820dcc509a6f75849b"}'
```

Example success response:

```json
{
  "customer_id": "c4ca4238a0b923820dcc509a6f75849b",
  "predicted_spend_next_30d": 127.384
}
```

## Proof for GitHub

Add these 3 assets in `docs/assets/` after one successful local run:
- `mlflow-run.png` (MLflow experiment run view)
- `api-prediction.png` (terminal/API prediction response)
- `architecture-diagram.png` (simple architecture image)

Current repository paths are pre-created for those assets:
- `docs/assets/mlflow-run.png`
- `docs/assets/api-prediction.png`
- `docs/assets/architecture-diagram.png`

Capture checklist:
1. Run full pipeline with `make run-all`.
2. Start API with `make serve`.
3. Capture prediction response screenshot after curl.
4. Start MLflow UI (`mlflow ui --backend-store-uri ./mlruns`) and capture experiment run screenshot.

## Docker workflow

Start API in Docker:

```bash
make docker-up
```

Stop:

```bash
make docker-down
```

The container includes a healthcheck against `/health`.

## Testing

```bash
make test
```

Coverage focus:
- feature aggregation logic
- preprocessing stability and serialization
- API schema validation

## Sample outputs

Training log excerpt:

```text
{"level":"INFO","msg":"Training complete. Metrics={'mae': 32.1, 'rmse': 54.8, 'r2': 0.71}"}
```

Prediction response:

```json
{
  "customer_id": "c4ca4238a0b923820dcc509a6f75849b",
  "predicted_spend_next_30d": 127.384
}
```

## Common failure modes handled

- Feast key mismatch: strict `customer_id` contract used across Spark, Feast, training, and serving.
- Feast timestamp mismatch: `event_timestamp` enforced in parquet validation before apply.
- Training/serving skew: saved `preprocessor.joblib` and `regressor.joblib` reused in inference.
- Startup surprises: API startup captures predictor init errors and reports degraded health.
- Silent failures: structured logs and explicit runtime exceptions on missing artifacts/features.

## Bugs and fixes (real engineering notes)

- **Bug:** Feast online lookups returned null features.  
  **Fix:** Enforced one entity key (`customer_id`) end-to-end and added explicit materialization script with controlled window.

- **Bug:** Training-serving skew risk from preprocessing mismatch.  
  **Fix:** Persisted and reused dedicated `preprocessor.joblib` + `regressor.joblib`, and validated feature contract via metadata.

- **Bug:** Startup failures were hidden until first request.  
  **Fix:** Predictor initialization now runs at API startup, with degraded health status and explicit error surfaced.

- **Bug:** Path assumptions caused brittle execution from different working directories.  
  **Fix:** Centralized settings-based path resolution and explicit repo-relative config.

## Why this is production-style (not notebook-style)

- Scripted entrypoints for every stage (`ingest`, `features`, `feast apply`, `materialize`, `train`, `serve`)
- Feature store contract shared between training and inference
- Structured logging, explicit validation, and clear failure modes
- Containerized runtime and CI workflow for repeatability
- Small focused modules instead of giant notebook cells

## Useful commands

```bash
make run-all      # ingest + features + feast apply/materialize + train
make run-local    # run-all + serve
make clean        # clean local generated outputs
```

## Repository layout

```text
.
├── artifacts/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── feast_repo/
├── logs/
├── mlruns/
├── src/
│   ├── api/
│   ├── features/
│   ├── inference/
│   ├── ingestion/
│   ├── training/
│   └── utils/
└── tests/
```
