# ML Feature Store Platform (Olist Customer Spend Prediction)

Production-minded end-to-end ML feature platform using Olist Brazil e-commerce transactions to predict customer spend in the next 30 days.

## Why this project

This repo is designed as a portfolio-grade implementation, not a notebook demo:
- explicit pipeline entrypoints for ingestion, feature generation, materialization, training, and serving
- shared feature contracts between training and inference to prevent skew
- local Feast offline/online store with parquet-backed feature source
- MLflow experiment tracking and durable model artifact export
- API-first serving with FastAPI and Pydantic schemas

## Architecture

1. Raw CSV files are loaded from `data/raw`.
2. `src/ingestion/run_ingestion.py` validates and converts source files to parquet.
3. `src/features/run_feature_pipeline.py` runs PySpark transformations and writes:
   - `data/processed/customer_features.parquet`
   - `data/processed/customer_labels.parquet`
4. Feast (`feast_repo/feature_repo.py`) defines entity + feature view over parquet feature data.
5. `src/features/materialize_online_features.py` materializes features into Feast online store.
6. `src/training/train_model.py` retrieves historical features from Feast, trains sklearn pipeline, logs to MLflow.
7. `src/api/main.py` serves online predictions by fetching online features from Feast and applying the same trained pipeline.

## Stack

- Python 3.11
- PySpark
- Feast
- MLflow
- scikit-learn
- FastAPI
- Docker / docker-compose
- Parquet

## Local setup

1. Copy env vars:
   ```bash
   cp .env.example .env
   ```
2. Create environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Download Olist dataset CSVs and place these files into `data/raw`:
   - `olist_customers_dataset.csv`
   - `olist_orders_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_order_payments_dataset.csv`

## Pipeline flow and commands

### 1) Ingestion
```bash
make ingest
```
Reads raw CSV tables and writes normalized parquet tables under `data/processed`.

### 2) Feature generation (PySpark)
```bash
make features
```
Builds customer-level aggregates:
- total spend
- order frequency
- average order value
- recency
- delivery delay behavior
- payment behavior

### 3) Feast registry apply
```bash
make feast-apply
```
Applies entities and feature views in `feast_repo`.

### 4) Materialize to online store
```bash
make feast-materialize
```
Loads latest offline features into Feast online store for low-latency serving.

### 5) Train model + MLflow tracking
```bash
make train
```
Training:
- pulls historical features from Feast
- trains sklearn pipeline with preprocessing + regressor
- logs params/metrics/model to MLflow
- saves local artifact to `artifacts/models/spend_model.joblib`

### 6) Start API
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

## Docker usage

```bash
docker compose up --build
```

API is exposed at `http://localhost:8000`.

## Testing

```bash
make test
```

Current tests cover:
- customer feature generation behavior
- preprocessing consistency guardrails
- API request schema validation

## Engineering pitfalls handled

- **Feast `None` feature values**
  - strict `customer_id` entity naming in feature repo, training, and serving contracts
  - explicit online materialization entrypoint
- **Training-serving skew**
  - one sklearn `Pipeline` containing preprocessing + regressor persisted as a single artifact
  - shared `FEATURE_COLUMNS` contract in `src/inference/contracts.py`
- **Path and cwd drift**
  - settings-based path resolution from project root
  - explicit Feast repo path in all Feast operations
- **Silent failures**
  - structured JSON logging
  - clear exceptions on missing files, empty training frames, and missing online features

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
