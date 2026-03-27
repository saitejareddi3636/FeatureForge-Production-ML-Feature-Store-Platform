SHELL := /bin/bash

.PHONY: install format test ingest features feast-apply feast-materialize train serve

install:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

test:
	pytest -q

ingest:
	python -m src.ingestion.run_ingestion

features:
	python -m src.features.run_feature_pipeline

feast-apply:
	python -m src.features.apply_feast_repo

feast-materialize:
	python -m src.features.materialize_online_features

train:
	python -m src.training.train_model

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000
