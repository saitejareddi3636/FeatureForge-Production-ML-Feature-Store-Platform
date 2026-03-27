SHELL := /bin/bash

.PHONY: install init test ingest features feast-apply feast-materialize train serve run-local run-all docker-up docker-down clean

install:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

init:
	cp -n .env.example .env || true
	mkdir -p data/raw data/processed logs mlruns artifacts/models feast_repo/data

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

run-local: ingest features feast-apply feast-materialize train serve

run-all: ingest features feast-apply feast-materialize train

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf data/processed/* logs/* mlruns/* artifacts/models/* feast_repo/data/*.db feast_repo/data/*.sqlite
	touch data/processed/.gitkeep logs/.gitkeep mlruns/.gitkeep
