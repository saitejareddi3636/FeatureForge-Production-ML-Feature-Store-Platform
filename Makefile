SHELL := /bin/bash
PYTHON ?= python3
VENV_BIN := .venv/bin
VENV_PYTHON := $(VENV_BIN)/python
VENV_UVICORN := $(VENV_BIN)/uvicorn

.PHONY: install init test ingest features feast-apply feast-materialize train serve run-local run-all docker-up docker-down clean

install:
	$(PYTHON) -m venv .venv
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -r requirements.txt

init:
	cp -n .env.example .env || true
	mkdir -p data/raw data/processed logs mlruns artifacts/models feast_repo/data

test:
	$(VENV_PYTHON) -m pytest -q

ingest:
	$(VENV_PYTHON) -m src.ingestion.run_ingestion

features:
	$(VENV_PYTHON) -m src.features.run_feature_pipeline

feast-apply:
	$(VENV_PYTHON) -m src.features.apply_feast_repo

feast-materialize:
	$(VENV_PYTHON) -m src.features.materialize_online_features

train:
	$(VENV_PYTHON) -m src.training.train_model

serve:
	$(VENV_UVICORN) src.api.main:app --host 0.0.0.0 --port 8000

run-local: ingest features feast-apply feast-materialize train serve

run-all: ingest features feast-apply feast-materialize train

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf data/processed/* logs/* mlruns/* artifacts/models/* feast_repo/data/*.db feast_repo/data/*.sqlite
	touch data/processed/.gitkeep logs/.gitkeep mlruns/.gitkeep
