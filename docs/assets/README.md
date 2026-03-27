# Proof Assets

Add these screenshots/images after running the project locally:

- `mlflow-run.png` - MLflow experiment run table with metrics and params.
- `api-prediction.png` - terminal/API response screenshot for `/predict`.
- `architecture-diagram.png` - simple architecture diagram image.

Recommended capture flow:

1. Run pipeline:
   - `make run-all`
2. Start API:
   - `make serve`
3. Capture API screenshot:
   - `curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"customer_id":"c4ca4238a0b923820dcc509a6f75849b"}'`
4. Start MLflow UI and capture run:
   - `mlflow ui --backend-store-uri ./mlruns`
