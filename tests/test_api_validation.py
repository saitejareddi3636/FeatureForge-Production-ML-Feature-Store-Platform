from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import create_app


class StubPredictor:
    def predict_customer(self, customer_id: str) -> float:
        return 123.456


def test_predict_rejects_invalid_payload() -> None:
    app = create_app(boot_predictor=False, predictor_instance=StubPredictor())
    client = TestClient(app)
    response = client.post("/predict", json={"customer_id": "x"})
    assert response.status_code == 422


def test_predict_accepts_valid_payload() -> None:
    app = create_app(boot_predictor=False, predictor_instance=StubPredictor())
    client = TestClient(app)
    response = client.post("/predict", json={"customer_id": "c4ca4238a0b923820dcc509a6f75849b"})
    body = response.json()
    assert response.status_code == 200
    assert body["predicted_spend_next_30d"] == 123.456
