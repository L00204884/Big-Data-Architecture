"""Tests for the Flask API endpoints."""
from preprocess import FEATURES

SAMPLE = {name: 0.5 for name in FEATURES}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_predict_returns_a_prediction(client):
    body = client.post("/predict", json=SAMPLE).get_json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["probability_good"] <= 1


def test_predict_rejects_missing_features(client):
    response = client.post("/predict", json={"alcohol": 10})
    assert response.status_code == 400


def test_home_page_loads(client):
    assert client.get("/").status_code == 200


def test_form_with_missing_values_shows_error(client):
    response = client.post("/", data={"alcohol": "10"})
    assert response.status_code == 200
    assert b"Missing features" in response.data


def test_prediction_is_logged_for_monitoring(client, capsys):
    client.post("/predict", json=SAMPLE)
    assert '"output"' in capsys.readouterr().out
