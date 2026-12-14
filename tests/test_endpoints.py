import pytest

from app import app


@pytest.fixture
def client():
    app.testing = True
    with app.test_client() as client:
        yield client


def test_predict_endpoint_returns_expected_structure(client):
    payload = {
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 0,
        "LoanAmount": 100,
        "Credit_History": 1,
        "Education": "Graduate",
    }

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)
    # basic fields
    assert "prediction" in data
    assert "probability" in data or "probabilities" in data
    # Ensure the response contains input_data or model_info or ensemble summary
    assert any(k in data for k in ("input_data", "model_info", "ensemble", "results"))


def test_benchmark_endpoint_runs(client):
    resp = client.post("/models/benchmark", json={})
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)
    # should include results or consensus
    assert "results" in data or "consensus" in data


def test_health_endpoint_is_exempt_from_default_rate_limits(client):
    """Render's recurring health probes must never receive a 429 response."""

    # The application-wide hourly limit is 200 requests. Without the exemption,
    # the final request is rejected with HTTP 429.
    for _ in range(201):
        response = client.get("/health", environ_base={"REMOTE_ADDR": "203.0.113.10"})
        assert response.status_code == 200


def test_predict_matches_saved_pipeline_on_complete_payload(client):
    """/predict probabilities must match models/pipeline.pkl directly on a complete 11-field payload."""
    import joblib
    import pandas as pd

    payload = {
        "ApplicantIncome": 5849,
        "CoapplicantIncome": 0,
        "LoanAmount": 128,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Gender": "Male",
        "Married": "No",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "Property_Area": "Urban",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()

    pipeline = joblib.load("models/pipeline.pkl")
    raw_fields = [
        "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
        "Loan_Amount_Term", "Credit_History", "Gender", "Married",
        "Dependents", "Education", "Self_Employed", "Property_Area",
    ]
    expected_proba = pipeline.predict_proba(pd.DataFrame([payload])[raw_fields])[0]

    assert data["probability"]["rejected"] == pytest.approx(float(expected_proba[0]), abs=1e-6)
    assert data["probability"]["approved"] == pytest.approx(float(expected_proba[1]), abs=1e-6)


def test_predict_returns_400_when_credit_history_missing(client):
    """/predict must reject requests missing Credit_History with 400 instead of defaulting to 1.0."""
    payload = {
        "ApplicantIncome": 5000,
        "LoanAmount": 150,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
