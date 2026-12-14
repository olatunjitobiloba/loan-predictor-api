import os
import hmac
import hashlib
import json
import pytest

from app import app
from database import Prediction, _pseudonymise_ip

VALID_TEST_ADMIN_KEY = "ci-admin-test-token-secure-32chars"


@pytest.fixture
def auth_client(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", VALID_TEST_ADMIN_KEY)
    monkeypatch.setenv("IP_HASH_KEY", "ci-ip-secret-key-123")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health_without_key(auth_client):
    """Health endpoint must remain public and return 200 without admin credentials."""
    resp = auth_client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("status") == "healthy"


def test_predict_without_key(auth_client):
    """Public prediction endpoint must accept applicant payloads without requiring an admin key."""
    payload = {
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 1000,
        "LoanAmount": 120,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "Property_Area": "Semiurban",
    }
    resp = auth_client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("prediction") in ["Approved", "Rejected"]


def test_admin_routes_require_authentication(auth_client):
    """Protected admin and sensitive endpoints must return 401 when key is missing or invalid."""
    protected_endpoints = [
        ("POST", "/cache/clear"),
        ("GET", "/history"),
        ("GET", "/headers"),
        ("GET", "/request-info"),
        ("GET", "/search"),
    ]

    for method, path in protected_endpoints:
        # Without key -> 401
        res_no_key = auth_client.open(path, method=method)
        assert res_no_key.status_code == 401, f"{path} without key returned {res_no_key.status_code}"

        # With bad key -> 401
        res_bad_key = auth_client.open(path, method=method, headers={"X-Admin-Key": "wrong-secret"})
        assert res_bad_key.status_code == 401, f"{path} with bad key returned {res_bad_key.status_code}"

        # With valid X-Admin-Key -> 200
        res_valid = auth_client.open(path, method=method, headers={"X-Admin-Key": VALID_TEST_ADMIN_KEY})
        assert res_valid.status_code == 200, f"{path} with valid key returned {res_valid.status_code}"

        # With valid Bearer Authorization header -> 200
        res_bearer = auth_client.open(path, method=method, headers={"Authorization": f"Bearer {VALID_TEST_ADMIN_KEY}"})
        assert res_bearer.status_code == 200, f"{path} with valid bearer returned {res_bearer.status_code}"


def test_admin_routes_reject_weak_or_placeholder_keys(monkeypatch):
    """require_admin must refuse any key shorter than 24 characters or starting with 'change-me' with 403."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        # 1. Key shorter than 24 characters
        monkeypatch.setenv("ADMIN_API_KEY", "short-key-123")
        res_short = client.post("/cache/clear", headers={"X-Admin-Key": "short-key-123"})
        assert res_short.status_code == 403
        assert res_short.get_json().get("error") == "Admin access disabled"

        # 2. Key starting with change-me
        monkeypatch.setenv("ADMIN_API_KEY", "change-me-to-a-secure-admin-token")
        res_placeholder = client.post("/cache/clear", headers={"X-Admin-Key": "change-me-to-a-secure-admin-token"})
        assert res_placeholder.status_code == 403
        assert res_placeholder.get_json().get("error") == "Admin access disabled"


def test_cors_preflight_wildcard_no_credentials(auth_client):
    """When CORS is wildcard, OPTIONS preflight must never reflect Access-Control-Allow-Credentials: true."""
    resp = auth_client.open("/predict", method="OPTIONS", headers={"Origin": "https://attacker.com"})
    assert resp.status_code == 200
    assert resp.headers.get("Access-Control-Allow-Origin") == "*"
    assert "Access-Control-Allow-Credentials" not in resp.headers


def test_error_sanitization_on_500(auth_client, monkeypatch):
    """Uncaught internal exceptions must return generic 'Internal server error' and never leak stack/exception text."""
    def blow_up(*args, **kwargs):
        raise RuntimeError("CRITICAL_DB_SECRET_PASSWORD_EXPOSURE")

    monkeypatch.setattr("app.preprocess_input", blow_up)

    payload = {"ApplicantIncome": 5000, "Credit_History": 1}
    resp = auth_client.post("/predict", json=payload)
    assert resp.status_code == 500
    data = resp.get_json()
    assert data == {"error": "Internal server error"}
    assert "CRITICAL_DB_SECRET_PASSWORD_EXPOSURE" not in resp.get_data(as_text=True)


def test_broken_json_handling_does_not_leak_details(auth_client):
    """Endpoints receiving broken JSON must return 400 and never leak parser internals in a 'details' field."""
    broken_payload = '{"ApplicantIncome": 5000, "LoanAmount": '  # truncated malformed JSON

    # 1. Test /models/benchmark
    resp_bmk = auth_client.post(
        "/models/benchmark",
        data=broken_payload,
        content_type="application/json"
    )
    assert resp_bmk.status_code == 400
    bmk_data = resp_bmk.get_json()
    assert bmk_data is not None
    assert "details" not in bmk_data
    assert bmk_data.get("error") in ["Invalid JSON in request body", "Bad request"]

    # 2. Test /validate-loan
    resp_val = auth_client.post(
        "/validate-loan",
        data=broken_payload,
        content_type="application/json"
    )
    assert resp_val.status_code == 400
    val_data = resp_val.get_json()
    assert val_data is not None
    assert "details" not in val_data
    assert val_data.get("error") in ["Invalid JSON in request body", "Bad request"]


def test_ip_pseudonymisation(monkeypatch):
    """IP addresses must be keyed HMAC-SHA256 pseudonymised under NDPA and zeroed if key is missing."""
    # 1. With secret key
    monkeypatch.setenv("IP_HASH_KEY", "top-secret-salt")
    hashed = _pseudonymise_ip("192.168.1.100")
    expected = hmac.new("top-secret-salt".encode(), "192.168.1.100".encode(), hashlib.sha256).hexdigest()[:16]
    assert hashed == expected
    assert "192.168.1.100" not in hashed

    # 2. Plain SHA-256 without key must NOT match (proves keyed HMAC is enforced)
    plain_sha256 = hashlib.sha256("192.168.1.100".encode()).hexdigest()[:16]
    assert hashed != plain_sha256

    # 3. Without secret key -> None (zero IP retention)
    monkeypatch.delenv("IP_HASH_KEY", raising=False)
    assert _pseudonymise_ip("192.168.1.100") is None
