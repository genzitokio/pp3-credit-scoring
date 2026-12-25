"""Automated integration and parity tests for the FastAPI credit scoring MVP."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_scoring.api import app, get_engine
from credit_scoring.data import RAW_FEATURES, prepare_dataset
from credit_scoring.train import RANDOM_STATE, make_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client() -> TestClient:
    get_engine.cache_clear()
    return TestClient(app)


def test_health_and_model_info(client: TestClient):
    r_h = client.get("/health")
    assert r_h.status_code == 200
    body = r_h.json()
    assert body["status"] == "ok"
    assert body["winner_model"] == "blend_lgb_cat"
    assert body["n_features"] == 35

    r_info = client.get("/api/v1/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert len(info["demo_presets"]) == 3
    assert 0.15 <= info["optimal_threshold"] <= 0.35
    assert info["test_summary"]["roc_auc"] > 0.78


def test_presets_decisions_and_shap(client: TestClient):
    info = client.get("/api/v1/model-info").json()
    presets = {p["id"]: p for p in info["demo_presets"]}

    r_low = client.post("/api/v1/score", json=presets["low_risk"]["features"])
    assert r_low.status_code == 200
    d_low = r_low.json()
    assert d_low["decision"] == "APPROVE"
    assert d_low["pd_calibrated"] < 0.15
    assert d_low["expected_profit_if_approved"] > 0
    assert len(d_low["shap_top_factors"]) == 6

    r_mid = client.post("/api/v1/score", json=presets["borderline"]["features"])
    assert r_mid.status_code == 200
    d_mid = r_mid.json()
    assert d_mid["decision"] == "DECLINE"
    assert d_mid["naive_05_decision"] == "APPROVE"
    assert d_mid["policy_differs_from_naive_05"] is True
    assert d_mid["expected_profit_if_approved"] < 0

    r_high = client.post("/api/v1/score", json=presets["high_risk"]["features"])
    assert r_high.status_code == 200
    d_high = r_high.json()
    assert d_high["decision"] == "DECLINE"
    assert d_high["pd_calibrated"] > 0.60
    assert d_high["expected_profit_if_approved"] < 0


def test_training_serving_parity(client: TestClient):
    """Serving predictions must match pipeline reference PDs to < 1e-5 with zero skew."""
    info = client.get("/api/v1/model-info").json()
    for p in info["demo_presets"]:
        resp = client.post("/api/v1/score?include_shap=false", json=p["features"])
        assert resp.status_code == 200
        pd_serving = resp.json()["pd_calibrated"]
        assert abs(pd_serving - p["reference_pd"]) < 1e-5


def test_validation_rejects_bad_inputs(client: TestClient):
    info = client.get("/api/v1/model-info").json()
    bad = dict(info["demo_presets"][0]["features"])
    bad["LIMIT_BAL"] = -50000
    assert client.post("/api/v1/score", json=bad).status_code == 422

    bad_age = dict(info["demo_presets"][0]["features"])
    bad_age["AGE"] = 12
    assert client.post("/api/v1/score", json=bad_age).status_code == 422

    empty_csv = client.post("/api/v1/score/batch", files={"file": ("empty.csv", b"", "text/csv")})
    assert empty_csv.status_code == 400

    nan_raw = client.post(
        "/api/v1/score",
        content=b'{"LIMIT_BAL": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert nan_raw.status_code == 422

    # CSV batch must reject non-finite values and out-of-domain limits/ages
    bad_row = dict(info["demo_presets"][0]["features"])
    bad_row["LIMIT_BAL"] = float("inf")
    import pandas as pd

    inf_csv = pd.DataFrame([bad_row]).to_csv(index=False).encode("utf-8")
    assert client.post("/api/v1/score/batch", files={"file": ("inf.csv", inf_csv, "text/csv")}).status_code == 400

    zero_row = dict(info["demo_presets"][0]["features"])
    zero_row["LIMIT_BAL"] = 0
    zero_csv = pd.DataFrame([zero_row]).to_csv(index=False).encode("utf-8")
    assert client.post("/api/v1/score/batch", files={"file": ("zero.csv", zero_csv, "text/csv")}).status_code == 400


def test_batch_csv_scoring_and_summary(client: TestClient):
    df = prepare_dataset(PROJECT_ROOT / "data" / "default_credit_card.parquet")
    splits = make_splits(df, random_state=RANDOM_STATE)
    sample = df.iloc[splits.idx_test[:50]][RAW_FEATURES]
    csv_bytes = sample.to_csv(index=False).encode("utf-8")

    resp = client.post("/api/v1/score/batch", files={"file": ("sample_50.csv", csv_bytes, "text/csv")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]["n_rows"] == 50
    assert len(data["predictions"]) == 50
    assert 0.0 < data["summary"]["approval_rate"] <= 1.0
    assert data["summary"]["expected_profit_opt"] >= data["summary"]["expected_profit_naive_05"]


def test_html_ui_renders(client: TestClient):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Credit Card Default Scoring MVP" in resp.text
    assert "/api/v1/score" in resp.text
