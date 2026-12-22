"""Focused verification tests for data, splits, economics, and saved metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from credit_scoring.business import EconomicsConfig, compute_ead, evaluate_threshold, optimize_threshold
from credit_scoring.data import ALL_FEATURES, CAT_FEATURES, TARGET_COL, prepare_dataset
from credit_scoring.train import compute_ece, make_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset():
    return prepare_dataset(PROJECT_ROOT / "data" / "default_credit_card.parquet")


def test_dataset_schema_and_cleaning(dataset):
    """Dataset has 30 000 rows, expected features, binary target, cleaned categories."""
    assert len(dataset) == 30000
    assert set(ALL_FEATURES + [TARGET_COL]).issubset(dataset.columns)
    assert set(dataset[TARGET_COL].unique()) == {0, 1}
    assert set(dataset["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert set(dataset["MARRIAGE"].unique()).issubset({1, 2, 3})
    assert set(dataset["SEX"].unique()) == {1, 2}
    # Base default rate ~22.12%
    assert 0.215 <= float(dataset[TARGET_COL].mean()) <= 0.228


def test_features_finite_and_no_target_column(dataset):
    """All model features are finite, non-null, and exclude the target."""
    assert TARGET_COL not in ALL_FEATURES
    X = dataset[ALL_FEATURES]
    assert int(X.isna().sum().sum()) == 0
    arr = X.to_numpy(dtype=float)
    assert np.all(np.isfinite(arr))
    for col in CAT_FEATURES:
        assert dataset[col].dtype.kind in {"i", "u"}


def test_stratified_splits_reproducible_and_disjoint(dataset):
    """60/20/20 split is deterministic, disjoint, covers all rows, preserves class rate."""
    s1 = make_splits(dataset, random_state=42)
    s2 = make_splits(dataset, random_state=42)

    assert np.array_equal(s1.idx_train, s2.idx_train)
    assert np.array_equal(s1.idx_val, s2.idx_val)
    assert np.array_equal(s1.idx_test, s2.idx_test)

    assert len(s1.idx_train) == 18000
    assert len(s1.idx_val) == 6000
    assert len(s1.idx_test) == 6000

    all_idx = np.concatenate([s1.idx_train, s1.idx_val, s1.idx_test])
    assert len(np.unique(all_idx)) == 30000

    base_rate = float(dataset[TARGET_COL].mean())
    for y_part in (s1.y_train, s1.y_val, s1.y_test):
        assert abs(float(np.mean(y_part)) - base_rate) < 0.002


def test_economics_profit_formula_and_breakeven():
    """Verify exact profit math, EAD positivity, and theoretical break-even threshold."""
    econ = EconomicsConfig(margin_rate=0.20, lgd=0.60, ccf=0.50)
    assert pytest.approx(econ.theoretical_threshold, abs=1e-9) == 0.25

    limits = np.array([100_000.0, 200_000.0, 50_000.0])
    ead = compute_ead(limits, ccf=econ.ccf)
    assert np.allclose(ead, np.array([50_000.0, 100_000.0, 25_000.0]))

    y = np.array([0, 1, 0])
    p = np.array([0.10, 0.40, 0.20])
    # Approve indices 0 and 2 (both good): profit = 0.20 * (50k + 25k) = 15 000
    res = evaluate_threshold(y, p, ead, threshold=0.25, margin_rate=0.20, lgd=0.60)
    assert res["n_approved"] == 2.0
    assert pytest.approx(res["total_profit"], abs=1e-6) == 15_000.0
    assert pytest.approx(res["bad_rate_approved"], abs=1e-9) == 0.0

    # Approve all: 0.20 * 50k - 0.60 * 100k + 0.20 * 25k = 10k - 60k + 5k = -45 000
    res_all = evaluate_threshold(y, p, ead, threshold=1.0, margin_rate=0.20, lgd=0.60)
    assert pytest.approx(res_all["total_profit"], abs=1e-6) == -45_000.0

    best_thr, _ = optimize_threshold(y, p, ead, margin_rate=0.20, lgd=0.60)
    assert 0.20 <= best_thr < 0.40


def test_ece_perfect_and_bounded():
    """ECE is bounded in [0, 1] and equals 0 for perfectly calibrated binary groups."""
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert pytest.approx(compute_ece(y, p, n_bins=10), abs=1e-9) == 0.0

    p_bad = np.array([1.0, 1.0, 0.0, 0.0])
    assert pytest.approx(compute_ece(y, p_bad, n_bins=10), abs=1e-9) == 1.0


def test_metrics_artifact_invariants():
    """Saved metrics.json matches expected bounds, counts, and profit identities."""
    metrics_path = PROJECT_ROOT / "artifacts" / "metrics.json"
    assert metrics_path.exists()
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert m["dataset"]["n_rows"] == 30000
    assert m["split"]["n_train"] + m["split"]["n_val"] + m["split"]["n_test"] == 30000

    winner = m["selection"]["winner_model"]
    wm = m["models"][winner]["test_best_cal"]
    assert 0.5 < wm["roc_auc"] <= 1.0
    assert 0.0 < wm["pr_auc"] <= 1.0
    assert pytest.approx(wm["gini"], abs=1e-6) == 2.0 * wm["roc_auc"] - 1.0
    assert 0.0 <= wm["ks"] <= 1.0
    assert 0.0 <= wm["ece"] <= 1.0
    assert 0.0 < wm["mean_pd"] < 1.0

    b = m["business"]
    assert 0.05 <= b["optimal_threshold_val"] <= 0.95
    assert pytest.approx(
        b["gain_vs_05_test"], abs=1e-2
    ) == b["test_opt"]["total_profit"] - b["test_thr_05"]["total_profit"]
    assert pytest.approx(
        b["gain_vs_all_test"], abs=1e-2
    ) == b["test_opt"]["total_profit"] - b["test_approve_all"]["total_profit"]
    # Threshold tuned on val should outperform naive 0.50 and approve-all on test
    assert b["test_opt"]["total_profit"] > b["test_thr_05"]["total_profit"]
    assert b["test_opt"]["total_profit"] > b["test_approve_all"]["total_profit"]
    assert len(m["shap"]["top_features"]) >= 12
