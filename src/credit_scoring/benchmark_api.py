"""Measure real MVP API latency, batch throughput, memory footprint, and training-serving parity."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from credit_scoring.api import app, get_engine
from credit_scoring.data import RAW_FEATURES, prepare_dataset
from credit_scoring.inference import DEFAULT_BUNDLE_PATH
from credit_scoring.train import RANDOM_STATE, make_splits


def run_benchmark(project_root: Path | str = ".") -> dict[str, Any]:
    root = Path(project_root)
    artifacts_dir = root / "artifacts"
    bundle_path = artifacts_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing {bundle_path}; run pipeline first")

    get_engine.cache_clear()
    engine = get_engine()
    client = TestClient(app)

    # Warmup
    preset = engine.presets[0]["features"]
    for _ in range(5):
        r = client.post("/api/v1/score?include_shap=true", json=preset)
        assert r.status_code == 200

    # 1. Single-request latency WITHOUT SHAP (100 sequential calls)
    n_single = 100
    lat_no_shap: list[float] = []
    for _ in range(n_single):
        t0 = time.perf_counter()
        r = client.post("/api/v1/score?include_shap=false", json=preset)
        assert r.status_code == 200
        lat_no_shap.append((time.perf_counter() - t0) * 1000.0)

    # 2. Single-request latency WITH SHAP (100 sequential calls)
    lat_with_shap: list[float] = []
    for _ in range(n_single):
        t0 = time.perf_counter()
        r = client.post("/api/v1/score?include_shap=true", json=preset)
        assert r.status_code == 200
        lat_with_shap.append((time.perf_counter() - t0) * 1000.0)

    # 3. Batch CSV throughput on 1 000 real test rows
    df_all = prepare_dataset(root / "data" / "default_credit_card.parquet")
    splits = make_splits(df_all, random_state=RANDOM_STATE)
    df_test_raw = df_all.iloc[splits.idx_test][RAW_FEATURES].reset_index(drop=True)
    batch_df = df_test_raw.iloc[:1000]
    csv_bytes = batch_df.to_csv(index=False).encode("utf-8")

    t0 = time.perf_counter()
    rb = client.post(
        "/api/v1/score/batch",
        files={"file": ("test_1000.csv", csv_bytes, "text/csv")},
    )
    batch_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert rb.status_code == 200
    batch_json = rb.json()

    # 4. Training-serving parity on 3 reference presets + 500 test rows
    preset_diffs = []
    preset_decisions = []
    for p in engine.presets:
        res = engine.score_single(p["features"], include_shap=True)
        diff = abs(res["pd_calibrated"] - float(p["reference_pd"]))
        preset_diffs.append(diff)
        preset_decisions.append(
            {
                "id": p["id"],
                "title": p["title"],
                "pd_calibrated": res["pd_calibrated"],
                "decision": res["decision"],
                "naive_05_decision": res["naive_05_decision"],
                "expected_profit_if_approved": res["expected_profit_if_approved"],
                "top_factor": res["shap_top_factors"][0]["label_ru"],
            }
        )

    # Check batch vs single parity on all 200 rows
    sub_df = df_test_raw.iloc[:200]
    batch_200 = engine.score_batch(sub_df)
    max_single_batch_diff = 0.0
    for i in range(len(sub_df)):
        s_res = engine.score_single(sub_df.iloc[i].to_dict(), include_shap=False)
        b_pd = batch_200["predictions"][i]["pd_calibrated"]
        max_single_batch_diff = max(max_single_batch_diff, abs(s_res["pd_calibrated"] - b_pd))

    # Peak RSS on Linux is in KiB
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    bundle_size_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        mean_ms = float(np.mean(arr))
        return {
            "n_requests": int(len(arr)),
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "throughput_rps": round(1000.0 / max(mean_ms, 1e-6), 1),
        }

    payload = {
        "single_no_shap": _stats(lat_no_shap),
        "single_with_shap": _stats(lat_with_shap),
        "batch_1000_csv": {
            "n_rows": 1000,
            "elapsed_ms": round(batch_elapsed_ms, 2),
            "rows_per_sec": round(1000.0 / (batch_elapsed_ms / 1000.0), 1),
            "approval_rate": batch_json["summary"]["approval_rate"],
            "expected_profit_opt": batch_json["summary"]["expected_profit_opt"],
            "expected_gain_vs_naive_05": batch_json["summary"]["expected_gain_vs_naive_05"],
        },
        "footprint": {
            "bundle_size_mb": round(bundle_size_mb, 3),
            "peak_rss_mb": round(rss_mb, 1),
        },
        "parity": {
            "max_preset_vs_pipeline_diff": float(max(preset_diffs)) if preset_diffs else 0.0,
            "max_single_vs_batch_diff": float(max_single_batch_diff),
        },
        "preset_checks": preset_decisions,
    }
    out_path = artifacts_dir / "api_benchmark.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark(Path(__file__).resolve().parents[2])
    print(json.dumps(res, ensure_ascii=False, indent=2))
