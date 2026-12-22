"""End-to-end reproducible training, evaluation, business analysis, and artifact saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_scoring.business import (
    EconomicsConfig,
    compute_ead,
    evaluate_policy_curve,
    evaluate_threshold,
    lgd_sensitivity,
    optimize_threshold,
)
from credit_scoring.data import (
    ALL_FEATURES,
    DATASET_OPENML_ID,
    ENGINEERED_FEATURES,
    RAW_FEATURES,
    TARGET_COL,
    prepare_dataset,
)
from credit_scoring.train import (
    RANDOM_STATE,
    calibrate_all_models,
    compute_shap_values,
    make_splits,
    reliability_bins,
    train_models,
)

def _compute_segment_analysis(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    pd_test: np.ndarray,
    ead_test: np.ndarray,
    opt_thr: float,
    econ: EconomicsConfig,
) -> dict[str, list[dict[str, float | int | str]]]:
    """Slice test performance by recent delay bucket and credit limit quartile."""
    def _summarize_group(mask: np.ndarray, label: str) -> dict[str, float | int | str]:
        res_opt = evaluate_threshold(
            y_test[mask], pd_test[mask], ead_test[mask], opt_thr, econ.margin_rate, econ.lgd
        )
        res_05 = evaluate_threshold(
            y_test[mask], pd_test[mask], ead_test[mask], 0.50, econ.margin_rate, econ.lgd
        )
        return {
            "group": label,
            "count": int(np.sum(mask)),
            "default_rate": float(np.mean(y_test[mask])),
            "mean_pd": float(np.mean(pd_test[mask])),
            "approval_rate_opt": float(res_opt["approval_rate"]),
            "profit_opt": float(res_opt["total_profit"]),
            "profit_05": float(res_05["total_profit"]),
            "gain_vs_05": float(res_opt["total_profit"] - res_05["total_profit"]),
        }

    pay0 = df_test["PAY_0"].to_numpy(dtype=int)
    delay_slices = [
        _summarize_group(pay0 <= 0, "Без просрочки (<=0)"),
        _summarize_group(pay0 == 1, "Просрочка 1 мес."),
        _summarize_group(pay0 >= 2, "Просрочка >=2 мес."),
    ]

    limit = df_test["LIMIT_BAL"].to_numpy(dtype=float)
    q1, q2, q3 = np.quantile(limit, [0.25, 0.50, 0.75])
    limit_slices = [
        _summarize_group(limit <= q1, f"Q1 (до {int(q1/1000)}k)"),
        _summarize_group((limit > q1) & (limit <= q2), f"Q2 ({int(q1/1000)}k-{int(q2/1000)}k)"),
        _summarize_group((limit > q2) & (limit <= q3), f"Q3 ({int(q2/1000)}k-{int(q3/1000)}k)"),
        _summarize_group(limit > q3, f"Q4 (свыше {int(q3/1000)}k)"),
    ]
    return {"by_delay": delay_slices, "by_limit_quartile": limit_slices}


def run_pipeline(
    project_root: Path | str = ".",
    econ: EconomicsConfig | None = None,
) -> dict[str, Any]:
    """Run full ML pipeline and persist compact metrics & plot cache in artifacts/."""
    root = Path(project_root)
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if econ is None:
        econ = EconomicsConfig()

    df = prepare_dataset(root / "data" / "default_credit_card.parquet")
    splits = make_splits(df, random_state=RANDOM_STATE)

    df_val = df.iloc[splits.idx_val].reset_index(drop=True)
    df_test = df.iloc[splits.idx_test].reset_index(drop=True)
    ead_val = compute_ead(df_val["LIMIT_BAL"].to_numpy(dtype=float), ccf=econ.ccf)
    ead_test = compute_ead(df_test["LIMIT_BAL"].to_numpy(dtype=float), ccf=econ.ccf)

    train_out = train_models(splits)
    cal_out = calibrate_all_models(
        train_out["val_preds"], train_out["test_preds"], splits.y_val, splits.y_test
    )

    # Select winning (model, calibrator) strictly by 5-fold OOF LogLoss on validation set
    selection_table = []
    for model_name, info in cal_out.items():
        best_cal = info["best_calibrator"]
        val_ll = info["val_oof_metrics"][best_cal]["log_loss"]
        selection_table.append((val_ll, model_name, best_cal))
    selection_table.sort(key=lambda t: t[0])
    _, winner_model, winner_cal = selection_table[0]

    pd_val_win = cal_out[winner_model]["val_oof_preds"][winner_cal]
    pd_test_win = cal_out[winner_model]["test_preds"][winner_cal]
    pd_test_win_raw = cal_out[winner_model]["test_preds"]["raw"]

    # Optimize threshold strictly on validation set (using calibrated OOF predictions)
    grid = np.linspace(0.05, 0.95, 181)
    opt_thr, val_curve = optimize_threshold(
        splits.y_val, pd_val_win, ead_val, econ.margin_rate, econ.lgd, grid=grid
    )
    test_curve = evaluate_policy_curve(
        splits.y_test, pd_test_win, ead_test, econ.margin_rate, econ.lgd, grid=grid
    )

    policy_val_opt = evaluate_threshold(splits.y_val, pd_val_win, ead_val, opt_thr, econ.margin_rate, econ.lgd)
    policy_test_opt = evaluate_threshold(splits.y_test, pd_test_win, ead_test, opt_thr, econ.margin_rate, econ.lgd)
    policy_test_05 = evaluate_threshold(splits.y_test, pd_test_win, ead_test, 0.50, econ.margin_rate, econ.lgd)
    policy_test_all = evaluate_threshold(splits.y_test, pd_test_win, ead_test, 1.00, econ.margin_rate, econ.lgd)

    # Also compare uncalibrated winner at theoretical threshold 0.25 vs calibrated optimal
    policy_test_raw_theo = evaluate_threshold(
        splits.y_test, pd_test_win_raw, ead_test, econ.theoretical_threshold, econ.margin_rate, econ.lgd
    )
    policy_test_cal_theo = evaluate_threshold(
        splits.y_test, pd_test_win, ead_test, econ.theoretical_threshold, econ.margin_rate, econ.lgd
    )

    sens_rows = lgd_sensitivity(
        splits.y_val,
        pd_val_win,
        ead_val,
        splits.y_test,
        pd_test_win,
        ead_test,
        econ.margin_rate,
        lgd_values=[0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    )

    segments = _compute_segment_analysis(df_test, splits.y_test, pd_test_win, ead_test, opt_thr, econ)

    # SHAP on LightGBM (exact TreeExplainer)
    shap_values, X_shap_sub, shap_top = compute_shap_values(
        train_out["models"]["lightgbm"], train_out["X_test_lgb"], max_samples=2000, random_state=RANDOM_STATE
    )

    # Reliability curves for winner (raw vs calibrated)
    rel_raw = reliability_bins(splits.y_test, pd_test_win_raw, n_bins=10)
    rel_cal = reliability_bins(splits.y_test, pd_test_win, n_bins=10)

    # Build clean model comparison dictionary
    models_summary: dict[str, Any] = {}
    for model_name, info in cal_out.items():
        bc = info["best_calibrator"]
        models_summary[model_name] = {
            "best_calibrator": bc,
            "val_oof_raw": info["val_oof_metrics"]["raw"],
            "val_oof_best_cal": info["val_oof_metrics"][bc],
            "test_raw": info["test_metrics"]["raw"],
            "test_platt": info["test_metrics"]["platt"],
            "test_isotonic": info["test_metrics"]["isotonic"],
            "test_best_cal": info["test_metrics"][bc],
        }

    # Dataset stats
    limit_all = df["LIMIT_BAL"].to_numpy(dtype=float)
    metrics_payload: dict[str, Any] = {
        "dataset": {
            "name": "Default of Credit Card Clients (Taiwan, UCI / OpenML)",
            "openml_id": DATASET_OPENML_ID,
            "license": "CC BY 4.0",
            "n_rows": int(len(df)),
            "n_raw_features": int(len(RAW_FEATURES)),
            "n_engineered_features": int(len(ENGINEERED_FEATURES)),
            "n_total_features": int(len(ALL_FEATURES)),
            "n_missing": int(df.isna().sum().sum()),
            "n_defaults": int(df[TARGET_COL].sum()),
            "n_non_defaults": int((1 - df[TARGET_COL]).sum()),
            "default_rate": float(df[TARGET_COL].mean()),
            "limit_bal_mean": float(np.mean(limit_all)),
            "limit_bal_median": float(np.median(limit_all)),
            "education_cleaned_count": int((df["EDUCATION"] == 4).sum()),
            "marriage_cleaned_count": int((df["MARRIAGE"] == 3).sum()),
        },
        "split": {
            "strategy": "Stratified 60/20/20",
            "random_state": RANDOM_STATE,
            "n_train": int(len(splits.y_train)),
            "n_val": int(len(splits.y_val)),
            "n_test": int(len(splits.y_test)),
            "default_rate_train": float(np.mean(splits.y_train)),
            "default_rate_val": float(np.mean(splits.y_val)),
            "default_rate_test": float(np.mean(splits.y_test)),
        },
        "training": {
            "lgbm_best_iter": train_out["lgbm_best_iter"],
            "catboost_best_iter": train_out["catboost_best_iter"],
        },
        "models": models_summary,
        "selection": {
            "criterion": "min 5-fold OOF LogLoss on validation set",
            "winner_model": winner_model,
            "winner_calibrator": winner_cal,
            "winner_val_oof_log_loss": float(cal_out[winner_model]["val_oof_metrics"][winner_cal]["log_loss"]),
        },
        "calibration_curves": {
            "winner_raw_test": rel_raw,
            "winner_calibrated_test": rel_cal,
        },
        "economics": econ.to_dict(),
        "business": {
            "optimal_threshold_val": float(opt_thr),
            "val_opt": policy_val_opt,
            "test_opt": policy_test_opt,
            "test_thr_05": policy_test_05,
            "test_approve_all": policy_test_all,
            "test_raw_at_theoretical_thr": policy_test_raw_theo,
            "test_cal_at_theoretical_thr": policy_test_cal_theo,
            "gain_vs_05_test": float(policy_test_opt["total_profit"] - policy_test_05["total_profit"]),
            "gain_vs_all_test": float(policy_test_opt["total_profit"] - policy_test_all["total_profit"]),
            "gain_pct_vs_05_test": float(
                (policy_test_opt["total_profit"] - policy_test_05["total_profit"])
                / max(abs(policy_test_05["total_profit"]), 1e-12)
                * 100.0
            ),
            "gain_pct_vs_all_test": float(
                (policy_test_opt["total_profit"] - policy_test_all["total_profit"])
                / max(abs(policy_test_all["total_profit"]), 1e-12)
                * 100.0
            ),
            "gain_per_10k_vs_05": float(
                (policy_test_opt["total_profit"] - policy_test_05["total_profit"]) / len(splits.y_test) * 10000.0
            ),
            "gain_per_10k_vs_all": float(
                (policy_test_opt["total_profit"] - policy_test_all["total_profit"]) / len(splits.y_test) * 10000.0
            ),
            "lgd_sensitivity": sens_rows,
            "segments": segments,
        },
        "shap": {
            "model_explained": "lightgbm",
            "n_samples": int(len(X_shap_sub)),
            "top_features": shap_top,
        },
        "curves": {
            "thresholds": [float(r["threshold"]) for r in val_curve],
            "val_profit_mln": [float(r["total_profit"] / 1e6) for r in val_curve],
            "test_profit_mln": [float(r["total_profit"] / 1e6) for r in test_curve],
            "test_approval_rate": [float(r["approval_rate"]) for r in test_curve],
        },
    }

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save compact SHAP bundle for plotting
    X_shap_num = X_shap_sub.copy()
    for col in X_shap_num.columns:
        X_shap_num[col] = pd.to_numeric(X_shap_num[col], errors="coerce").astype(float)
    np.savez_compressed(
        artifacts_dir / "shap_sample.npz",
        shap_values=shap_values.astype(np.float32),
        feature_values=X_shap_num.to_numpy(dtype=np.float32),
        feature_names=np.array(list(X_shap_num.columns), dtype=object),
    )

    return metrics_payload


if __name__ == "__main__":
    result = run_pipeline(Path(__file__).resolve().parents[2])
    win = result["selection"]["winner_model"]
    cal = result["selection"]["winner_calibrator"]
    m = result["models"][win]["test_best_cal"]
    b = result["business"]
    print(f"Winner: {win} ({cal})")
    print(
        f"Test metrics: ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, "
        f"Gini={m['gini']:.4f}, KS={m['ks']:.4f}, LogLoss={m['log_loss']:.4f}, "
        f"Brier={m['brier']:.4f}, ECE={m['ece']:.4f}"
    )
    print(
        f"Optimal thr (val)={b['optimal_threshold_val']:.3f} | "
        f"Test profit opt={b['test_opt']['total_profit']/1e6:.2f}M NT$ "
        f"(approval={b['test_opt']['approval_rate']*100:.1f}%) | "
        f"thr 0.50={b['test_thr_05']['total_profit']/1e6:.2f}M NT$ | "
        f"approve all={b['test_approve_all']['total_profit']/1e6:.2f}M NT$"
    )
