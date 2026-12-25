"""Production scoring engine for single and batch credit applications with SHAP explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

from credit_scoring.business import EconomicsConfig, compute_ead
from credit_scoring.data import (
    ALL_FEATURES,
    CAT_FEATURES,
    FEATURE_LABELS_RU,
    RAW_FEATURES,
    clean_dataset,
    engineer_features,
)
from credit_scoring.train import _apply_isotonic, _apply_platt

DEFAULT_BUNDLE_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model_bundle.joblib"


def assign_risk_grade(pd_prob: float) -> str:
    """Map calibrated probability of default to a 5-band credit risk grade."""
    if pd_prob < 0.10:
        return "A (Минимальный)"
    if pd_prob < 0.18:
        return "B (Низкий)"
    if pd_prob < 0.25:
        return "C (Умеренный)"
    if pd_prob < 0.45:
        return "D (Повышенный)"
    return "E (Высокий)"


def prepare_inference_frame(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate, clean, and engineer features identically to the training pipeline.

    Returns (X_cat, X_lgb) where X_cat keeps integer categories for CatBoost
    and X_lgb converts CAT_FEATURES to pandas 'category' dtype for LightGBM.
    """
    missing = [col for col in RAW_FEATURES if col not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")

    work = raw_df[RAW_FEATURES].copy()
    for col in RAW_FEATURES:
        work[col] = pd.to_numeric(work[col], errors="raise")
    if int(work.isna().sum().sum()) > 0:
        raise ValueError("Input contains NaN or missing values")
    arr = work.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains non-finite values (Inf / -Inf)")
    if bool((work["LIMIT_BAL"] <= 0).any() or (work["LIMIT_BAL"] > 5_000_000).any()):
        raise ValueError("LIMIT_BAL must be in (0, 5_000_000]")
    if bool((work["AGE"] < 18).any() or (work["AGE"] > 100).any()):
        raise ValueError("AGE must be in [18, 100]")
    if not set(work["SEX"].astype(int).unique()).issubset({1, 2}):
        raise ValueError("SEX must be 1 or 2")
    for pcol in ("PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"):
        if bool((work[pcol] < 0).any()):
            raise ValueError(f"{pcol} must be non-negative")

    cleaned = clean_dataset(work)
    enriched = engineer_features(cleaned)
    X_cat = enriched[ALL_FEATURES].copy()
    X_lgb = X_cat.copy()
    for col in CAT_FEATURES:
        X_lgb[col] = X_lgb[col].astype("category")
    return X_cat, X_lgb


class ScoringEngine:
    """Thread-safe in-memory inference engine backed by artifacts/model_bundle.joblib."""

    def __init__(self, bundle: dict[str, Any], bundle_path: Path | None = None) -> None:
        self.bundle = bundle
        self.bundle_path = bundle_path
        self.winner_model: str = bundle["winner_model"]
        self.winner_calibrator: str = bundle["winner_calibrator"]
        self.models: dict[str, Any] = bundle["models"]
        self.calibrator: Any = bundle["calibrator"]
        self.optimal_threshold: float = float(bundle["optimal_threshold_val"])
        econ_d = bundle["economics"]
        self.econ = EconomicsConfig(
            margin_rate=float(econ_d["margin_rate"]),
            lgd=float(econ_d["lgd"]),
            ccf=float(econ_d["ccf"]),
            currency=str(econ_d.get("currency", "NT$")),
        )
        self.presets: list[dict[str, Any]] = bundle.get("demo_presets", [])
        self.test_summary: dict[str, Any] = bundle.get("test_summary", {})
        self._shap_explainer = shap.TreeExplainer(self.models["lightgbm"])

    @classmethod
    def from_bundle(cls, path: Path | str = DEFAULT_BUNDLE_PATH) -> "ScoringEngine":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {p}. Run `uv run python -m credit_scoring.pipeline` first."
            )
        bundle = joblib.load(p)
        return cls(bundle=bundle, bundle_path=p)

    def _predict_raw_and_calibrated(
        self, X_cat: pd.DataFrame, X_lgb: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_lgb = self.models["lightgbm"].predict_proba(X_lgb)[:, 1]
        p_cat = self.models["catboost"].predict_proba(X_cat)[:, 1]

        if self.winner_model == "blend_lgb_cat":
            p_raw = 0.5 * p_lgb + 0.5 * p_cat
        elif self.winner_model == "lightgbm":
            p_raw = p_lgb
        elif self.winner_model == "catboost":
            p_raw = p_cat
        else:
            p_raw = self.models[self.winner_model].predict_proba(X_cat)[:, 1]

        p_raw = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.winner_calibrator == "platt" and self.calibrator is not None:
            p_cal = _apply_platt(self.calibrator, p_raw)
        elif self.winner_calibrator == "isotonic" and self.calibrator is not None:
            p_cal = _apply_isotonic(self.calibrator, p_raw)
        else:
            p_cal = p_raw
        return p_cal, p_raw, p_lgb, p_cat

    def explain_single(self, X_lgb: pd.DataFrame, X_cat: pd.DataFrame, top_k: int = 6) -> list[dict[str, Any]]:
        """Compute exact local SHAP contributions (LightGBM TreeExplainer) for one applicant."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=r"shap\.explainers\._tree")
            raw_sv = self._shap_explainer.shap_values(X_lgb)
        if isinstance(raw_sv, list):
            sv = np.asarray(raw_sv[1], dtype=float)[0]
        else:
            arr = np.asarray(raw_sv, dtype=float)
            sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        order = np.argsort(np.abs(sv))[::-1][:top_k]
        factors: list[dict[str, Any]] = []
        for idx in order:
            feat = str(X_lgb.columns[idx])
            val = float(X_cat.iloc[0, idx])
            contrib = float(sv[idx])
            factors.append(
                {
                    "feature": feat,
                    "label_ru": FEATURE_LABELS_RU.get(feat, feat),
                    "value": round(val, 4),
                    "shap_value": round(contrib, 5),
                    "direction": "повышает риск" if contrib > 0 else "снижает риск",
                }
            )
        return factors

    def score_single(
        self,
        applicant: dict[str, Any],
        threshold: float | None = None,
        include_shap: bool = True,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Score a single credit application and return calibrated PD, decision, economics, and SHAP."""
        thr = self.optimal_threshold if threshold is None else float(threshold)
        raw_df = pd.DataFrame([applicant])
        X_cat, X_lgb = prepare_inference_frame(raw_df)

        p_cal, p_raw, p_lgb, p_cat = self._predict_raw_and_calibrated(X_cat, X_lgb)
        pd_cal = float(p_cal[0])
        pd_raw = float(p_raw[0])
        limit_bal = float(X_cat["LIMIT_BAL"].iloc[0])
        ead = float(compute_ead(np.array([limit_bal]), ccf=self.econ.ccf)[0])
        expected_profit = float((1.0 - pd_cal) * self.econ.margin_rate * ead - pd_cal * self.econ.lgd * ead)

        decision = "APPROVE" if pd_cal <= thr else "DECLINE"
        naive_decision = "APPROVE" if pd_cal <= 0.50 else "DECLINE"

        result: dict[str, Any] = {
            "decision": decision,
            "decision_ru": "ОДОБРИТЬ" if decision == "APPROVE" else "ОТКАЗАТЬ",
            "naive_05_decision": naive_decision,
            "naive_05_decision_ru": "ОДОБРИТЬ" if naive_decision == "APPROVE" else "ОТКАЗАТЬ",
            "policy_differs_from_naive_05": decision != naive_decision,
            "pd_calibrated": round(pd_cal, 6),
            "pd_raw_blend": round(pd_raw, 6),
            "pd_lightgbm": round(float(p_lgb[0]), 6),
            "pd_catboost": round(float(p_cat[0]), 6),
            "threshold_used": round(thr, 4),
            "theoretical_breakeven": round(self.econ.theoretical_threshold, 4),
            "risk_grade": assign_risk_grade(pd_cal),
            "limit_bal": round(limit_bal, 2),
            "ead": round(ead, 2),
            "expected_profit_if_approved": round(expected_profit, 2),
            "currency": self.econ.currency,
            "key_derived_features": {
                "util_1": round(float(X_cat["util_1"].iloc[0]), 4),
                "util_max_6m": round(float(X_cat["util_max_6m"].iloc[0]), 4),
                "pay_max_delay_6m": int(X_cat["pay_max_delay_6m"].iloc[0]),
                "pay_months_delayed_6m": int(X_cat["pay_months_delayed_6m"].iloc[0]),
                "pay_to_bill_ratio_6m": round(float(X_cat["pay_to_bill_ratio_6m"].iloc[0]), 4),
            },
            "shap_top_factors": self.explain_single(X_lgb, X_cat, top_k=top_k) if include_shap else [],
        }
        return result

    def score_batch(
        self,
        raw_df: pd.DataFrame,
        threshold: float | None = None,
        max_rows: int = 5000,
    ) -> dict[str, Any]:
        """Score a batch DataFrame and return portfolio economics summary and per-row predictions."""
        if len(raw_df) == 0:
            raise ValueError("Batch input must contain at least 1 row")
        if len(raw_df) > max_rows:
            raise ValueError(f"Batch exceeds maximum allowed size of {max_rows} rows")

        thr = self.optimal_threshold if threshold is None else float(threshold)
        X_cat, X_lgb = prepare_inference_frame(raw_df)
        p_cal, p_raw, _, _ = self._predict_raw_and_calibrated(X_cat, X_lgb)

        limits = X_cat["LIMIT_BAL"].to_numpy(dtype=float)
        eads = compute_ead(limits, ccf=self.econ.ccf)
        exp_profit_vec = (1.0 - p_cal) * self.econ.margin_rate * eads - p_cal * self.econ.lgd * eads

        approved_opt = p_cal <= thr
        approved_05 = p_cal <= 0.50

        total_exp_profit_opt = float(np.sum(exp_profit_vec[approved_opt]))
        total_exp_profit_05 = float(np.sum(exp_profit_vec[approved_05]))
        total_exp_profit_all = float(np.sum(exp_profit_vec))

        items = []
        for i in range(len(raw_df)):
            items.append(
                {
                    "row_index": i,
                    "limit_bal": round(float(limits[i]), 2),
                    "ead": round(float(eads[i]), 2),
                    "pd_calibrated": round(float(p_cal[i]), 6),
                    "pd_raw_blend": round(float(p_raw[i]), 6),
                    "decision": "APPROVE" if bool(approved_opt[i]) else "DECLINE",
                    "risk_grade": assign_risk_grade(float(p_cal[i])),
                    "expected_profit_if_approved": round(float(exp_profit_vec[i]), 2),
                }
            )

        return {
            "summary": {
                "n_rows": int(len(raw_df)),
                "threshold_used": round(thr, 4),
                "n_approved": int(np.sum(approved_opt)),
                "approval_rate": round(float(np.mean(approved_opt)), 4),
                "mean_pd_all": round(float(np.mean(p_cal)), 4),
                "mean_pd_approved": round(float(np.mean(p_cal[approved_opt])), 4) if np.any(approved_opt) else 0.0,
                "expected_profit_opt": round(total_exp_profit_opt, 2),
                "expected_profit_naive_05": round(total_exp_profit_05, 2),
                "expected_profit_approve_all": round(total_exp_profit_all, 2),
                "expected_gain_vs_naive_05": round(total_exp_profit_opt - total_exp_profit_05, 2),
                "currency": self.econ.currency,
            },
            "predictions": items,
        }
