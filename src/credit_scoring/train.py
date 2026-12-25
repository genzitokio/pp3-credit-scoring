"""Model training, calibration, metrics, and SHAP computation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_scoring.data import ALL_FEATURES, CAT_FEATURES, NUM_FEATURES, TARGET_COL

RANDOM_STATE = 42


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray


def make_splits(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> DataSplits:
    """Create deterministic stratified 60 / 20 / 20 train / val / test splits."""
    indices = np.arange(len(df))
    y = df[TARGET_COL].to_numpy(dtype=int)

    idx_train, idx_temp = train_test_split(
        indices, test_size=0.40, stratify=y, random_state=random_state
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=y[idx_temp], random_state=random_state
    )

    X = df[ALL_FEATURES]
    return DataSplits(
        X_train=X.iloc[idx_train].reset_index(drop=True),
        y_train=y[idx_train],
        X_val=X.iloc[idx_val].reset_index(drop=True),
        y_val=y[idx_val],
        X_test=X.iloc[idx_test].reset_index(drop=True),
        y_test=y[idx_test],
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
    )


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps))


def compute_ks(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation statistic: max(TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y_true, probs)
    return float(np.max(tpr - fpr))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width bins in [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def reliability_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, list[float | int]]:
    """Compute quantile/equal-width reliability diagram coordinates."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    # Use quantile bins so every bin carries stable sample size
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(p, quantiles)
    edges = np.unique(edges)
    mean_pred: list[float] = []
    frac_pos: list[float] = []
    counts: list[int] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_pred.append(float(np.mean(p[mask])))
        frac_pos.append(float(np.mean(y[mask])))
        counts.append(cnt)
    return {"mean_pred": mean_pred, "frac_pos": frac_pos, "counts": counts}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute discrimination and calibration metrics for binary PD predictions."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    return {
        "roc_auc": auc,
        "pr_auc": ap,
        "gini": float(2.0 * auc - 1.0),
        "ks": compute_ks(y, p),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": compute_ece(y, p, n_bins=10),
        "mean_pd": float(np.mean(p)),
        "base_rate": float(np.mean(y)),
    }


def _fit_platt(probs_val: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    z = _safe_logit(probs_val).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    cal.fit(z, y_val)
    return cal


def _apply_platt(cal: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    z = _safe_logit(probs).reshape(-1, 1)
    return np.clip(cal.predict_proba(z)[:, 1], 1e-6, 1.0 - 1e-6)


def _fit_isotonic(probs_val: np.ndarray, y_val: np.ndarray) -> IsotonicRegression:
    cal = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
    cal.fit(np.asarray(probs_val, dtype=float), y_val)
    return cal


def _apply_isotonic(cal: IsotonicRegression, probs: np.ndarray) -> np.ndarray:
    return np.clip(cal.predict(np.asarray(probs, dtype=float)), 1e-6, 1.0 - 1e-6)


def cross_val_calibration_on_val(
    probs_val: np.ndarray, y_val: np.ndarray, random_state: int = RANDOM_STATE
) -> tuple[str, dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Select calibrator via 5-fold OOF LogLoss inside validation set."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_raw = np.clip(np.asarray(probs_val, dtype=float), 1e-6, 1.0 - 1e-6)
    oof_platt = np.zeros_like(oof_raw)
    oof_iso = np.zeros_like(oof_raw)

    for tr_idx, va_idx in skf.split(oof_raw.reshape(-1, 1), y_val):
        p_cal = _fit_platt(oof_raw[tr_idx], y_val[tr_idx])
        oof_platt[va_idx] = _apply_platt(p_cal, oof_raw[va_idx])
        i_cal = _fit_isotonic(oof_raw[tr_idx], y_val[tr_idx])
        oof_iso[va_idx] = _apply_isotonic(i_cal, oof_raw[va_idx])

    oof_preds = {"raw": oof_raw, "platt": oof_platt, "isotonic": oof_iso}
    oof_metrics = {k: compute_metrics(y_val, v) for k, v in oof_preds.items()}
    best_method = min(oof_metrics, key=lambda k: oof_metrics[k]["log_loss"])
    return best_method, oof_metrics, oof_preds


def train_models(splits: DataSplits) -> dict[str, Any]:
    """Train LogReg baseline, LightGBM, CatBoost, and 50/50 gradient-boosting blend."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )
    logreg = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    logreg.fit(splits.X_train, splits.y_train)

    X_train_lgb = splits.X_train.copy()
    X_val_lgb = splits.X_val.copy()
    X_test_lgb = splits.X_test.copy()
    for col in CAT_FEATURES:
        X_train_lgb[col] = X_train_lgb[col].astype("category")
        X_val_lgb[col] = X_val_lgb[col].astype("category")
        X_test_lgb[col] = X_test_lgb[col].astype("category")

    lgbm = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_train_lgb,
        splits.y_train,
        eval_set=[(X_val_lgb, splits.y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )

    cat = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=5.0,
        eval_metric="Logloss",
        random_seed=RANDOM_STATE,
        cat_features=CAT_FEATURES,
        thread_count=-1,
        verbose=0,
    )
    cat.fit(
        splits.X_train,
        splits.y_train,
        eval_set=(splits.X_val, splits.y_val),
        early_stopping_rounds=100,
        verbose=False,
    )

    val_preds = {
        "logreg": logreg.predict_proba(splits.X_val)[:, 1],
        "lightgbm": lgbm.predict_proba(X_val_lgb)[:, 1],
        "catboost": cat.predict_proba(splits.X_val)[:, 1],
    }
    test_preds = {
        "logreg": logreg.predict_proba(splits.X_test)[:, 1],
        "lightgbm": lgbm.predict_proba(X_test_lgb)[:, 1],
        "catboost": cat.predict_proba(splits.X_test)[:, 1],
    }
    val_preds["blend_lgb_cat"] = 0.5 * val_preds["lightgbm"] + 0.5 * val_preds["catboost"]
    test_preds["blend_lgb_cat"] = 0.5 * test_preds["lightgbm"] + 0.5 * test_preds["catboost"]

    return {
        "models": {"logreg": logreg, "lightgbm": lgbm, "catboost": cat},
        "val_preds": val_preds,
        "test_preds": test_preds,
        "X_test_lgb": X_test_lgb,
        "lgbm_best_iter": int(lgbm.best_iteration_ or lgbm.n_estimators),
        "catboost_best_iter": int(cat.get_best_iteration() or 0),
    }


def calibrate_all_models(
    val_preds: dict[str, np.ndarray],
    test_preds: dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate raw, Platt, and Isotonic calibration on every model without leakage."""
    results: dict[str, Any] = {}
    for name in val_preds:
        p_val_raw = val_preds[name]
        p_test_raw = test_preds[name]

        best_method, oof_metrics, oof_preds = cross_val_calibration_on_val(p_val_raw, y_val)

        platt_full = _fit_platt(p_val_raw, y_val)
        iso_full = _fit_isotonic(p_val_raw, y_val)

        test_cal = {
            "raw": np.clip(p_test_raw, 1e-6, 1.0 - 1e-6),
            "platt": _apply_platt(platt_full, p_test_raw),
            "isotonic": _apply_isotonic(iso_full, p_test_raw),
        }
        test_metrics = {k: compute_metrics(y_test, v) for k, v in test_cal.items()}
        val_oof_metrics = oof_metrics

        results[name] = {
            "best_calibrator": best_method,
            "val_oof_metrics": val_oof_metrics,
            "test_metrics": test_metrics,
            "val_oof_preds": oof_preds,
            "test_preds": test_cal,
            "calibrators": {
                "raw": None,
                "platt": platt_full,
                "isotonic": iso_full,
            },
        }
    return results


def compute_shap_values(
    model: lgb.LGBMClassifier,
    X_sample: pd.DataFrame,
    max_samples: int = 2000,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, pd.DataFrame, list[dict[str, float | str]]]:
    """Compute SHAP values on a deterministic test subsample for interpretability."""
    if len(X_sample) > max_samples:
        rng = np.random.default_rng(random_state)
        chosen = np.sort(rng.choice(len(X_sample), size=max_samples, replace=False))
        X_sub = X_sample.iloc[chosen].reset_index(drop=True)
    else:
        X_sub = X_sample.reset_index(drop=True)

    explainer = shap.TreeExplainer(model)
    raw_sv = explainer.shap_values(X_sub)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[1], dtype=float)
    else:
        sv = np.asarray(raw_sv, dtype=float)
        if sv.ndim == 3:
            sv = sv[:, :, 1]

    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_features = [
        {"feature": str(X_sub.columns[i]), "mean_abs_shap": float(mean_abs[i])}
        for i in order[:15]
    ]
    return sv, X_sub, top_features
