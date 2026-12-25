"""Dataset loading, cleaning, and banking domain feature engineering."""

from __future__ import annotations

from pathlib import Path
import io
import zipfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

DATASET_OPENML_ID = 42477
UCI_BACKUP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

RAW_COLUMN_MAP = {
    "x1": "LIMIT_BAL",
    "x2": "SEX",
    "x3": "EDUCATION",
    "x4": "MARRIAGE",
    "x5": "AGE",
    "x6": "PAY_0",
    "x7": "PAY_2",
    "x8": "PAY_3",
    "x9": "PAY_4",
    "x10": "PAY_5",
    "x11": "PAY_6",
    "x12": "BILL_AMT1",
    "x13": "BILL_AMT2",
    "x14": "BILL_AMT3",
    "x15": "BILL_AMT4",
    "x16": "BILL_AMT5",
    "x17": "BILL_AMT6",
    "x18": "PAY_AMT1",
    "x19": "PAY_AMT2",
    "x20": "PAY_AMT3",
    "x21": "PAY_AMT4",
    "x22": "PAY_AMT5",
    "x23": "PAY_AMT6",
    "y": "default_next_month",
}

TARGET_COL = "default_next_month"
CAT_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]

RAW_FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

ENGINEERED_FEATURES = [
    "util_1",
    "util_mean_6m",
    "util_max_6m",
    "util_trend_1_6",
    "pay_max_delay_6m",
    "pay_mean_6m",
    "pay_months_delayed_6m",
    "pay_months_severe_6m",
    "pay_trend_recent",
    "pay_to_bill_ratio_1",
    "pay_to_bill_ratio_6m",
    "pay_amt_cv_6m",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
NUM_FEATURES = [col for col in ALL_FEATURES if col not in CAT_FEATURES]

FEATURE_LABELS_RU = {
    "LIMIT_BAL": "Кредитный лимит",
    "SEX": "Пол (код)",
    "EDUCATION": "Образование",
    "MARRIAGE": "Семейное положение",
    "AGE": "Возраст",
    "PAY_0": "Статус оплаты (мес. -1)",
    "PAY_2": "Статус оплаты (мес. -2)",
    "PAY_3": "Статус оплаты (мес. -3)",
    "PAY_4": "Статус оплаты (мес. -4)",
    "PAY_5": "Статус оплаты (мес. -5)",
    "PAY_6": "Статус оплаты (мес. -6)",
    "BILL_AMT1": "Сумма выписки (мес. -1)",
    "BILL_AMT2": "Сумма выписки (мес. -2)",
    "BILL_AMT3": "Сумма выписки (мес. -3)",
    "BILL_AMT4": "Сумма выписки (мес. -4)",
    "BILL_AMT5": "Сумма выписки (мес. -5)",
    "BILL_AMT6": "Сумма выписки (мес. -6)",
    "PAY_AMT1": "Платеж (мес. -1)",
    "PAY_AMT2": "Платеж (мес. -2)",
    "PAY_AMT3": "Платеж (мес. -3)",
    "PAY_AMT4": "Платеж (мес. -4)",
    "PAY_AMT5": "Платеж (мес. -5)",
    "PAY_AMT6": "Платеж (мес. -6)",
    "util_1": "Утилизация лимита (мес. -1)",
    "util_mean_6m": "Средняя утилизация (6 мес.)",
    "util_max_6m": "Макс. утилизация (6 мес.)",
    "util_trend_1_6": "Тренд утилизации (6 мес.)",
    "pay_max_delay_6m": "Макс. просрочка (6 мес.)",
    "pay_mean_6m": "Средний статус оплаты (6 мес.)",
    "pay_months_delayed_6m": "Месяцев с просрочкой > 0",
    "pay_months_severe_6m": "Месяцев с просрочкой >= 2",
    "pay_trend_recent": "Ухудшение статуса оплаты",
    "pay_to_bill_ratio_1": "Доля погашения (мес. -1)",
    "pay_to_bill_ratio_6m": "Доля погашения (6 мес.)",
    "pay_amt_cv_6m": "Вариативность платежей (CV)",
}


def _load_from_uci_backup() -> pd.DataFrame:
    """Fallback download from official UCI ML Repository ZIP/XLS archive."""
    with urlopen(UCI_BACKUP_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        xls_names = [n for n in zf.namelist() if n.lower().endswith(".xls")]
        if not xls_names:
            raise RuntimeError("No .xls file found inside UCI archive")
        with zf.open(xls_names[0]) as fh:
            raw = pd.read_excel(fh, header=1)
    if "ID" in raw.columns:
        raw = raw.drop(columns=["ID"])
    raw = raw.rename(columns={"default payment next month": TARGET_COL})
    return raw


def load_raw_dataset(cache_path: Path | str = "data/default_credit_card.parquet") -> pd.DataFrame:
    """Load Default of Credit Card Clients (30 000 rows) and cache to Parquet."""
    path = Path(cache_path)
    if path.exists():
        df = pd.read_parquet(path)
        if set(RAW_FEATURES + [TARGET_COL]).issubset(df.columns) and len(df) == 30000:
            return df

    try:
        bunch = fetch_openml(data_id=DATASET_OPENML_ID, as_frame=True)
        df = bunch.frame.copy()
        df = df.rename(columns=RAW_COLUMN_MAP)
    except Exception:
        df = _load_from_uci_backup()

    df = df[RAW_FEATURES + [TARGET_COL]].copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)
    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise")

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize undocumented categorical codes without altering target or row count."""
    cleaned = df.copy()
    # UCI documentation: EDUCATION 1=grad, 2=univ, 3=high school, 4=others; 0,5,6 undocumented
    cleaned["EDUCATION"] = cleaned["EDUCATION"].astype(int).replace({0: 4, 5: 4, 6: 4})
    # UCI documentation: MARRIAGE 1=married, 2=single, 3=others; 0 undocumented
    cleaned["MARRIAGE"] = cleaned["MARRIAGE"].astype(int).replace({0: 3})
    cleaned["SEX"] = cleaned["SEX"].astype(int)
    if TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)
    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise banking domain features from each client's 6-month history.

    All transformations depend strictly on the individual client's pre-target
    features, so no cross-row or train/test leakage is possible.
    """
    out = df.copy()
    limit = np.maximum(out["LIMIT_BAL"].to_numpy(dtype=float), 1.0)
    bills = out[BILL_COLS].to_numpy(dtype=float)
    pays = out[PAY_AMT_COLS].to_numpy(dtype=float)
    statuses = out[PAY_STATUS_COLS].to_numpy(dtype=float)

    util_mat = bills / limit[:, None]
    out["util_1"] = np.clip(util_mat[:, 0], -0.5, 2.5)
    out["util_mean_6m"] = np.clip(np.mean(util_mat, axis=1), -0.5, 2.5)
    out["util_max_6m"] = np.clip(np.max(util_mat, axis=1), -0.5, 2.5)
    out["util_trend_1_6"] = np.clip((bills[:, 0] - bills[:, 5]) / limit, -2.5, 2.5)

    out["pay_max_delay_6m"] = np.max(statuses, axis=1)
    out["pay_mean_6m"] = np.mean(statuses, axis=1)
    out["pay_months_delayed_6m"] = np.sum(statuses > 0, axis=1).astype(float)
    out["pay_months_severe_6m"] = np.sum(statuses >= 2, axis=1).astype(float)
    out["pay_trend_recent"] = statuses[:, 0] - np.mean(statuses[:, 1:], axis=1)

    # PAY_AMT1 settles prior statement BILL_AMT2
    prev_bill_1 = bills[:, 1]
    ratio_1 = np.where(prev_bill_1 > 0.0, pays[:, 0] / np.maximum(prev_bill_1, 1.0), 0.0)
    out["pay_to_bill_ratio_1"] = np.clip(ratio_1, 0.0, 5.0)

    sum_prev_pos_bills = np.sum(np.maximum(bills[:, 1:6], 0.0), axis=1)
    sum_pays_1_5 = np.sum(pays[:, 0:5], axis=1)
    ratio_6m = np.where(
        sum_prev_pos_bills > 0.0,
        sum_pays_1_5 / np.maximum(sum_prev_pos_bills, 1.0),
        0.0,
    )
    out["pay_to_bill_ratio_6m"] = np.clip(ratio_6m, 0.0, 5.0)

    pay_mean = np.mean(pays, axis=1)
    pay_std = np.std(pays, axis=1)
    out["pay_amt_cv_6m"] = pay_std / (pay_mean + 100.0)

    return out


def prepare_dataset(cache_path: Path | str = "data/default_credit_card.parquet") -> pd.DataFrame:
    """Load, clean, and enrich the dataset."""
    raw = load_raw_dataset(cache_path=cache_path)
    cleaned = clean_dataset(raw)
    enriched = engineer_features(cleaned)
    return enriched
