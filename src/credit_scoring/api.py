"""FastAPI MVP web service and browser UI for cost-sensitive credit card scoring."""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from credit_scoring.inference import DEFAULT_BUNDLE_PATH, ScoringEngine

MAX_CSV_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB guard before parsing CSV

app = FastAPI(
    title="Credit Card Default Scoring MVP",
    description=(
        "Прототип сервиса кредитного скоринга (Blend LightGBM + CatBoost + Platt calibration) "
        "с cost-sensitive оптимизацией порога одобрения и локальной SHAP-интерпретацией."
    ),
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return strict JSON-safe HTTP 422 even when raw payloads contain NaN/Infinity."""
    safe_errors = [
        {"loc": list(err.get("loc", [])), "msg": str(err.get("msg", "")), "type": str(err.get("type", ""))}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@lru_cache(maxsize=1)
def get_engine() -> ScoringEngine:
    return ScoringEngine.from_bundle(DEFAULT_BUNDLE_PATH)


class CreditApplication(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    LIMIT_BAL: float = Field(..., gt=0, le=5_000_000, description="Кредитный лимит, NT$")
    SEX: int = Field(..., ge=1, le=2, description="Пол (1=муж., 2=жен.)")
    EDUCATION: int = Field(..., ge=0, le=6, description="Образование (1=магистр/асп., 2=вуз, 3=школа, 4=другое)")
    MARRIAGE: int = Field(..., ge=0, le=3, description="Семейное положение (1=женат/замужем, 2=холост, 3=другое)")
    AGE: int = Field(..., ge=18, le=100, description="Возраст, лет")
    PAY_0: int = Field(..., ge=-2, le=9, description="Статус оплаты (мес. -1)")
    PAY_2: int = Field(..., ge=-2, le=9, description="Статус оплаты (мес. -2)")
    PAY_3: int = Field(..., ge=-2, le=9, description="Статус оплаты (мес. -3)")
    PAY_4: int = Field(..., ge=-2, le=9, description="Статус оплаты (мес. -4)")
    PAY_5: int = Field(..., ge=-2, le=9, description="Статус оплаты (мес. -5)")
    PAY_6: int = Field(..., ge=-2, le=9, description="Статус оплаты (мес. -6)")
    BILL_AMT1: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT2: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT3: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT4: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT5: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT6: float = Field(..., ge=-1_000_000, le=5_000_000)
    PAY_AMT1: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT2: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT3: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT4: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT5: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT6: float = Field(..., ge=0, le=5_000_000)


class BatchScoreRequest(BaseModel):
    applications: list[CreditApplication] = Field(..., min_length=1, max_length=5000)
    threshold: float | None = Field(default=None, ge=0.05, le=0.95)


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "winner_model": engine.winner_model,
        "calibrator": engine.winner_calibrator,
        "optimal_threshold": engine.optimal_threshold,
        "n_features": 35,
    }


@app.get("/api/v1/model-info")
def model_info() -> dict[str, Any]:
    engine = get_engine()
    return {
        "winner_model": engine.winner_model,
        "calibrator": engine.winner_calibrator,
        "optimal_threshold": engine.optimal_threshold,
        "economics": engine.econ.to_dict(),
        "test_summary": engine.test_summary,
        "demo_presets": engine.presets,
    }


@app.post("/api/v1/score")
def score_application(
    payload: CreditApplication,
    threshold: float | None = Query(default=None, ge=0.05, le=0.95),
    include_shap: bool = Query(default=True),
) -> dict[str, Any]:
    engine = get_engine()
    try:
        return engine.score_single(
            payload.model_dump(),
            threshold=threshold,
            include_shap=include_shap,
            top_k=6,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/score/batch-json")
def score_batch_json(payload: BatchScoreRequest) -> dict[str, Any]:
    engine = get_engine()
    df = pd.DataFrame([row.model_dump() for row in payload.applications])
    try:
        return engine.score_batch(df, threshold=payload.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/score/batch")
async def score_batch_csv(
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0.05, le=0.95),
) -> dict[str, Any]:
    engine = get_engine()
    raw_bytes = await file.read(MAX_CSV_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty")
    if len(raw_bytes) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded CSV exceeds 5 MiB limit")
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        return engine.score_batch(df, threshold=threshold)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV payload: {exc}") from exc


UI_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit Scoring MVP - Cost-Sensitive PD &amp; SHAP</title>
<style>
  :root {
    --navy: #1B365D;
    --teal: #0D7377;
    --bg: #F1F5F9;
    --card: #FFFFFF;
    --border: #CBD5E1;
    --text: #1E293B;
    --muted: #475569;
    --ok-bg: #ECFDF5;
    --ok-fg: #047857;
    --bad-bg: #FEF2F2;
    --bad-fg: #B91C1C;
    --warn-bg: #FFFBEB;
    --warn-fg: #B45309;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Liberation Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    background: var(--navy);
    color: #fff;
    border-bottom: 4px solid var(--teal);
  }
  .header-inner {
    max-width: 1240px;
    margin: 0 auto;
    padding: 16px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 20px; font-weight: 700; }
  header .sub { font-size: 13px; color: #CBD5E1; margin-top: 3px; }
  .badge-strip { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
  }
  main {
    max-width: 1240px;
    margin: 20px auto;
    padding: 0 20px 32px;
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }
  .card h2 {
    margin: 0 0 12px;
    font-size: 15px;
    color: var(--navy);
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 6px;
  }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
  .btn {
    cursor: pointer;
    border: 1px solid var(--border);
    background: #F8FAFC;
    color: var(--text);
    padding: 8px 12px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
  }
  .btn:hover { background: #E2E8F0; }
  .btn.active { background: var(--navy); color: #fff; border-color: var(--navy); }
  .btn-primary {
    background: var(--teal);
    color: #fff;
    border-color: var(--teal);
    padding: 10px 18px;
    font-size: 14px;
  }
  .btn-primary:hover { background: #09595C; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 10px; }
  .grid-6 { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin-bottom: 10px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px; }
  label { display: block; font-size: 11px; color: var(--muted); font-weight: 600; margin-bottom: 3px; }
  input, select {
    width: 100%;
    padding: 6px 8px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 13px;
    color: var(--text);
    background: #fff;
  }
  .section-lbl { font-size: 12px; font-weight: 700; color: var(--navy); margin: 10px 0 6px; }
  .verdict-box {
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .verdict-approve { background: var(--ok-bg); border: 2px solid var(--ok-fg); color: var(--ok-fg); }
  .verdict-decline { background: var(--bad-bg); border: 2px solid var(--bad-fg); color: var(--bad-fg); }
  .verdict-title { font-size: 24px; font-weight: 800; letter-spacing: 0.4px; }
  .verdict-meta { font-size: 12.5px; color: var(--text); margin-top: 3px; }
  .pd-big { font-size: 28px; font-weight: 800; text-align: right; }
  .kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 14px; }
  .kpi {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 10px 12px;
  }
  .kpi .k-lbl { font-size: 11px; color: var(--muted); font-weight: 600; }
  .kpi .k-val { font-size: 16px; font-weight: 700; color: var(--navy); margin-top: 2px; }
  .diff-banner {
    background: var(--warn-bg);
    border: 1px solid #F59E0B;
    color: var(--warn-fg);
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12.5px;
    margin-bottom: 14px;
    font-weight: 600;
  }
  .shap-row {
    display: grid;
    grid-template-columns: 195px 1fr 74px;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 12.5px;
  }
  .shap-track { background: #E2E8F0; height: 14px; border-radius: 4px; overflow: hidden; }
  .shap-bar-pos { background: #DC2626; height: 100%; border-radius: 4px; }
  .shap-bar-neg { background: #0D7377; height: 100%; border-radius: 4px; }
  .shap-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; }
  .batch-box { margin-top: 16px; padding-top: 12px; border-top: 1px solid #E2E8F0; }
  .muted { color: var(--muted); font-size: 12px; }
  .thr-row { display: flex; align-items: center; gap: 12px; margin: 12px 0; }
  .thr-row input[type="range"] { flex: 1; }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div>
      <h1>Credit Card Default Scoring MVP</h1>
      <div class="sub">УрФУ ИМО - Проектный практикум 3 | Blend (LightGBM + CatBoost) + Platt calibration + SHAP</div>
    </div>
    <div class="badge-strip" id="model-badges">
      <span class="pill">ROC-AUC: 0.7948</span>
      <span class="pill">ECE: 0.0106</span>
      <span class="pill">Порог opt: 0.235</span>
      <span class="pill">+5.58 млн NT$ vs 0.50</span>
    </div>
  </div>
</header>

<main>
  <section class="card">
    <h2>1. Профиль заемщика (реальные пресеты test или ручной ввод)</h2>
    <div class="presets" id="preset-buttons"></div>

    <div class="grid-4">
      <div><label>LIMIT_BAL (NT$)</label><input id="LIMIT_BAL" type="number" step="10000"></div>
      <div><label>AGE (лет)</label><input id="AGE" type="number" min="18" max="100"></div>
      <div><label>EDUCATION (1-4)</label><input id="EDUCATION" type="number" min="1" max="4"></div>
      <div><label>MARRIAGE (1-3)</label><input id="MARRIAGE" type="number" min="1" max="3"></div>
    </div>
    <input id="SEX" type="hidden" value="2">

    <div class="section-lbl">Статусы оплаты за 6 мес. (PAY_0 .. PAY_6: -1 вовремя, 0 револьвер, 1..8 мес. просрочки)</div>
    <div class="grid-6">
      <div><label>PAY_0 (-1м)</label><input id="PAY_0" type="number" min="-2" max="8"></div>
      <div><label>PAY_2 (-2м)</label><input id="PAY_2" type="number" min="-2" max="8"></div>
      <div><label>PAY_3 (-3м)</label><input id="PAY_3" type="number" min="-2" max="8"></div>
      <div><label>PAY_4 (-4м)</label><input id="PAY_4" type="number" min="-2" max="8"></div>
      <div><label>PAY_5 (-5м)</label><input id="PAY_5" type="number" min="-2" max="8"></div>
      <div><label>PAY_6 (-6м)</label><input id="PAY_6" type="number" min="-2" max="8"></div>
    </div>

    <div class="section-lbl">Суммы выписок BILL_AMT1..6 (NT$)</div>
    <div class="grid-6">
      <div><label>BILL_1</label><input id="BILL_AMT1" type="number" step="1000"></div>
      <div><label>BILL_2</label><input id="BILL_AMT2" type="number" step="1000"></div>
      <div><label>BILL_3</label><input id="BILL_AMT3" type="number" step="1000"></div>
      <div><label>BILL_4</label><input id="BILL_AMT4" type="number" step="1000"></div>
      <div><label>BILL_5</label><input id="BILL_AMT5" type="number" step="1000"></div>
      <div><label>BILL_6</label><input id="BILL_AMT6" type="number" step="1000"></div>
    </div>

    <div class="section-lbl">Платежи клиента PAY_AMT1..6 (NT$)</div>
    <div class="grid-6">
      <div><label>PAY_1</label><input id="PAY_AMT1" type="number" step="500"></div>
      <div><label>PAY_2</label><input id="PAY_AMT2" type="number" step="500"></div>
      <div><label>PAY_3</label><input id="PAY_AMT3" type="number" step="500"></div>
      <div><label>PAY_4</label><input id="PAY_AMT4" type="number" step="500"></div>
      <div><label>PAY_5</label><input id="PAY_AMT5" type="number" step="500"></div>
      <div><label>PAY_6</label><input id="PAY_AMT6" type="number" step="500"></div>
    </div>

    <div class="thr-row">
      <label style="margin:0;white-space:nowrap;">Порог одобрения PD &lt;=</label>
      <input id="threshold" type="range" min="0.05" max="0.80" step="0.005" value="0.235">
      <strong id="thr-val" style="min-width:48px;">0.235</strong>
      <button class="btn btn-primary" id="score-btn" type="button">Рассчитать скоринг</button>
    </div>

    <div class="batch-box">
      <div class="section-lbl">Пакетный скоринг портфеля (CSV с 23 исходными признаками)</div>
      <div style="display:flex;gap:8px;align-items:center;">
        <input type="file" id="csv-file" accept=".csv" style="flex:1;">
        <button class="btn" id="batch-btn" type="button">Оценить CSV</button>
      </div>
      <div id="batch-out" class="muted" style="margin-top:8px;">Загрузите CSV для расчета сводки по портфелю и сравнения с порогом 0.50.</div>
    </div>
  </section>

  <section class="card">
    <h2>2. Решение модели, экономика заявки и SHAP-объяснение</h2>
    <div id="result-root">
      <div class="muted">Загрузка профиля и расчет скоринга...</div>
    </div>
  </section>
</main>

<script>
const FIELDS = [
  "LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
  "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6",
  "BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6",
  "PAY_AMT1","PAY_AMT2","PAY_AMT3","PAY_AMT4","PAY_AMT5","PAY_AMT6"
];
let PRESETS = [];

function fmtInt(v) { return Math.round(v).toLocaleString("ru-RU"); }

function fillForm(obj) {
  for (const f of FIELDS) {
    const el = document.getElementById(f);
    if (el && obj[f] !== undefined) el.value = obj[f];
  }
}

function readForm() {
  const out = {};
  for (const f of FIELDS) {
    out[f] = Number(document.getElementById(f).value);
  }
  return out;
}

function renderResult(r) {
  const isApprove = r.decision === "APPROVE";
  const boxCls = isApprove ? "verdict-approve" : "verdict-decline";
  const pdPct = (r.pd_calibrated * 100).toFixed(2) + "%";
  const maxAbs = Math.max(...r.shap_top_factors.map(x => Math.abs(x.shap_value)), 0.05);

  let diffHtml = "";
  if (r.policy_differs_from_naive_05) {
    if (r.decision === "DECLINE") {
      diffHtml = `<div class="diff-banner">Cost-sensitive защита: наивный порог 0.50 выдал бы "${r.naive_05_decision_ru}", но порог ${r.threshold_used.toFixed(3)} блокирует убыточную заявку (ожидаемая прибыль ${fmtInt(r.expected_profit_if_approved)} ${r.currency}).</div>`;
    } else {
      diffHtml = `<div class="diff-banner">Порог выше 0.50 (${r.threshold_used.toFixed(3)}): текущая настройка выдает "${r.decision_ru}", тогда как порог 0.50 выдал бы "${r.naive_05_decision_ru}" (ожидаемая прибыль ${fmtInt(r.expected_profit_if_approved)} ${r.currency}).</div>`;
    }
  }

  const shapRows = r.shap_top_factors.map(f => {
    const pct = Math.min(100, Math.round(Math.abs(f.shap_value) / maxAbs * 100));
    const cls = f.shap_value > 0 ? "shap-bar-pos" : "shap-bar-neg";
    const sign = f.shap_value > 0 ? "+" : "";
    return `<div class="shap-row">
      <div><strong>${f.label_ru}</strong> <span class="muted">(${f.value})</span></div>
      <div class="shap-track"><div class="${cls}" style="width:${pct}%"></div></div>
      <div class="shap-val" style="color:${f.shap_value > 0 ? '#B91C1C' : '#0D7377'}">${sign}${f.shap_value.toFixed(3)}</div>
    </div>`;
  }).join("");

  document.getElementById("result-root").innerHTML = `
    <div class="verdict-box ${boxCls}">
      <div>
        <div class="verdict-title">${r.decision_ru}</div>
        <div class="verdict-meta">Риск-грейд: <strong>${r.risk_grade}</strong> | Порог PD &lt;= ${r.threshold_used.toFixed(3)} (безубыт. ${r.theoretical_breakeven.toFixed(3)})</div>
      </div>
      <div class="pd-big">PD ${pdPct}</div>
    </div>
    ${diffHtml}
    <div class="kpi-row">
      <div class="kpi"><div class="k-lbl">Экспозиция (EAD)</div><div class="k-val">${fmtInt(r.ead)} ${r.currency}</div></div>
      <div class="kpi"><div class="k-lbl">Ожидаемая прибыль</div><div class="k-val">${r.expected_profit_if_approved >= 0 ? '+' : ''}${fmtInt(r.expected_profit_if_approved)} ${r.currency}</div></div>
      <div class="kpi"><div class="k-lbl">LGBM / CatBoost (raw)</div><div class="k-val">${(r.pd_lightgbm*100).toFixed(1)}% / ${(r.pd_catboost*100).toFixed(1)}%</div></div>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="k-lbl">Утилизация (мес. -1)</div><div class="k-val">${(r.key_derived_features.util_1*100).toFixed(1)}%</div></div>
      <div class="kpi"><div class="k-lbl">Макс. просрочка (6м)</div><div class="k-val">${r.key_derived_features.pay_max_delay_6m > 0 ? r.key_derived_features.pay_max_delay_6m + ' мес.' : 'нет (0)'}</div></div>
      <div class="kpi"><div class="k-lbl">Погашение (6м)</div><div class="k-val">${(r.key_derived_features.pay_to_bill_ratio_6m*100).toFixed(1)}%</div></div>
    </div>
    <div class="section-lbl" style="margin-top:6px;">Топ-6 факторов решения (локальный SHAP по LightGBM, вклад в log-odds дефолта)</div>
    <div style="margin-top:8px;">${shapRows}</div>
    <div class="muted" style="margin-top:10px;">Красные полосы повышают риск дефолта (аргументы к отказу), бирюзовые снижают риск (аргументы к одобрению).</div>
  `;
}

async function runScore() {
  const thr = Number(document.getElementById("threshold").value);
  const resp = await fetch(`/api/v1/score?threshold=${thr}&include_shap=true`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(readForm())
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("result-root").innerHTML = `<div class="verdict-box verdict-decline">Ошибка: ${JSON.stringify(data.detail)}</div>`;
    return;
  }
  renderResult(data);
}

async function init() {
  const resp = await fetch("/api/v1/model-info");
  const info = await resp.json();
  PRESETS = info.demo_presets || [];
  document.getElementById("threshold").value = info.optimal_threshold;
  document.getElementById("thr-val").textContent = Number(info.optimal_threshold).toFixed(3);

  const wrap = document.getElementById("preset-buttons");
  PRESETS.forEach((p, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn" + (idx === 0 ? " active" : "");
    b.textContent = p.title;
    b.dataset.presetId = p.id;
    b.onclick = () => {
      document.querySelectorAll("#preset-buttons .btn").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      fillForm(p.features);
      runScore();
    };
    wrap.appendChild(b);
  });

  if (PRESETS.length > 0) {
    fillForm(PRESETS[0].features);
    await runScore();
  }
}

document.getElementById("threshold").addEventListener("input", e => {
  document.getElementById("thr-val").textContent = Number(e.target.value).toFixed(3);
});
document.getElementById("score-btn").addEventListener("click", runScore);
document.getElementById("batch-btn").addEventListener("click", async () => {
  const f = document.getElementById("csv-file").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  const thr = Number(document.getElementById("threshold").value);
  const resp = await fetch(`/api/v1/score/batch?threshold=${thr}`, { method: "POST", body: fd });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("batch-out").textContent = "Ошибка CSV: " + data.detail;
    return;
  }
  const s = data.summary;
  const gainSign = s.expected_gain_vs_naive_05 >= 0 ? "+" : "";
  document.getElementById("batch-out").innerHTML =
    `Оценено <strong>${s.n_rows}</strong> заявок: одобрено <strong>${s.n_approved} (${(s.approval_rate*100).toFixed(1)}%)</strong>, ` +
    `средний PD одобренных <strong>${(s.mean_pd_approved*100).toFixed(1)}%</strong>, ` +
    `ожид. прибыль <strong>${fmtInt(s.expected_profit_opt)} ${s.currency}</strong> ` +
    `(эффект vs 0.50: <strong>${gainSign}${fmtInt(s.expected_gain_vs_naive_05)} ${s.currency}</strong>).`;
});

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=UI_HTML)
