"""Generate 5 publication-ready figures strictly from artifacts/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from credit_scoring.data import FEATURE_LABELS_RU

NAVY = "#1B365D"
TEAL = "#0D7377"
BLUE = "#3B82A6"
AMBER = "#D97706"
RED = "#B91C1C"
SLATE = "#64748B"
LIGHT_GRAY = "#E2E8F0"
BG = "#FFFFFF"

MODEL_LABELS = {
    "logreg": "LogReg (L2)",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "blend_lgb_cat": "Бленд LGBM+Cat",
}

CAL_LABELS = {
    "raw": "Без калибровки",
    "platt": "Platt",
    "isotonic": "Isotonic",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "grid.color": LIGHT_GRAY,
            "grid.linewidth": 0.8,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "savefig.dpi": 200,
        }
    )


def plot_model_comparison(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 1: ROC-AUC, PR-AUC, Gini, KS on held-out test set."""
    model_order = ["logreg", "lightgbm", "catboost", "blend_lgb_cat"]
    metric_keys = [
        ("roc_auc", "ROC-AUC", NAVY),
        ("pr_auc", "PR-AUC", BLUE),
        ("gini", "Gini", TEAL),
        ("ks", "KS-stat", AMBER),
    ]

    x = np.arange(len(model_order))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    for i, (m_key, m_label, color) in enumerate(metric_keys):
        vals = [metrics["models"][m]["test_best_cal"][m_key] for m in model_order]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=m_label, color=color, edgecolor="none", zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

    winner = metrics["selection"]["winner_model"]
    winner_cal = metrics["selection"]["winner_calibrator"]
    ax.set_xticks(x)
    labels = [
        f"{MODEL_LABELS[m]}\n({'выбрана: ' + CAL_LABELS[winner_cal] if m == winner else CAL_LABELS[metrics['models'][m]['best_calibrator']]})"
        for m in model_order
    ]
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylim(0.0, 0.96)
    ax.set_ylabel("Значение метрики (test, n = 6 000)")
    ax.set_title("Сравнение моделей на отложенной тестовой выборке (test)", pad=28)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=9.5)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Reliability curve and calibration error comparison (test)."""
    winner = metrics["selection"]["winner_model"]
    winner_cal = metrics["selection"]["winner_calibrator"]
    w_info = metrics["models"][winner]

    rel_raw = metrics["calibration_curves"]["winner_raw_test"]
    rel_cal = metrics["calibration_curves"]["winner_calibrated_test"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left: reliability diagram
    ax1.plot([0, 1], [0, 1], "--", color=SLATE, linewidth=1.3, label="Идеальная калибровка", zorder=1)
    ax1.plot(
        rel_raw["mean_pred"],
        rel_raw["frac_pos"],
        "o-",
        color=AMBER,
        linewidth=2.0,
        markersize=6.2,
        label=f"До ({CAL_LABELS['raw']}, ECE={w_info['test_raw']['ece']:.4f})",
        zorder=3,
    )
    ax1.plot(
        rel_cal["mean_pred"],
        rel_cal["frac_pos"],
        "s-",
        color=TEAL,
        linewidth=2.1,
        markersize=6.2,
        label=f"После ({CAL_LABELS[winner_cal]}, ECE={w_info['test_best_cal']['ece']:.4f})",
        zorder=4,
    )
    max_xy = max(
        max(rel_raw["mean_pred"] + rel_raw["frac_pos"]),
        max(rel_cal["mean_pred"] + rel_cal["frac_pos"]),
        0.75,
    )
    upper = min(1.0, max_xy + 0.08)
    ax1.set_xlim(0.0, upper)
    ax1.set_ylim(0.0, upper)
    ax1.set_xlabel("Средняя предсказанная вероятность PD")
    ax1.set_ylabel("Фактическая доля дефолтов")
    ax1.set_title(f"Кривая калибровки: {MODEL_LABELS[winner]} (test)")
    ax1.grid(True, zorder=0)
    ax1.legend(loc="upper left", fontsize=8.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: LogLoss, Brier, ECE across calibration strategies
    cal_methods = ["raw", "platt", "isotonic"]
    cal_colors = [AMBER, TEAL, BLUE]
    err_keys = [("log_loss", "LogLoss"), ("brier", "Brier"), ("ece", "ECE")]
    x = np.arange(len(err_keys))
    width = 0.25

    for i, (cm, ccolor) in enumerate(zip(cal_methods, cal_colors)):
        vals = [w_info[f"test_{cm}"][ek] for ek, _ in err_keys]
        offset = (i - 1.0) * width
        bars = ax2.bar(
            x + offset,
            vals,
            width=width * 0.90,
            color=ccolor,
            label=CAL_LABELS[cm],
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.010,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([label for _, label in err_keys], fontsize=10.2)
    ax2.set_ylim(0.0, max(w_info["test_raw"]["log_loss"], 0.45) * 1.24)
    ax2.set_ylabel("Ошибка вероятностной оценки (ниже = лучше)")
    ax2.set_title(f"Метрики калибровки: {MODEL_LABELS[winner]} (test)")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=8.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_business_profit(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 3: Profit vs PD threshold (val/test) and policy comparison bar chart."""
    curves = metrics["curves"]
    thr = np.asarray(curves["thresholds"], dtype=float)
    val_prof = np.asarray(curves["val_profit_mln"], dtype=float)
    test_prof = np.asarray(curves["test_profit_mln"], dtype=float)

    b = metrics["business"]
    econ = metrics["economics"]
    opt_thr = float(b["optimal_threshold_val"])
    theo_thr = float(econ["theoretical_threshold"])
    p_opt_val = float(b["val_opt"]["total_profit"] / 1e6)
    p_opt_test = float(b["test_opt"]["total_profit"] / 1e6)
    p_05_test = float(b["test_thr_05"]["total_profit"] / 1e6)
    p_all_test = float(b["test_approve_all"]["total_profit"] / 1e6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9), gridspec_kw={"width_ratios": [1.38, 1.0]})

    ax1.axhline(0.0, color="#94A3B8", linewidth=1.0, linestyle=":", zorder=1)
    ax1.plot(thr, val_prof, "--", color=BLUE, linewidth=2.0, label="Прибыль на val (подбор порога)", zorder=2)
    ax1.plot(thr, test_prof, "-", color=NAVY, linewidth=2.3, label="Прибыль на test (проверка)", zorder=3)
    ax1.axvline(opt_thr, color=TEAL, linewidth=1.6, linestyle="-.", label=f"Оптимальный порог = {opt_thr:.3f}", zorder=2)
    ax1.axvline(theo_thr, color=SLATE, linewidth=1.2, linestyle=":", label=f"Теор. порог = {theo_thr:.3f}", zorder=1)
    ax1.axvline(0.50, color=AMBER, linewidth=1.4, linestyle="--", label="Наивный порог = 0.50", zorder=2)

    ax1.scatter([opt_thr], [p_opt_test], color=TEAL, s=68, zorder=5, edgecolor="#FFFFFF", linewidth=1.2)
    ax1.scatter([0.50], [p_05_test], color=AMBER, s=68, zorder=5, edgecolor="#FFFFFF", linewidth=1.2)

    y_min = min(float(np.min(test_prof)), float(np.min(val_prof)), 0.0)
    y_max = max(float(np.max(test_prof)), float(np.max(val_prof)))
    y_span = y_max - y_min
    ax1.set_ylim(y_min - 0.12 * y_span, y_max + 0.24 * y_span)
    ax1.set_xlim(0.05, 0.95)

    ax1.annotate(
        f"Test: {p_opt_test:.1f} млн",
        xy=(opt_thr, p_opt_test),
        xytext=(max(opt_thr - 0.17, 0.07), p_opt_test + 0.12 * y_span),
        fontsize=8.6,
        fontweight="bold",
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
    )
    ax1.annotate(
        f"Test: {p_05_test:.1f} млн",
        xy=(0.50, p_05_test),
        xytext=(0.57, p_05_test + 0.12 * y_span),
        fontsize=8.6,
        fontweight="bold",
        color="#B45309",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.1},
    )

    ax1.set_xlabel("Порог одобрения по вероятности дефолта (PD)")
    ax1.set_ylabel("Ожидаемая прибыль портфеля, млн NT$")
    ax1.set_title(f"Оптимизация порога (margin={int(econ['margin_rate']*100)}%, LGD={int(econ['lgd']*100)}%)")
    ax1.grid(True, zorder=0)
    ax1.legend(loc="lower left", fontsize=8.1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: policy comparison bars
    policies = ["Одобрять всех\n(порог 1.00)", "Порог 0.50\n(наивный)", f"Порог {opt_thr:.3f}\n(подбор на val)"]
    profits = [p_all_test, p_05_test, p_opt_test]
    approvals = [
        b["test_approve_all"]["approval_rate"] * 100.0,
        b["test_thr_05"]["approval_rate"] * 100.0,
        b["test_opt"]["approval_rate"] * 100.0,
    ]
    colors = [SLATE, AMBER, TEAL]
    bars = ax2.bar(policies, profits, color=colors, width=0.58, zorder=3)
    ax2.axhline(0.0, color="#64748B", linewidth=1.0, zorder=2)

    p_span = max(max(profits) - min(min(profits), 0.0), 10.0)
    ax2.set_ylim(min(min(profits), 0.0) - 0.14 * p_span, max(profits) + 0.28 * p_span)

    for bar, prof, appr in zip(bars, profits, approvals):
        y_pos = prof + 0.03 * p_span if prof >= 0 else prof - 0.09 * p_span
        va = "bottom" if prof >= 0 else "top"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{prof:.1f} млн\n(одобр. {appr:.1f}%)",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color="#1E293B",
        )

    gain_05 = (p_opt_test - p_05_test)
    gain_all = (p_opt_test - p_all_test)
    ax2.set_ylabel("Прибыль на тесте (n = 6 000), млн NT$")
    ax2.set_title(f"Эффект: +{gain_05:.1f} млн vs 0.50 (+{gain_all:.1f} vs всех)")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_top12(artifacts_dir: Path, out_path: Path) -> None:
    """Figure 4: Clean custom SHAP beeswarm + mean |SHAP| panel for top-12 features."""
    bundle = np.load(artifacts_dir / "shap_sample.npz", allow_pickle=True)
    sv = bundle["shap_values"]
    fv = bundle["feature_values"]
    names = [str(n) for n in bundle["feature_names"]]

    mean_abs = np.mean(np.abs(sv), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:12][::-1]  # bottom-to-top for horizontal plot

    cmap = LinearSegmentedColormap.from_list("shap_custom", ["#2563EB", "#94A3B8", "#DC2626"])
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(11.4, 6.2))
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[2.25, 0.85],
        height_ratios=[1.0, 0.055],
        wspace=0.07,
        hspace=0.30,
    )
    ax_bee = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1], sharey=ax_bee)
    ax_cbar = fig.add_subplot(gs[1, 0])

    ax_bee.axvline(0.0, color="#475569", linewidth=1.0, linestyle="--", zorder=1)
    y_positions = np.arange(len(top_idx))

    # Subsample points slightly if dense so beeswarm stays crisp
    max_pts = min(900, sv.shape[0])
    pt_idx = np.sort(rng.choice(sv.shape[0], size=max_pts, replace=False))

    for row_i, feat_i in enumerate(top_idx):
        s_vals = sv[pt_idx, feat_i]
        f_vals = fv[pt_idx, feat_i]
        # Robust percentile normalization for color
        finite_mask = np.isfinite(f_vals)
        if np.any(finite_mask):
            lo, hi = np.percentile(f_vals[finite_mask], [5, 95])
            if hi - lo > 1e-12:
                norm_f = np.clip((f_vals - lo) / (hi - lo), 0.0, 1.0)
            else:
                norm_f = np.full_like(f_vals, 0.5)
        else:
            norm_f = np.full_like(f_vals, 0.5)

        jitter = rng.uniform(-0.26, 0.26, size=len(s_vals))
        sc = ax_bee.scatter(
            s_vals,
            row_i + jitter,
            c=norm_f,
            cmap=cmap,
            s=11,
            alpha=0.68,
            linewidths=0,
            zorder=3,
        )

    labels_ru = [FEATURE_LABELS_RU.get(names[i], names[i]) for i in top_idx]
    ax_bee.set_yticks(y_positions)
    ax_bee.set_yticklabels(labels_ru, fontsize=9.6)
    ax_bee.set_xlabel("Вклад в log-odds дефолта (SHAP value)")
    ax_bee.set_title("SHAP-влияние топ-12 признаков (LightGBM, test)")
    ax_bee.grid(axis="x", zorder=0)
    ax_bee.spines["top"].set_visible(False)
    ax_bee.spines["right"].set_visible(False)

    # Colorbar in its own dedicated axis so ax_bee and ax_bar stay strictly aligned
    cbar = fig.colorbar(sc, cax=ax_cbar, orientation="horizontal")
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Низкое значение", "Среднее", "Высокое значение"])
    cbar.ax.tick_params(labelsize=8.6)
    cbar.outline.set_linewidth(0.5)

    # Right: mean |SHAP| bar chart
    bar_vals = [mean_abs[i] for i in top_idx]
    bars = ax_bar.barh(y_positions, bar_vals, height=0.62, color=NAVY, alpha=0.9, zorder=3)
    max_b = max(bar_vals)
    ax_bar.set_xlim(0.0, max_b * 1.32)
    ax_bar.set_ylim(-0.65, len(top_idx) - 0.35)
    for bar, val in zip(bars, bar_vals):
        ax_bar.text(
            val + max_b * 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#1E293B",
        )
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.set_xlabel("Средний |SHAP|")
    ax_bar.set_title("Важность")
    ax_bar.grid(axis="x", zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.24, right=0.97, top=0.91, bottom=0.09)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_and_slices(metrics: dict[str, Any], out_path: Path) -> None:
    """Figure 5: LGD sensitivity curve + segment slices by delay and credit limit."""
    sens = metrics["business"]["lgd_sensitivity"]
    lgds = np.array([r["lgd"] * 100.0 for r in sens])
    prof_opt = np.array([r["profit_opt_test"] / 1e6 for r in sens])
    prof_05 = np.array([r["profit_05_test"] / 1e6 for r in sens])
    prof_all = np.array([r["profit_all_test"] / 1e6 for r in sens])

    delay_slices = metrics["business"]["segments"]["by_delay"]
    limit_slices = metrics["business"]["segments"]["by_limit_quartile"]

    fig = plt.figure(figsize=(11.8, 5.1))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.48)

    ax_lgd = fig.add_subplot(gs[:, 0])
    ax_lgd.axhline(0.0, color="#94A3B8", linewidth=1.0, linestyle=":", zorder=1)
    ax_lgd.plot(lgds, prof_opt, "o-", color=TEAL, linewidth=2.3, markersize=6.5, label="Оптимальный порог (val)")
    ax_lgd.plot(lgds, prof_05, "s--", color=AMBER, linewidth=1.9, markersize=6.0, label="Порог 0.50")
    ax_lgd.plot(lgds, prof_all, "^:", color=RED, linewidth=1.8, markersize=6.0, label="Одобрять всех")

    base_lgd = metrics["economics"]["lgd"] * 100.0
    ax_lgd.axvline(base_lgd, color=SLATE, linewidth=1.1, linestyle="-.", alpha=0.8)
    ax_lgd.text(base_lgd + 1.0, float(np.max(prof_opt)) * 0.94, f"Базовый\nLGD={int(base_lgd)}%", fontsize=8.3, color=SLATE, va="top")

    ax_lgd.set_xlabel("Потери при дефолте, LGD (%)")
    ax_lgd.set_ylabel("Прибыль на тесте (n = 6 000), млн NT$")
    ax_lgd.set_title("Чувствительность прибыли к LGD")
    ax_lgd.set_xticks(lgds)
    ax_lgd.grid(True, zorder=0)
    ax_lgd.legend(loc="lower left", fontsize=8.8)
    ax_lgd.spines["top"].set_visible(False)
    ax_lgd.spines["right"].set_visible(False)

    # Top-right: delay slices
    ax_d = fig.add_subplot(gs[0, 1])
    d_labels = [s["group"] for s in delay_slices]
    d_def = [s["default_rate"] * 100.0 for s in delay_slices]
    d_app = [s["approval_rate_opt"] * 100.0 for s in delay_slices]
    xd = np.arange(len(d_labels))
    w = 0.36
    b1 = ax_d.bar(xd - w / 2, d_def, width=w, color=RED, alpha=0.88, label="Доля дефолтов", zorder=3)
    b2 = ax_d.bar(xd + w / 2, d_app, width=w, color=TEAL, alpha=0.90, label="Доля одобрений", zorder=3)
    for bar, v in list(zip(b1, d_def)) + list(zip(b2, d_app)):
        ax_d.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labels, fontsize=8.3)
    ax_d.set_ylim(0, 120)
    ax_d.set_ylabel("%")
    ax_d.set_title("Срезы по статусу просрочки (PAY_0)", fontsize=11.0)
    ax_d.grid(axis="y", zorder=0)
    ax_d.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    # Bottom-right: limit quartile slices
    ax_l = fig.add_subplot(gs[1, 1])
    l_labels = [s["group"] for s in limit_slices]
    l_def = [s["default_rate"] * 100.0 for s in limit_slices]
    l_app = [s["approval_rate_opt"] * 100.0 for s in limit_slices]
    xl = np.arange(len(l_labels))
    b3 = ax_l.bar(xl - w / 2, l_def, width=w, color=RED, alpha=0.88, label="Доля дефолтов", zorder=3)
    b4 = ax_l.bar(xl + w / 2, l_app, width=w, color=TEAL, alpha=0.90, label="Доля одобрений", zorder=3)
    for bar, v in list(zip(b3, l_def)) + list(zip(b4, l_app)):
        ax_l.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax_l.set_xticks(xl)
    ax_l.set_xticklabels(l_labels, fontsize=8.1)
    ax_l.set_ylim(0, 112)
    ax_l.set_ylabel("%")
    ax_l.set_title("Срезы по квартилям лимита (LIMIT_BAL)", fontsize=11.0)
    ax_l.grid(axis="y", zorder=0)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(project_root: Path | str = ".") -> list[Path]:
    """Read artifacts/metrics.json and produce all 5 charts in figures/."""
    _configure_style()
    root = Path(project_root)
    artifacts_dir = root / "artifacts"
    figures_dir = root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))

    paths = [
        figures_dir / "01_model_comparison.png",
        figures_dir / "02_calibration.png",
        figures_dir / "03_business_profit_curve.png",
        figures_dir / "04_shap_top12.png",
        figures_dir / "05_sensitivity_and_slices.png",
    ]
    plot_model_comparison(metrics, paths[0])
    plot_calibration(metrics, paths[1])
    plot_business_profit(metrics, paths[2])
    plot_shap_top12(artifacts_dir, paths[3])
    plot_sensitivity_and_slices(metrics, paths[4])
    return paths


if __name__ == "__main__":
    out = generate_all_plots(Path(__file__).resolve().parents[2])
    for p in out:
        print(f"Saved: {p}")
