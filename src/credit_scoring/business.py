"""Cost-sensitive credit approval economics and threshold optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class EconomicsConfig:
    """Illustrative portfolio economics in NT$ for unsecured credit cards.

    Since the public UCI dataset does not contain internal bank margins or
    recovery rates, parameters represent an explicit scenario analyzed via
    LGD sensitivity.
    """

    margin_rate: float = 0.20  # Annualized net margin on EAD for non-defaulting clients
    lgd: float = 0.60  # Loss Given Default fraction of EAD
    ccf: float = 0.50  # Credit Conversion Factor applied to LIMIT_BAL to obtain EAD
    currency: str = "NT$"

    @property
    def theoretical_threshold(self) -> float:
        """Bayes-optimal break-even PD for well-calibrated probabilities."""
        return float(self.margin_rate / (self.margin_rate + self.lgd))

    def to_dict(self) -> dict[str, float | str]:
        data = asdict(self)
        data["theoretical_threshold"] = round(self.theoretical_threshold, 6)
        return data


def compute_ead(limit_bal: np.ndarray, ccf: float = 0.50) -> np.ndarray:
    """Compute ex-ante Exposure at Default as CCF * LIMIT_BAL."""
    arr = np.asarray(limit_bal, dtype=float)
    if np.any(arr < 0):
        raise ValueError("limit_bal must be non-negative")
    if not (0.0 < ccf <= 1.0):
        raise ValueError("ccf must be in (0, 1]")
    return arr * ccf


def evaluate_threshold(
    y_true: np.ndarray,
    pd_pred: np.ndarray,
    ead: np.ndarray,
    threshold: float,
    margin_rate: float,
    lgd: float,
) -> dict[str, float]:
    """Evaluate expected realized profit for an approve-if-PD<=threshold policy."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pd_pred, dtype=float)
    exp_arr = np.asarray(ead, dtype=float)
    if not (len(y) == len(p) == len(exp_arr)):
        raise ValueError("y_true, pd_pred, and ead must have the same length")
    if len(y) == 0:
        raise ValueError("Inputs must be non-empty")

    approve = p <= threshold
    n_total = len(y)
    n_approved = int(np.sum(approve))

    profit_vec = np.where(y == 0, margin_rate * exp_arr, -lgd * exp_arr)
    total_profit = float(np.sum(profit_vec[approve]))
    profit_per_applicant = float(total_profit / n_total)
    approval_rate = float(n_approved / n_total)
    total_ead_approved = float(np.sum(exp_arr[approve]))
    if n_approved > 0:
        bad_rate_approved = float(np.mean(y[approve]))
        profit_per_approved = float(total_profit / n_approved)
        # EAD-weighted default rate among approved clients
        ead_default_rate = float(np.sum(exp_arr[approve] * y[approve]) / max(total_ead_approved, 1e-12))
    else:
        bad_rate_approved = 0.0
        profit_per_approved = 0.0
        ead_default_rate = 0.0

    return {
        "threshold": float(threshold),
        "n_total": float(n_total),
        "n_approved": float(n_approved),
        "approval_rate": approval_rate,
        "total_profit": total_profit,
        "profit_per_applicant": profit_per_applicant,
        "profit_per_approved": profit_per_approved,
        "bad_rate_approved": bad_rate_approved,
        "ead_default_rate_approved": ead_default_rate,
        "total_ead_approved": total_ead_approved,
    }


def optimize_threshold(
    y_val: np.ndarray,
    pd_val: np.ndarray,
    ead_val: np.ndarray,
    margin_rate: float,
    lgd: float,
    grid: np.ndarray | None = None,
) -> tuple[float, list[dict[str, float]]]:
    """Find the PD threshold maximizing total profit strictly on validation data."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)

    curve: list[dict[str, float]] = []
    best_thr = float(grid[0])
    best_profit = -np.inf

    for thr in grid:
        res = evaluate_threshold(y_val, pd_val, ead_val, float(thr), margin_rate, lgd)
        curve.append(res)
        if res["total_profit"] > best_profit:
            best_profit = res["total_profit"]
            best_thr = float(thr)

    return best_thr, curve


def evaluate_policy_curve(
    y_true: np.ndarray,
    pd_pred: np.ndarray,
    ead: np.ndarray,
    margin_rate: float,
    lgd: float,
    grid: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Compute policy profit curve across a grid of PD thresholds."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    return [evaluate_threshold(y_true, pd_pred, ead, float(t), margin_rate, lgd) for t in grid]


def lgd_sensitivity(
    y_val: np.ndarray,
    pd_val: np.ndarray,
    ead_val: np.ndarray,
    y_test: np.ndarray,
    pd_test: np.ndarray,
    ead_test: np.ndarray,
    margin_rate: float,
    lgd_values: list[float] | None = None,
) -> list[dict[str, float]]:
    """Evaluate how optimal threshold and test profit gain depend on LGD."""
    if lgd_values is None:
        lgd_values = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

    rows: list[dict[str, float]] = []
    for lgd in lgd_values:
        opt_thr, _ = optimize_threshold(y_val, pd_val, ead_val, margin_rate, lgd)
        test_opt = evaluate_threshold(y_test, pd_test, ead_test, opt_thr, margin_rate, lgd)
        test_05 = evaluate_threshold(y_test, pd_test, ead_test, 0.50, margin_rate, lgd)
        test_all = evaluate_threshold(y_test, pd_test, ead_test, 1.00, margin_rate, lgd)
        rows.append(
            {
                "lgd": float(lgd),
                "theoretical_threshold": float(margin_rate / (margin_rate + lgd)),
                "optimal_threshold_val": float(opt_thr),
                "approval_rate_test": float(test_opt["approval_rate"]),
                "profit_opt_test": float(test_opt["total_profit"]),
                "profit_05_test": float(test_05["total_profit"]),
                "profit_all_test": float(test_all["total_profit"]),
                "gain_vs_05_test": float(test_opt["total_profit"] - test_05["total_profit"]),
                "gain_vs_all_test": float(test_opt["total_profit"] - test_all["total_profit"]),
                "profit_per_applicant_opt_test": float(test_opt["profit_per_applicant"]),
            }
        )
    return rows
