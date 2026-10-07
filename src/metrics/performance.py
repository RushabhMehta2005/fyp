"""Core strategy performance and IS/OOS generalization metrics."""

from __future__ import annotations

import numpy as np

from src.engine.simulator import SimulationResult


def annualized_sharpe(returns: np.ndarray, bars_per_year: int) -> float:
    """Compute annualized Sharpe ratio (zero risk-free rate)."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 3:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if not np.isfinite(sd) or sd < 1e-10:
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(float(bars_per_year)))


def per_bar_sharpe(returns: np.ndarray) -> float:
    """Compute non-annualized per-period Sharpe ratio."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 3:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if not np.isfinite(sd) or sd < 1e-10:
        return 0.0
    return float(np.mean(r) / sd)


def annualized_sortino(returns: np.ndarray, bars_per_year: int) -> float:
    """Compute annualized Sortino ratio using downside deviation below zero."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 3:
        return 0.0
    downside = np.minimum(r, 0.0)
    down_dev = float(np.sqrt(np.mean(downside**2)))
    if not np.isfinite(down_dev) or down_dev < 1e-10:
        return 0.0
    return float(np.mean(r) / down_dev * np.sqrt(float(bars_per_year)))


def max_drawdown(equity_curve: np.ndarray) -> float:
    """Compute maximum drawdown magnitude in [0, 1]."""
    eq = np.asarray(equity_curve, dtype=np.float64)
    if len(eq) < 2:
        return 0.0
    running_max = np.maximum.accumulate(np.maximum(eq, 1e-12))
    drawdowns = (running_max - eq) / running_max
    return float(np.clip(np.max(drawdowns), 0.0, 1.0))


def win_rate(returns: np.ndarray) -> float:
    """Compute fraction of active (non-zero) bars with strictly positive return."""
    r = np.asarray(returns, dtype=np.float64)
    active = r[np.abs(r) > 1e-10]
    if len(active) == 0:
        return 0.0
    return float(np.mean(active > 0.0))


def is_oos_sharpe_gap(is_sr: float, oos_sr: float) -> float:
    """Compute IS minus OOS Sharpe degradation gap (positive = overfitting decay)."""
    return float(is_sr - oos_sr)


def retention_ratio(is_sr: float, oos_sr: float, eps: float = 0.15) -> float:
    """Compute OOS / IS Sharpe retention ratio, bounded cleanly when IS <= eps."""
    if is_sr <= eps:
        return 0.0 if oos_sr <= 0.0 else 1.0
    return float(np.clip(oos_sr / is_sr, -2.0, 2.0))


def compute_performance_summary(
    result: SimulationResult,
    is_end: int,
    bars_per_year: int,
) -> dict[str, float]:
    """Compute full IS, OOS, and full-sample performance statistics."""
    r_full = result.returns
    r_is = r_full[:is_end]
    r_oos = r_full[is_end:]

    eq_is = np.cumprod(1.0 + np.clip(r_is, -0.95, 5.0))
    eq_oos = np.cumprod(1.0 + np.clip(r_oos, -0.95, 5.0))

    sr_is = annualized_sharpe(r_is, bars_per_year)
    sr_oos = annualized_sharpe(r_oos, bars_per_year)
    sr_full = annualized_sharpe(r_full, bars_per_year)

    return {
        "is_sharpe": sr_is,
        "oos_sharpe": sr_oos,
        "full_sharpe": sr_full,
        "is_sortino": annualized_sortino(r_is, bars_per_year),
        "oos_sortino": annualized_sortino(r_oos, bars_per_year),
        "is_max_dd": max_drawdown(eq_is),
        "oos_max_dd": max_drawdown(eq_oos),
        "full_max_dd": max_drawdown(result.equity_curve),
        "is_win_rate": win_rate(r_is),
        "oos_win_rate": win_rate(r_oos),
        "mean_turnover": float(np.mean(result.turnover)),
        "ann_turnover": float(np.mean(result.turnover) * bars_per_year),
        "sharpe_gap": is_oos_sharpe_gap(sr_is, sr_oos),
        "retention_ratio": retention_ratio(sr_is, sr_oos),
        "avg_cost_bps": float(result.total_cost_bps),
        "fill_rate": float(result.fill_rate),
        "runtime_ms": float(result.runtime_ms),
    }
