"""Exact statistical backtest overfitting detection metrics.

Implements:
  1. Deflated Sharpe Ratio (DSR) — Bailey & Lopez de Prado (2014)
  2. Exact CSCV Probability of Backtest Overfitting (PBO, S=12 -> 924 splits)
     — Bailey, Borwein, Lopez de Prado & Zhu (2017)
  3. Combinatorial Purged Cross-Validation (CPCV) with purging & embargo
     — Lopez de Prado (2018)
  4. Rolling Walk-Forward Validation (WFV) baseline for comparative analysis
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew

from src.metrics.performance import per_bar_sharpe

EULER_MASCHERONI: float = 0.5772156649015329


# ---------------------------------------------------------------------------
# 1. Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
# ---------------------------------------------------------------------------


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Compute Bailey & Lopez de Prado (2014) expected maximum Sharpe under N trials.

    Formula:
        E[max SR] ≈ sqrt(V[{SR_n}]) * ((1 - gamma) * Phi^{-1}(1 - 1/N)
                                       + gamma * Phi^{-1}(1 - 1/(N * e)))
    """
    if n_trials <= 1 or sharpe_variance <= 0.0:
        return 0.0
    n_f = float(n_trials)
    p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / n_f))
    p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / (n_f * np.e)))
    z1 = float(norm.ppf(p1))
    z2 = float(norm.ppf(p2))
    return float(np.sqrt(sharpe_variance) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    trial_sharpe_variance: float | None = None,
    trial_per_bar_sharpes: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact Deflated Sharpe Ratio (DSR) and supporting statistics.

    All Sharpe quantities inside the Bailey & Lopez de Prado (2014) non-normal
    variance adjustment are computed consistently in per-period (non-annualized)
    units so that skewness (gamma_3) and kurtosis (gamma_4) terms are exact.

    Parameters
    ----------
    returns : np.ndarray
        Strategy per-bar return series of length T.
    n_trials : int
        Effective number of strategy configurations/trials searched (N >= 1).
    trial_sharpe_variance : float | None
        Variance V[{SR_n}] of per-bar Sharpe ratios across the N trials.
        If None, estimated from `trial_per_bar_sharpes` (or 1/(T-1) null fallback).
    trial_per_bar_sharpes : np.ndarray | None
        Optional array of per-bar Sharpe ratios across trials to estimate V[{SR_n}].

    Returns
    -------
    dict[str, float]
        Keys: dsr, psr, sr_per_bar, sr0_benchmark, skewness, kurtosis_non_excess,
        sr_std_error, n_trials.
    """
    r = np.asarray(returns, dtype=np.float64)
    t_len = len(r)
    if t_len < 5:
        return {
            "dsr": 0.0,
            "psr": 0.0,
            "sr_per_bar": 0.0,
            "sr0_benchmark": 0.0,
            "skewness": 0.0,
            "kurtosis_non_excess": 3.0,
            "sr_std_error": 1.0,
            "n_trials": float(n_trials),
        }

    sr_hat = per_bar_sharpe(r)
    if abs(sr_hat) < 1e-12 and float(np.std(r, ddof=1)) < 1e-10:
        return {
            "dsr": 0.0,
            "psr": 0.0,
            "sr_per_bar": 0.0,
            "sr0_benchmark": 0.0,
            "skewness": 0.0,
            "kurtosis_non_excess": 3.0,
            "sr_std_error": 1.0,
            "n_trials": float(n_trials),
        }

    gamma_3 = float(skew(r, bias=False))
    gamma_4 = float(kurtosis(r, fisher=False, bias=False))  # non-excess (Normal = 3.0)
    if not np.isfinite(gamma_3):
        gamma_3 = 0.0
    if not np.isfinite(gamma_4):
        gamma_4 = 3.0

    # Variance of trial per-bar Sharpe ratios V[{SR_n}]
    if trial_sharpe_variance is not None:
        v_sr = float(max(trial_sharpe_variance, 0.0))
    elif trial_per_bar_sharpes is not None and len(trial_per_bar_sharpes) >= 2:
        v_sr = float(np.var(trial_per_bar_sharpes, ddof=1))
    else:
        # Under H0 (iid zero-alpha trials), Var(SR_hat) ≈ 1 / (T - 1)
        v_sr = 1.0 / max(t_len - 1, 1)

    sr0 = expected_max_sharpe(n_trials=max(1, int(n_trials)), sharpe_variance=v_sr)

    # Non-normal Sharpe ratio standard error (Mertens 2002 / Bailey & Lopez de Prado 2014)
    denom_inner = 1.0 - gamma_3 * sr_hat + ((gamma_4 - 1.0) / 4.0) * (sr_hat**2)
    denom_inner = max(denom_inner, 1e-8)
    sr_se = float(np.sqrt(denom_inner / max(t_len - 1, 1)))

    z_dsr = (sr_hat - sr0) / sr_se
    z_psr = sr_hat / sr_se

    return {
        "dsr": float(norm.cdf(z_dsr)),
        "psr": float(norm.cdf(z_psr)),
        "sr_per_bar": float(sr_hat),
        "sr0_benchmark": float(sr0),
        "skewness": float(gamma_3),
        "kurtosis_non_excess": float(gamma_4),
        "sr_std_error": float(sr_se),
        "n_trials": float(n_trials),
    }


# ---------------------------------------------------------------------------
# 2. Exact CSCV Probability of Backtest Overfitting (PBO)
# ---------------------------------------------------------------------------


@dataclass
class CSCVResult:
    """Complete output of Combinatorially Symmetric Cross-Validation (CSCV)."""

    pbo: float
    logits: np.ndarray
    omegas: np.ndarray
    is_winner_sharpes: np.ndarray
    oos_winner_sharpes: np.ndarray
    mean_is_oos_gap: float
    prob_oos_loss: float
    n_splits: int
    n_blocks: int


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    n_blocks: int = 12,
    bars_per_year: int = 1512,
) -> CSCVResult:
    """Compute exact CSCV Probability of Backtest Overfitting (PBO).

    Partitions T observations into S = `n_blocks` (even, default S=12 -> 924 splits)
    contiguous equal-length blocks. Uses exact sufficient-statistic block sums
    (sum and sum-of-squares) so all C(S, S/2) splits are evaluated without
    approximation in milliseconds.

    Parameters
    ----------
    returns_matrix : np.ndarray
        2D array of shape (T, N_strategies) containing per-bar returns.
    n_blocks : int
        Even number of blocks S (default 12 => C(12, 6) = 924 splits).
    bars_per_year : int
        Annualization factor for reporting IS/OOS winner Sharpe ratios.

    Returns
    -------
    CSCVResult
        PBO, full logit distribution, relative ranks omega_c, and IS/OOS winner Sharpes.
    """
    m = np.asarray(returns_matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError("returns_matrix must be 2D with shape (T, N_strategies).")
    t_total, n_strats = m.shape
    if n_blocks % 2 != 0 or n_blocks < 4:
        raise ValueError("n_blocks must be an even integer >= 4.")
    if n_strats < 2:
        raise ValueError("returns_matrix must contain at least 2 strategies.")

    block_len = t_total // n_blocks
    if block_len < 5:
        raise ValueError(f"Too few observations ({t_total}) for {n_blocks} blocks.")

    t_eff = block_len * n_blocks
    m_trim = m[:t_eff, :]
    blocks = m_trim.reshape(n_blocks, block_len, n_strats)

    # Exact sufficient statistics per block
    block_sum = blocks.sum(axis=1)  # (S, N)
    block_sumsq = np.square(blocks).sum(axis=1)  # (S, N)
    total_sum = block_sum.sum(axis=0)  # (N,)
    total_sumsq = block_sumsq.sum(axis=0)  # (N,)

    half = n_blocks // 2
    n_is = half * block_len
    n_oos = t_eff - n_is
    ann = np.sqrt(float(bars_per_year))

    combos = list(combinations(range(n_blocks), half))
    n_splits = len(combos)

    logits = np.empty(n_splits, dtype=np.float64)
    omegas = np.empty(n_splits, dtype=np.float64)
    is_win_sr = np.empty(n_splits, dtype=np.float64)
    oos_win_sr = np.empty(n_splits, dtype=np.float64)

    for idx, train_idx in enumerate(combos):
        idx_arr = list(train_idx)
        s_is = block_sum[idx_arr].sum(axis=0)
        ss_is = block_sumsq[idx_arr].sum(axis=0)
        s_oos = total_sum - s_is
        ss_oos = total_sumsq - ss_is

        mean_is = s_is / n_is
        var_is = np.maximum((ss_is - n_is * mean_is**2) / max(n_is - 1, 1), 0.0)
        std_is = np.sqrt(var_is)
        sr_is = np.where(std_is > 1e-10, (mean_is / np.maximum(std_is, 1e-10)) * ann, 0.0)

        mean_oos = s_oos / n_oos
        var_oos = np.maximum((ss_oos - n_oos * mean_oos**2) / max(n_oos - 1, 1), 0.0)
        std_oos = np.sqrt(var_oos)
        sr_oos = np.where(std_oos > 1e-10, (mean_oos / np.maximum(std_oos, 1e-10)) * ann, 0.0)

        best_is = int(np.argmax(sr_is))
        # Relative OOS rank in (0, 1): rankdata returns 1..N (ascending)
        ranks_oos = rankdata(sr_oos, method="average")
        omega_c = float(ranks_oos[best_is] / (n_strats + 1.0))
        omega_c = float(np.clip(omega_c, 1e-6, 1.0 - 1e-6))

        omegas[idx] = omega_c
        logits[idx] = float(np.log(omega_c / (1.0 - omega_c)))
        is_win_sr[idx] = float(sr_is[best_is])
        oos_win_sr[idx] = float(sr_oos[best_is])

    pbo = float(np.mean(logits <= 0.0))
    prob_loss = float(np.mean(oos_win_sr < 0.0))
    gap_mean = float(np.mean(is_win_sr - oos_win_sr))

    return CSCVResult(
        pbo=pbo,
        logits=logits,
        omegas=omegas,
        is_winner_sharpes=is_win_sr,
        oos_winner_sharpes=oos_win_sr,
        mean_is_oos_gap=gap_mean,
        prob_oos_loss=prob_loss,
        n_splits=n_splits,
        n_blocks=n_blocks,
    )


# ---------------------------------------------------------------------------
# 3. CPCV (with Purging & Embargo) vs Walk-Forward Validation (WFV)
# ---------------------------------------------------------------------------


@dataclass
class CVComparisonResult:
    """Summary metrics for a cross-validation scheme (CPCV or WFV)."""

    method: str
    pbo: float
    mean_is_winner_sharpe: float
    mean_oos_winner_sharpe: float
    mean_is_oos_gap: float
    std_oos_winner_sharpe: float
    prob_oos_loss: float
    n_splits: int
    logits: np.ndarray


def compute_cpcv_purged(
    returns_matrix: np.ndarray,
    n_blocks: int = 12,
    n_test_blocks: int = 6,
    purge_bars: int = 5,
    embargo_bars: int = 5,
    bars_per_year: int = 1512,
) -> CVComparisonResult:
    """Compute Combinatorial Purged Cross-Validation (CPCV) with purging and embargo.

    For every combinatorial split selecting `n_test_blocks` out of `n_blocks`,
    any training observation within `purge_bars` before a test block start or
    within `embargo_bars` after a test block end is strictly excluded from the
    training set before ranking strategies.
    """
    m = np.asarray(returns_matrix, dtype=np.float64)
    t_total, n_strats = m.shape
    block_len = t_total // n_blocks
    t_eff = block_len * n_blocks
    m_trim = m[:t_eff, :]
    ann = np.sqrt(float(bars_per_year))

    # Precompute block boundaries and prefix sums for O(1) slice statistics
    prefix_sum = np.vstack([np.zeros((1, n_strats)), np.cumsum(m_trim, axis=0)])
    prefix_sumsq = np.vstack([np.zeros((1, n_strats)), np.cumsum(np.square(m_trim), axis=0)])

    combos = list(combinations(range(n_blocks), n_test_blocks))
    n_splits = len(combos)

    logits = np.empty(n_splits, dtype=np.float64)
    is_win_sr = np.empty(n_splits, dtype=np.float64)
    oos_win_sr = np.empty(n_splits, dtype=np.float64)

    for idx, test_blocks in enumerate(combos):
        test_set = set(test_blocks)
        s_oos = np.zeros(n_strats, dtype=np.float64)
        ss_oos = np.zeros(n_strats, dtype=np.float64)
        n_oos = 0

        s_is = np.zeros(n_strats, dtype=np.float64)
        ss_is = np.zeros(n_strats, dtype=np.float64)
        n_is = 0

        for b in range(n_blocks):
            b_start = b * block_len
            b_end = (b + 1) * block_len
            if b in test_set:
                s_oos += prefix_sum[b_end] - prefix_sum[b_start]
                ss_oos += prefix_sumsq[b_end] - prefix_sumsq[b_start]
                n_oos += b_end - b_start
            else:
                # Apply embargo after preceding test block, purge before following test block
                adj_start = b_start + (embargo_bars if (b - 1) in test_set else 0)
                adj_end = b_end - (purge_bars if (b + 1) in test_set else 0)
                if adj_end > adj_start:
                    s_is += prefix_sum[adj_end] - prefix_sum[adj_start]
                    ss_is += prefix_sumsq[adj_end] - prefix_sumsq[adj_start]
                    n_is += adj_end - adj_start

        mean_is = s_is / max(n_is, 1)
        var_is = np.maximum((ss_is - n_is * mean_is**2) / max(n_is - 1, 1), 0.0)
        std_is = np.sqrt(var_is)
        sr_is = np.where(std_is > 1e-10, (mean_is / np.maximum(std_is, 1e-10)) * ann, 0.0)

        mean_oos = s_oos / max(n_oos, 1)
        var_oos = np.maximum((ss_oos - n_oos * mean_oos**2) / max(n_oos - 1, 1), 0.0)
        std_oos = np.sqrt(var_oos)
        sr_oos = np.where(std_oos > 1e-10, (mean_oos / np.maximum(std_oos, 1e-10)) * ann, 0.0)

        best_is = int(np.argmax(sr_is))
        ranks_oos = rankdata(sr_oos, method="average")
        omega_c = float(np.clip(ranks_oos[best_is] / (n_strats + 1.0), 1e-6, 1.0 - 1e-6))

        logits[idx] = float(np.log(omega_c / (1.0 - omega_c)))
        is_win_sr[idx] = float(sr_is[best_is])
        oos_win_sr[idx] = float(sr_oos[best_is])

    return CVComparisonResult(
        method="CPCV (Purged+Embargoed)",
        pbo=float(np.mean(logits <= 0.0)),
        mean_is_winner_sharpe=float(np.mean(is_win_sr)),
        mean_oos_winner_sharpe=float(np.mean(oos_win_sr)),
        mean_is_oos_gap=float(np.mean(is_win_sr - oos_win_sr)),
        std_oos_winner_sharpe=float(np.std(oos_win_sr, ddof=1)) if n_splits > 1 else 0.0,
        prob_oos_loss=float(np.mean(oos_win_sr < 0.0)),
        n_splits=n_splits,
        logits=logits,
    )


def compute_walk_forward_validation(
    returns_matrix: np.ndarray,
    n_splits: int = 6,
    train_fraction: float = 0.40,
    bars_per_year: int = 1512,
) -> CVComparisonResult:
    """Compute rolling Walk-Forward Validation (WFV) on the strategy matrix.

    Steps chronologically across the timeline using rolling training windows
    followed immediately by non-overlapping OOS test windows.
    """
    m = np.asarray(returns_matrix, dtype=np.float64)
    t_total, n_strats = m.shape
    ann = np.sqrt(float(bars_per_year))

    train_len = int(t_total * train_fraction)
    remaining = t_total - train_len
    test_len = max(30, remaining // n_splits)

    logits_list: list[float] = []
    is_win_list: list[float] = []
    oos_win_list: list[float] = []

    for fold in range(n_splits):
        tr_start = fold * test_len
        tr_end = tr_start + train_len
        te_start = tr_end
        te_end = min(t_total, te_start + test_len)
        if te_end - te_start < 20 or tr_end > t_total:
            break

        m_tr = m[tr_start:tr_end, :]
        m_te = m[te_start:te_end, :]

        std_tr = np.std(m_tr, axis=0, ddof=1)
        sr_tr = np.where(std_tr > 1e-10, np.mean(m_tr, axis=0) / np.maximum(std_tr, 1e-10) * ann, 0.0)
        std_te = np.std(m_te, axis=0, ddof=1)
        sr_te = np.where(std_te > 1e-10, np.mean(m_te, axis=0) / np.maximum(std_te, 1e-10) * ann, 0.0)

        best_is = int(np.argmax(sr_tr))
        ranks_oos = rankdata(sr_te, method="average")
        omega_c = float(np.clip(ranks_oos[best_is] / (n_strats + 1.0), 1e-6, 1.0 - 1e-6))

        logits_list.append(float(np.log(omega_c / (1.0 - omega_c))))
        is_win_list.append(float(sr_tr[best_is]))
        oos_win_list.append(float(sr_te[best_is]))

    logits = np.asarray(logits_list, dtype=np.float64)
    is_arr = np.asarray(is_win_list, dtype=np.float64)
    oos_arr = np.asarray(oos_win_list, dtype=np.float64)

    return CVComparisonResult(
        method="Walk-Forward (WFV)",
        pbo=float(np.mean(logits <= 0.0)) if len(logits) > 0 else 0.0,
        mean_is_winner_sharpe=float(np.mean(is_arr)) if len(is_arr) > 0 else 0.0,
        mean_oos_winner_sharpe=float(np.mean(oos_arr)) if len(oos_arr) > 0 else 0.0,
        mean_is_oos_gap=float(np.mean(is_arr - oos_arr)) if len(is_arr) > 0 else 0.0,
        std_oos_winner_sharpe=float(np.std(oos_arr, ddof=1)) if len(oos_arr) > 1 else 0.0,
        prob_oos_loss=float(np.mean(oos_arr < 0.0)) if len(oos_arr) > 0 else 0.0,
        n_splits=len(logits),
        logits=logits,
    )
