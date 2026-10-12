"""Platform Overfitting Protection Score — Gated POPS v2 (in [0, 100]).

Composite benchmark metric balancing four complementary requirements of a
high-fidelity backtesting platform, safeguarded by a multiplicative Type C
signal-preservation gate:
  1. Type B Rejection (35%)     - Suppresses IS-mined & microstructure-illusion alpha
  2. Type A Suppression (20%)   - Prevents pure-noise strategies from appearing profitable
  3. Type C Preservation (25%)  - Preserves genuine low-turnover economic signal OOS
  4. IS-OOS Rank Fidelity (20%) - Maximizes Spearman rank correlation between IS & OOS Sharpe

Gated POPS v2 multiplies the weighted base score (POPS v1) by:
    gate_factor = 0.15 + 0.85 * clip(type_c_preservation / 100.0, 0, 1) ** 0.75
preventing degenerate "extreme-fee" simulators that destroy genuine alpha from
achieving high scores (Extreme-Fee drops < 20 while Full-Fidelity remains ~90+).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr


@dataclass
class POPSBreakdown:
    """Detailed component breakdown of Gated POPS v2 (with POPS v1 reference)."""

    pops_score: float  # Primary Gated POPS v2 score in [0, 100]
    pops_v1: float  # Legacy additive POPS v1 score in [0, 100]
    type_c_gate: float  # Multiplicative gate factor in [0.15, 1.00]
    type_b_rejection: float  # [0, 100]
    type_a_suppression: float  # [0, 100]
    type_c_preservation: float  # [0, 100]
    rank_correlation_score: float  # [0, 100]
    spearman_is_oos_rho: float  # Raw Spearman rho in [-1, 1]


def compute_pops_score(
    type_a_is: np.ndarray,
    type_a_oos: np.ndarray,
    type_b_is: np.ndarray,
    type_b_oos: np.ndarray,
    type_c_is: np.ndarray,
    type_c_oos: np.ndarray,
    naive_type_b_is_mean: float,
    naive_type_c_oos_mean: float,
) -> POPSBreakdown:
    """Compute Gated POPS v2 in [0, 100] along with POPS v1 and sub-scores.

    Parameters
    ----------
    type_a_is, type_a_oos : np.ndarray
        IS and OOS annualized Sharpe arrays for the Type A (random) strategies.
    type_b_is, type_b_oos : np.ndarray
        IS and OOS annualized Sharpe arrays for the Type B (overfit) strategies.
    type_c_is, type_c_oos : np.ndarray
        IS and OOS annualized Sharpe arrays for the Type C (robust) strategies.
    naive_type_b_is_mean : float
        Baseline mean IS Sharpe of Type B on the Vectorized Naive platform.
    naive_type_c_oos_mean : float
        Baseline mean OOS Sharpe of Type C on the Vectorized Naive platform.

    Returns
    -------
    POPSBreakdown
        Gated POPS v2 (0-100), additive POPS v1, gate factor, and all four sub-scores.
    """
    a_is = np.asarray(type_a_is, dtype=np.float64)
    a_oos = np.asarray(type_a_oos, dtype=np.float64)
    b_is = np.asarray(type_b_is, dtype=np.float64)
    b_oos = np.asarray(type_b_oos, dtype=np.float64)
    c_is = np.asarray(type_c_is, dtype=np.float64)
    c_oos = np.asarray(type_c_oos, dtype=np.float64)

    # 1. Type B Overfitting Rejection (weight 0.35)
    b_is_mean = float(np.mean(b_is))
    denom_b = max(abs(naive_type_b_is_mean) + 1.5, 1.0)
    b_inflation_cut = float(np.clip((naive_type_b_is_mean - b_is_mean) / denom_b, 0.0, 1.0))
    b_hurdle_reject = float(np.mean(b_is < 0.75))
    score_b = 0.50 * b_inflation_cut + 0.50 * b_hurdle_reject

    # 2. Type A Noise Suppression (weight 0.20)
    a_reject_rate = float(np.mean(a_is <= 0.25))
    a_upper_tail = float(np.percentile(a_is, 80)) if len(a_is) > 0 else 0.0
    a_tail_suppression = float(np.clip(1.0 - max(0.0, a_upper_tail) / 1.5, 0.0, 1.0))
    score_a = 0.55 * a_reject_rate + 0.45 * a_tail_suppression

    # 3. Type C Signal Preservation (weight 0.25)
    c_oos_mean = float(np.mean(c_oos))
    c_is_mean = float(np.mean(c_is))
    ref_c = max(naive_type_c_oos_mean, 0.30)
    c_oos_preserved = float(np.clip(c_oos_mean / ref_c, 0.0, 1.0))
    c_retention = (
        float(np.clip(c_oos_mean / max(c_is_mean, 0.20), 0.0, 1.0)) if c_is_mean > 0.0 else 0.0
    )
    c_positive_frac = float(np.mean(c_oos > 0.25))
    score_c = 0.45 * c_oos_preserved + 0.30 * c_retention + 0.25 * c_positive_frac
    type_c_pres_pct = 100.0 * score_c

    # 4. IS-OOS Cross-Strategy Rank Correlation (weight 0.20)
    all_is = np.concatenate([a_is, b_is, c_is])
    all_oos = np.concatenate([a_oos, b_oos, c_oos])
    rho_val = spearmanr(all_is, all_oos).statistic
    rho = float(rho_val) if np.isfinite(rho_val) else 0.0
    score_rank = float(np.clip((rho + 0.25) / 1.25, 0.0, 1.0))

    # Additive POPS v1 (legacy reference)
    pops_v1 = 100.0 * (
        0.35 * score_b
        + 0.20 * score_a
        + 0.25 * score_c
        + 0.20 * score_rank
    )

    # Multiplicative Type C preservation gate (POPS v2)
    raw_gate = float(np.clip(type_c_pres_pct / 100.0, 0.0, 1.0)) ** 0.75
    gate_factor = 0.15 + 0.85 * raw_gate
    pops_v2 = pops_v1 * gate_factor

    return POPSBreakdown(
        pops_score=float(np.clip(pops_v2, 0.0, 100.0)),
        pops_v1=float(np.clip(pops_v1, 0.0, 100.0)),
        type_c_gate=float(gate_factor),
        type_b_rejection=float(100.0 * score_b),
        type_a_suppression=float(100.0 * score_a),
        type_c_preservation=float(type_c_pres_pct),
        rank_correlation_score=float(100.0 * score_rank),
        spearman_is_oos_rho=rho,
    )
