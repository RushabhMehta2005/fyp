"""Type B: 15 IS grid-mined technical strategies + 5 microstructure-illusion limit scalpers.

Grid-mining searches 300+ parameter combinations strictly on the In-Sample (IS)
window and retains the top 15 distinct strategies by naive IS Sharpe. This
produces genuine data-snooping overfitting without any lookahead leakage.
The 5 limit scalpers exploit naive fill/spread assumptions (100% passive fill
with zero adverse selection), collapsing under realistic LOB simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.synthetic_lob import strip_internal_columns
from src.strategies.base import (
    ORDER_LIMIT,
    ORDER_MARKET,
    BaseStrategy,
    StrategyIntents,
    causal_ema,
    causal_rsi,
    causal_sma,
    causal_std,
)


@dataclass(frozen=True)
class GridCandidateSpec:
    """Parameter specification for an IS grid-mined technical strategy."""

    family: str
    p1: int
    p2: int
    p3: float
    p4: float
    polarity: int  # +1 trend/breakout, -1 contrarian/reversion
    hold_bars: int = 1


def _compute_candidate_position(close: np.ndarray, vol: np.ndarray, spec: GridCandidateSpec) -> np.ndarray:
    """Compute strictly causal position array for a grid-search candidate."""
    n = len(close)
    raw = np.zeros(n, dtype=np.float64)

    if spec.family == "ema_rsi":
        ema_f = causal_ema(close, spec.p1)
        ema_s = causal_ema(close, spec.p2)
        rsi = causal_rsi(close, max(3, int(spec.p3)))
        ob = spec.p4
        os_lvl = 100.0 - ob
        trend_sig = np.where(ema_f > ema_s, 1.0, -1.0)
        # Entry/filter combining EMA crossover and RSI extremes
        long_cond = (trend_sig > 0) & (rsi < ob)
        short_cond = (trend_sig < 0) & (rsi > os_lvl)
        raw = np.where(long_cond, 1.0, np.where(short_cond, -1.0, 0.0)) * spec.polarity

    elif spec.family == "bb_mom":
        sma = causal_sma(close, spec.p1)
        sd = causal_std(close, spec.p1, fallback=1e-4)
        z = (close - sma) / np.maximum(sd, 1e-8)
        lag = max(1, spec.p2)
        mom = np.zeros(n, dtype=np.float64)
        mom[lag:] = close[lag:] / np.maximum(close[:-lag], 1e-8) - 1.0
        entry_z = spec.p3
        mom_thresh = spec.p4
        long_cond = (z > entry_z) & (mom > mom_thresh)
        short_cond = (z < -entry_z) & (mom < -mom_thresh)
        # Hold state until opposite signal or neutral cross
        pos = np.zeros(n, dtype=np.float64)
        curr = 0.0
        for t in range(n):
            if long_cond[t]:
                curr = 1.0 * spec.polarity
            elif short_cond[t]:
                curr = -1.0 * spec.polarity
            elif abs(z[t]) < 0.25 * entry_z:
                curr = 0.0
            pos[t] = curr
        raw = pos

    else:  # "osc_regime": multi-horizon return z-score + vol-regime flip
        k_fast = max(1, spec.p1)
        k_med = max(k_fast + 1, spec.p2)
        r_fast = np.zeros(n, dtype=np.float64)
        r_med = np.zeros(n, dtype=np.float64)
        r_fast[k_fast:] = np.log(np.maximum(close[k_fast:], 1e-8) / np.maximum(close[:-k_fast], 1e-8))
        r_med[k_med:] = np.log(np.maximum(close[k_med:], 1e-8) / np.maximum(close[:-k_med], 1e-8))
        z_fast = r_fast / np.maximum(vol * np.sqrt(k_fast), 1e-6)
        z_med = r_med / np.maximum(vol * np.sqrt(k_med), 1e-6)
        z_thresh = spec.p3
        med_thresh = spec.p4
        long_cond = (z_fast > z_thresh) & (z_med > med_thresh)
        short_cond = (z_fast < -z_thresh) & (z_med < -med_thresh)
        raw = np.where(long_cond, 1.0, np.where(short_cond, -1.0, 0.0)) * spec.polarity

    # Optional short holding period smoothing
    if spec.hold_bars > 1:
        held = np.zeros(n, dtype=np.float64)
        curr = 0.0
        rem = 0
        for t in range(n):
            if raw[t] != 0.0 and (rem <= 0 or raw[t] != curr):
                curr = raw[t]
                rem = spec.hold_bars
            elif rem > 0:
                rem -= 1
                if rem == 0:
                    curr = 0.0
            held[t] = curr
        raw = held

    # Warmup zeroing
    warmup = min(max(spec.p1, spec.p2, 10), n // 5)
    raw[:warmup] = 0.0
    return raw


def _enumerate_grid_candidates() -> list[GridCandidateSpec]:
    """Generate 300+ diverse technical indicator parameter combinations."""
    specs: list[GridCandidateSpec] = []

    # Family 1: Short-horizon noisy EMA + RSI combos
    for fast in (2, 3, 4, 6):
        for slow in (5, 8, 12, 16):
            if fast >= slow:
                continue
            for rsi_p in (3, 5, 8):
                for ob in (58.0, 68.0):
                    for pol in (1, -1):
                        specs.append(
                            GridCandidateSpec("ema_rsi", fast, slow, float(rsi_p), ob, pol, hold_bars=1)
                        )

    # Family 2: Short-horizon Bollinger Z + Momentum (4 * 3 * 3 * 2 * 2 = 144 combos)
    for bb_w in (4, 7, 11, 16):
        for lag in (1, 2, 4):
            for ez in (0.5, 1.0, 1.6):
                for mt in (0.0, 0.0015):
                    for pol in (1, -1):
                        specs.append(
                            GridCandidateSpec("bb_mom", bb_w, lag, ez, mt, pol, hold_bars=1)
                        )

    # Family 3: Short-horizon Oscillator / Multi-lag return filter (3 * 3 * 3 * 2 * 2 = 108 combos)
    for kf in (1, 2, 3):
        for km in (4, 7, 12):
            for zt in (0.4, 0.9, 1.5):
                for mt in (-0.3, 0.35):
                    for pol in (1, -1):
                        specs.append(
                            GridCandidateSpec("osc_regime", kf, km, zt, mt, pol, hold_bars=2)
                        )

    return specs


class GridMinedOverfitStrategy(BaseStrategy):
    """Fixed-parameter technical strategy selected by IS naive Sharpe grid search."""

    def __init__(
        self,
        idx: int,
        spec: GridCandidateSpec,
        is_sharpe_naive: float,
        n_trials_searched: int,
        trial_per_bar_sr_var: float,
    ) -> None:
        super().__init__(
            name=f"TypeB_Grid_{idx:02d}",
            archetype="Type B",
            subtype=f"grid_{spec.family}",
            n_trials_searched=n_trials_searched,
        )
        self.spec = spec
        self.is_sharpe_naive = float(is_sharpe_naive)
        self.trial_per_bar_sr_var = float(trial_per_bar_sr_var)

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        close = df["close"].to_numpy(dtype=np.float64)
        vol = df["volatility"].to_numpy(dtype=np.float64)
        pos = _compute_candidate_position(close, vol, self.spec)
        n = len(close)
        return StrategyIntents(
            target_position=pos,
            order_type=np.full(n, ORDER_MARKET, dtype=np.int8),
            limit_offset_bps=np.zeros(n, dtype=np.float64),
        )


class MicrostructureIllusionScalper(BaseStrategy):
    """High-turnover passive limit scalper that appears profitable only on naive engines.

    Places passive limit orders at the bid/ask whenever short-horizon micro-returns
    deviate, capturing illusory bid-ask spread under naive 100%-fill zero-toxicity
    backtesting while suffering severe adverse selection, missed favorable fills,
    latency sniping, and market impact under realistic LOB simulation.
    """

    def __init__(
        self,
        idx: int,
        lookback: int,
        z_threshold: float,
        spread_capture_mult: float,
        n_trials_searched: int = 25,
    ) -> None:
        super().__init__(
            name=f"TypeB_Scalper_{idx:02d}",
            archetype="Type B",
            subtype="microstructure_scalper",
            n_trials_searched=n_trials_searched,
        )
        self.lookback = lookback
        self.z_threshold = z_threshold
        self.spread_capture_mult = spread_capture_mult

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        close = df["close"].to_numpy(dtype=np.float64)
        vol = df["volatility"].to_numpy(dtype=np.float64)
        spread_bps = df["spread_bps"].to_numpy(dtype=np.float64)
        n = len(close)

        k = self.lookback
        ret_k = np.zeros(n, dtype=np.float64)
        ret_k[k:] = np.log(np.maximum(close[k:], 1e-8) / np.maximum(close[:-k], 1e-8))
        z = ret_k / np.maximum(vol * np.sqrt(k), 1e-6)

        # Contrarian passive market-making / micro-scalping intent
        pos = np.where(z < -self.z_threshold, 1.0, np.where(z > self.z_threshold, -1.0, 0.0))
        pos[: max(k + 2, 5)] = 0.0

        otype = np.full(n, ORDER_LIMIT, dtype=np.int8)
        offset = self.spread_capture_mult * 0.5 * spread_bps
        return StrategyIntents(target_position=pos, order_type=otype, limit_offset_bps=offset)


def build_type_b_strategies(
    df: pd.DataFrame,
    is_end: int,
    bars_per_year: int,
    n_grid_selected: int = 15,
    n_scalpers: int = 5,
) -> tuple[list[BaseStrategy], dict[str, float]]:
    """Mine 300+ parameter combos strictly on IS and pair with 5 limit scalpers.

    Parameters
    ----------
    df : pd.DataFrame
        Full market dataset (ONLY df.iloc[:is_end] is used for grid selection!).
    is_end : int
        Exclusive end index of the In-Sample window.
    bars_per_year : int
        Annualization factor for IS Sharpe ranking.
    n_grid_selected : int
        Number of top diverse IS grid-mined strategies to retain (default 15).
    n_scalpers : int
        Number of microstructure-illusion passive limit scalpers (default 5).

    Returns
    -------
    strategies : list[BaseStrategy]
        20 Type B strategies (15 grid-mined + 5 scalpers).
    meta : dict[str, float]
        Grid search metadata (n_candidates, max_is_sharpe, mean_selected_is_sharpe).
    """
    is_df = strip_internal_columns(df.iloc[:is_end])
    close_is = is_df["close"].to_numpy(dtype=np.float64)
    vol_is = is_df["volatility"].to_numpy(dtype=np.float64)
    simple_ret_is = np.zeros(len(close_is), dtype=np.float64)
    simple_ret_is[1:] = close_is[1:] / np.maximum(close_is[:-1], 1e-8) - 1.0

    candidates = _enumerate_grid_candidates()
    scored: list[tuple[float, GridCandidateSpec, np.ndarray]] = []
    ann = np.sqrt(float(bars_per_year))

    for spec in candidates:
        pos = _compute_candidate_position(close_is, vol_is, spec)
        # Strictly causal next-bar return: position decided at t earns ret[t+1]
        strat_ret = np.zeros(len(close_is), dtype=np.float64)
        strat_ret[1:] = pos[:-1] * simple_ret_is[1:]
        turnover = float(np.mean(np.abs(np.diff(pos))))
        std = float(np.std(strat_ret, ddof=1))
        if std < 1e-8 or turnover < 0.03:
            continue
        sr = float(np.mean(strat_ret) / std * ann)
        scored.append((sr, spec, strat_ret))

    scored.sort(key=lambda item: item[0], reverse=True)

    selected: list[tuple[float, GridCandidateSpec, np.ndarray]] = []
    for sr, spec, sret in scored:
        if len(selected) >= n_grid_selected:
            break
        # Diversity constraint so the 15 strategies are distinct overfit patterns
        too_similar = False
        for _, _, prev_ret in selected:
            corr = float(np.corrcoef(sret, prev_ret)[0, 1])
            if np.isfinite(corr) and abs(corr) > 0.85:
                too_similar = True
                break
        if not too_similar:
            selected.append((sr, spec, sret))

    # Fallback if diversity filter was too strict
    if len(selected) < n_grid_selected:
        used_specs = {s[1] for s in selected}
        for item in scored:
            if item[1] not in used_specs:
                selected.append(item)
                if len(selected) >= n_grid_selected:
                    break

    all_per_bar_srs = np.array([sr / ann for sr, _, _ in scored], dtype=np.float64)
    trial_pb_sr_var = float(np.var(all_per_bar_srs, ddof=1)) if len(all_per_bar_srs) > 1 else 1e-4

    strategies: list[BaseStrategy] = [
        GridMinedOverfitStrategy(
            idx=i + 1,
            spec=spec,
            is_sharpe_naive=sr,
            n_trials_searched=len(candidates),
            trial_per_bar_sr_var=trial_pb_sr_var,
        )
        for i, (sr, spec, _) in enumerate(selected)
    ]

    # 5 Microstructure-illusion passive limit scalpers
    scalper_configs = [
        (1, 0.70, 1.00),
        (1, 0.95, 1.00),
        (2, 0.80, 1.00),
        (2, 1.10, 0.95),
        (3, 0.90, 1.00),
    ]
    for i, (lb, zt, sm) in enumerate(scalper_configs[:n_scalpers]):
        strategies.append(
            MicrostructureIllusionScalper(
                idx=i + 1,
                lookback=lb,
                z_threshold=zt,
                spread_capture_mult=sm,
            )
        )

    meta = {
        "n_grid_candidates": float(len(candidates)),
        "top_grid_is_sharpe": float(selected[0][0]) if selected else 0.0,
        "mean_grid_is_sharpe": float(np.mean([s[0] for s in selected])) if selected else 0.0,
        "grid_trial_per_bar_sr_var": trial_pb_sr_var,
    }
    return strategies, meta
