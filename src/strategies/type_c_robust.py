"""Type C: 20 low-parameter, economically grounded robust strategies.

Three classic systematic families with fixed a priori parameters (zero IS
grid-mining), volatility targeting, and rebalance deadbands for low turnover:
  1. Volatility-Targeted Trend Following (7 strategies)
  2. Slow Time-Series Momentum (7 strategies)
  3. Latent-Signal / Fundamental Factor Strategies (6 strategies)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategies.base import (
    ORDER_MARKET,
    BaseStrategy,
    StrategyIntents,
    apply_deadband,
    causal_ema,
)


class VolTargetedTrendStrategy(BaseStrategy):
    """Low-turnover volatility-targeted dual-EMA trend follower."""

    def __init__(
        self,
        idx: int,
        fast_span: int,
        slow_span: int,
        target_ann_vol: float = 0.12,
        deadband: float = 0.10,
    ) -> None:
        super().__init__(
            name=f"TypeC_VolTrend_{idx:02d}",
            archetype="Type C",
            subtype="vol_trend",
            n_trials_searched=1,
        )
        self.fast_span = fast_span
        self.slow_span = slow_span
        self.target_ann_vol = target_ann_vol
        self.deadband = deadband

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        close = df["close"].to_numpy(dtype=np.float64)
        vol = df["volatility"].to_numpy(dtype=np.float64)
        bars_per_year = float(df.attrs.get("bars_per_year", 1512))
        n = len(close)

        ema_f = causal_ema(close, self.fast_span)
        ema_s = causal_ema(close, self.slow_span)
        norm_spread = (ema_f - ema_s) / np.maximum(close * vol * np.sqrt(self.slow_span * 0.5), 1e-6)
        signal = np.tanh(1.6 * norm_spread)

        target_bar_vol = self.target_ann_vol / np.sqrt(bars_per_year)
        vol_scalar = np.clip(target_bar_vol / np.maximum(vol, 1e-5), 0.25, 1.0)
        raw_pos = np.clip(signal * vol_scalar, -1.0, 1.0)
        raw_pos[: min(self.slow_span // 2, n // 10)] = 0.0
        pos = apply_deadband(causal_ema(raw_pos, span=5), deadband=self.deadband)

        return StrategyIntents(
            target_position=pos,
            order_type=np.full(n, ORDER_MARKET, dtype=np.int8),
            limit_offset_bps=np.zeros(n, dtype=np.float64),
        )


class SlowMomentumStrategy(BaseStrategy):
    """Low-turnover vol-scaled time-series momentum strategy."""

    def __init__(
        self,
        idx: int,
        lookback: int,
        smooth_span: int = 8,
        target_ann_vol: float = 0.12,
        deadband: float = 0.10,
    ) -> None:
        super().__init__(
            name=f"TypeC_SlowMom_{idx:02d}",
            archetype="Type C",
            subtype="slow_momentum",
            n_trials_searched=1,
        )
        self.lookback = lookback
        self.smooth_span = smooth_span
        self.target_ann_vol = target_ann_vol
        self.deadband = deadband

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        close = df["close"].to_numpy(dtype=np.float64)
        vol = df["volatility"].to_numpy(dtype=np.float64)
        bars_per_year = float(df.attrs.get("bars_per_year", 1512))
        n = len(close)

        lb = self.lookback
        log_ret_lb = np.zeros(n, dtype=np.float64)
        log_ret_lb[lb:] = np.log(np.maximum(close[lb:], 1e-8) / np.maximum(close[:-lb], 1e-8))
        t_stat = log_ret_lb / np.maximum(vol * np.sqrt(lb), 1e-6)
        signal = np.tanh(1.25 * t_stat)

        target_bar_vol = self.target_ann_vol / np.sqrt(bars_per_year)
        vol_scalar = np.clip(target_bar_vol / np.maximum(vol, 1e-5), 0.25, 1.0)
        raw_pos = np.clip(signal * vol_scalar, -1.0, 1.0)
        raw_pos[: min(lb, n // 8)] = 0.0
        pos = apply_deadband(causal_ema(raw_pos, span=self.smooth_span), deadband=self.deadband)

        return StrategyIntents(
            target_position=pos,
            order_type=np.full(n, ORDER_MARKET, dtype=np.int8),
            limit_offset_bps=np.zeros(n, dtype=np.float64),
        )


class LatentSignalRobustStrategy(BaseStrategy):
    """Low-turnover latent fundamental / multi-horizon risk-premium strategy.

    Uses the weak causal latent_alpha signal on synthetic L1 data (blended with
    slow trend for stability), and a vol-targeted slow risk-parity trend anchor
    on real market series where no synthetic latent factor exists.
    """

    def __init__(
        self,
        idx: int,
        smooth_span: int,
        trend_span: int,
        latent_weight: float,
        deadband: float = 0.10,
    ) -> None:
        super().__init__(
            name=f"TypeC_Latent_{idx:02d}",
            archetype="Type C",
            subtype="latent_reversion",
            n_trials_searched=1,
        )
        self.smooth_span = smooth_span
        self.trend_span = trend_span
        self.latent_weight = latent_weight
        self.deadband = deadband

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        close = df["close"].to_numpy(dtype=np.float64)
        vol = df["volatility"].to_numpy(dtype=np.float64)
        bars_per_year = float(df.attrs.get("bars_per_year", 1512))
        has_latent = bool(df.attrs.get("has_latent_alpha", False))
        n = len(close)

        ema_f = causal_ema(close, max(10, self.trend_span // 3))
        ema_s = causal_ema(close, self.trend_span)
        trend_sig = np.tanh(
            1.5 * (ema_f - ema_s) / np.maximum(close * vol * np.sqrt(self.trend_span * 0.5), 1e-6)
        )

        if has_latent and "latent_alpha" in df.columns:
            lat = causal_ema(df["latent_alpha"].to_numpy(dtype=np.float64), span=self.smooth_span)
            lat_sig = np.tanh(0.95 * lat)
            combined = self.latent_weight * lat_sig + (1.0 - self.latent_weight) * trend_sig
        else:
            # Real market fallback: vol-targeted long-horizon risk-premium + slow trend
            # (economically grounded long-bias carry/equity/crypto premium dampened in downtrends)
            long_ema = causal_ema(close, self.trend_span)
            above_trend = np.tanh(
                1.2 * (close - long_ema) / np.maximum(close * vol * np.sqrt(self.trend_span * 0.4), 1e-6)
            )
            combined = np.clip(0.45 + 0.55 * above_trend, -0.5, 1.0)

        target_bar_vol = 0.12 / np.sqrt(bars_per_year)
        vol_scalar = np.clip(target_bar_vol / np.maximum(vol, 1e-5), 0.30, 1.0)
        raw_pos = np.clip(combined * vol_scalar, -1.0, 1.0)
        raw_pos[: min(20, n // 15)] = 0.0
        pos = apply_deadband(causal_ema(raw_pos, span=max(3, self.smooth_span)), deadband=self.deadband)

        return StrategyIntents(
            target_position=pos,
            order_type=np.full(n, ORDER_MARKET, dtype=np.int8),
            limit_offset_bps=np.zeros(n, dtype=np.float64),
        )


def build_type_c_strategies() -> list[BaseStrategy]:
    """Create 20 fixed-parameter, low-turnover economically grounded strategies."""
    strategies: list[BaseStrategy] = []

    # 7 Vol-Targeted Trend strategies
    trend_pairs = [
        (10, 36),
        (12, 44),
        (15, 55),
        (18, 66),
        (22, 80),
        (26, 95),
        (14, 60),
    ]
    for i, (f, s) in enumerate(trend_pairs, start=1):
        strategies.append(VolTargetedTrendStrategy(idx=i, fast_span=f, slow_span=s))

    # 7 Slow Time-Series Momentum strategies
    mom_lookbacks = [22, 30, 40, 52, 65, 80, 100]
    for i, lb in enumerate(mom_lookbacks, start=1):
        strategies.append(SlowMomentumStrategy(idx=i, lookback=lb))

    # 6 Latent-Signal / Fundamental Factor strategies
    latent_specs = [
        (3, 50, 0.75),
        (5, 60, 0.70),
        (7, 70, 0.65),
        (10, 80, 0.60),
        (13, 95, 0.55),
        (16, 110, 0.50),
    ]
    for i, (sm, ts, lw) in enumerate(latent_specs, start=1):
        strategies.append(
            LatentSignalRobustStrategy(idx=i, smooth_span=sm, trend_span=ts, latent_weight=lw)
        )

    return strategies
