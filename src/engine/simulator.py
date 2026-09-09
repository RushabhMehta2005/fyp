"""Event-driven microstructure-aware backtest simulator with 4 independent toggles.

Supports all 2^4 = 16 combinations of:
  - A: Adverse Selection (toxic order-flow correlation)
  - F: Fill Probability (queue-position / asymmetric fill & L1 spread crossing)
  - L: Latency Injection (log-normal execution delay & stale-quote drift)
  - M: Market Impact (square-root temporary + permanent impact)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import GLOBAL_SEED, SIM_CFG, SimulatorConfig
from src.engine.fidelity_models import (
    FidelityFlags,
    compute_adverse_selection_cost_frac,
    compute_fill_probability,
    compute_latency_delay,
    compute_latency_slippage_frac,
    compute_market_impact_frac,
)
from src.strategies.base import ORDER_LIMIT, StrategyIntents


@dataclass
class SimulationResult:
    """Standardized output returned by every simulator and platform adapter."""

    returns: np.ndarray  # Per-bar simple net strategy returns (length N)
    equity_curve: np.ndarray  # Cumulative equity curve starting at 1.0 (length N)
    positions: np.ndarray  # Executed end-of-bar portfolio positions (length N)
    turnover: np.ndarray  # Per-bar |executed_dq| (length N)
    total_cost_bps: float  # Average execution cost paid per unit turnover (bps)
    fill_rate: float  # Realized fill fraction on submitted orders
    runtime_ms: float  # Wall-clock execution time in milliseconds
    platform_name: str = "Simulator"


def run_event_driven_simulation(
    df: pd.DataFrame,
    intents: StrategyIntents,
    flags: FidelityFlags,
    cfg: SimulatorConfig = SIM_CFG,
    seed: int = GLOBAL_SEED,
    platform_name: str = "EventDriven",
) -> SimulationResult:
    """Execute a strictly causal bar-by-bar event-driven backtest.

    Execution convention (zero lookahead):
      - At bar t close, strategy outputs causal target_position[t] using data <= t.
      - Under Latency L, the intent submitted at bar t arrives after bar_delay[t]
        bars (so effective decision executed at bar t is the most recently arrived
        intent from bar <= t - delay).
      - Executed position pos[t] is held over the interval (t -> t+1), earning
        simple market return r_mkt[t+1] = close[t+1] / close[t] - 1.
      - Execution frictions (spread, adverse selection A, queue fill F,
        latency slippage L, temporary & permanent impact M, commission) are
        deducted at the execution bar t.
    """
    import time

    t0 = time.perf_counter()
    n = len(df)
    rng = np.random.default_rng(seed)

    close = df["close"].to_numpy(dtype=np.float64)
    spread_bps = df["spread_bps"].to_numpy(dtype=np.float64)
    spread_frac = spread_bps / 10_000.0
    bid_depth = df["bid_depth"].to_numpy(dtype=np.float64)
    ask_depth = df["ask_depth"].to_numpy(dtype=np.float64)
    volume = df["volume"].to_numpy(dtype=np.float64)
    sigma = df["volatility"].to_numpy(dtype=np.float64)
    informed_flow = (
        df["informed_flow"].to_numpy(dtype=np.float64)
        if "informed_flow" in df.columns
        else np.zeros(n, dtype=np.float64)
    )
    toxicity_mult = (
        df["toxicity_mult"].to_numpy(dtype=np.float64)
        if "toxicity_mult" in df.columns
        else np.ones(n, dtype=np.float64)
    )

    mkt_ret = np.zeros(n, dtype=np.float64)
    mkt_ret[1:] = close[1:] / np.maximum(close[:-1], 1e-8) - 1.0

    # Institutional reference AUM calibrated realistically to asset median bar volume
    # so both synthetic L1 and liquid real tickers (SPY/BTC) experience ~1.5-2.5% ADV participation
    dollar_vol = np.maximum(volume * close, 1.0)
    median_dvol = float(np.median(dollar_vol))
    ref_aum = float(np.clip(0.025 * median_dvol, cfg.initial_capital, 2.5e8))

    target_pos = intents.target_position
    order_type = intents.order_type
    limit_offset_frac = intents.limit_offset_bps / 10_000.0

    # Pre-sample latency delays and uniform fill draws deterministically
    if flags.latency_injection:
        bar_delay, frac_delay = compute_latency_delay(n, rng, cfg)
    else:
        bar_delay = np.zeros(n, dtype=np.int64)
        frac_delay = np.zeros(n, dtype=np.float64)
    u_fill = rng.random(n)

    # Queue of arrived intents (maps execution bar -> latest arrived source bar)
    if flags.latency_injection:
        arrived_src = np.full(n, -1, dtype=np.int64)
        for src_t in range(n):
            exec_t = src_t + int(bar_delay[src_t])
            if exec_t < n and src_t > arrived_src[exec_t]:
                arrived_src[exec_t] = src_t
        # Carry forward latest arrived intent if a bar had no new arrival
        last_src = -1
        for t in range(n):
            if arrived_src[t] > last_src:
                last_src = arrived_src[t]
            else:
                arrived_src[t] = last_src
    else:
        arrived_src = np.arange(n, dtype=np.int64)

    positions = np.zeros(n, dtype=np.float64)
    strat_returns = np.zeros(n, dtype=np.float64)
    turnover = np.zeros(n, dtype=np.float64)

    curr_pos = 0.0
    perm_impact_state = 0.0  # Decaying permanent impact drift from recent trades
    total_cost_notional = 0.0
    total_turnover = 0.0
    submitted_orders = 0
    filled_orders = 0.0

    # Commission applies whenever any realistic execution module is active
    comm_frac = (cfg.commission_bps / 10_000.0) if flags.n_enabled > 0 else 0.0

    for t in range(n):
        # 1. Realize mark-to-market return from holding curr_pos across bar (t-1 -> t)
        if t > 0:
            bar_pnl = curr_pos * mkt_ret[t]
        else:
            bar_pnl = 0.0

        # Decay permanent price impact state (reverts partially over ~4 bars)
        perm_impact_state *= 0.75

        # 2. Check arrived order intent at bar t
        src = int(arrived_src[t])
        if src < 0:
            desired_pos = curr_pos
            is_limit = False
            lim_off = 0.0
        else:
            desired_pos = float(target_pos[src])
            is_limit = bool(order_type[src] == ORDER_LIMIT)
            lim_off = float(limit_offset_frac[src])

        dq = desired_pos - curr_pos
        abs_dq = abs(dq)
        exec_cost = 0.0

        if abs_dq > 1e-6:
            submitted_orders += 1
            order_notional = abs_dq * ref_aum
            order_shares = order_notional / max(close[t], 1e-8)
            top_depth = bid_depth[t] if dq > 0.0 else ask_depth[t]
            next_r = mkt_ret[t + 1] if t + 1 < n else 0.0

            # --- Fill Probability (F) ---
            if flags.fill_probability:
                p_fill, book_walk_frac = compute_fill_probability(
                    dq=dq,
                    is_limit=is_limit,
                    order_shares=order_shares,
                    top_depth=top_depth,
                    bar_volume=volume[t],
                    next_ret=next_r,
                    cfg=cfg,
                )
                is_filled = bool(u_fill[t] < p_fill)
                if not is_filled:
                    dq_exec = 0.0
                else:
                    # Partial fill cap if passive order exceeds L1 depth
                    if is_limit:
                        fill_frac = min(1.0, top_depth / max(order_shares, 1e-8))
                        fill_frac = max(0.35, fill_frac)
                    else:
                        fill_frac = 1.0
                    dq_exec = dq * fill_frac
                    filled_orders += fill_frac
            else:
                book_walk_frac = 0.0
                dq_exec = dq
                filled_orders += 1.0

            abs_exec = abs(dq_exec)
            if abs_exec > 1e-8:
                # Base spread / naive passive rebate mechanics:
                # - Under Naive (all False): market pays 0 spread; passive limit earns +lim_off!
                # - Under Fill Probability (F): market pays half-spread + book_walk; passive limit
                #   earns reduced passive rebate (no free lunch on adverse fills).
                if is_limit:
                    if flags.adverse_selection or flags.fill_probability or flags.latency_injection:
                        # Passive quote earns at most a modest fraction of half-spread only if non-toxic
                        passive_rebate = 0.25 * lim_off if not flags.adverse_selection else 0.0
                    else:
                        # Naive optimistic assumption: 100% passive spread capture!
                        passive_rebate = lim_off
                    base_spread_cost = -passive_rebate
                else:
                    # Market order crosses half-spread when F is active (and A adds toxic spread)
                    base_spread_cost = (0.50 * spread_frac[t] + book_walk_frac) if flags.fill_probability else 0.0

                # --- Latency Injection (L) ---
                lat_cost = (
                    compute_latency_slippage_frac(
                        frac_delay=float(frac_delay[src if src >= 0 else t]),
                        spread_frac=float(spread_frac[t]),
                        sigma=float(sigma[t]),
                        is_limit=is_limit,
                    )
                    if flags.latency_injection
                    else 0.0
                )

                # --- Adverse Selection (A) ---
                as_cost = (
                    compute_adverse_selection_cost_frac(
                        dq=dq_exec,
                        is_limit=is_limit,
                        informed_flow=float(informed_flow[t]),
                        toxicity_mult=float(toxicity_mult[t]),
                        spread_frac=float(spread_frac[t]),
                        sigma=float(sigma[t]),
                        cfg=cfg,
                    )
                    if flags.adverse_selection
                    else 0.0
                )

                # --- Market Impact (M) ---
                if flags.market_impact:
                    temp_imp, perm_imp_signed = compute_market_impact_frac(
                        dq=dq_exec,
                        order_dollar_notional=abs_exec * ref_aum,
                        bar_dollar_volume=float(dollar_vol[t]),
                        sigma=float(sigma[t]),
                        cfg=cfg,
                    )
                    # Add self-impact from recent permanent price displacement
                    sign_exec = 1.0 if dq_exec > 0.0 else -1.0
                    perm_cost = abs(perm_imp_signed) + max(0.0, sign_exec * perm_impact_state)
                    perm_impact_state += perm_imp_signed
                    imp_cost = temp_imp + perm_cost
                else:
                    imp_cost = 0.0

                unit_cost_frac = base_spread_cost + lat_cost + as_cost + imp_cost + comm_frac
                exec_cost = abs_exec * unit_cost_frac

                curr_pos += dq_exec
                turnover[t] = abs_exec
                total_turnover += abs_exec
                total_cost_notional += exec_cost

        positions[t] = curr_pos
        strat_returns[t] = bar_pnl - exec_cost

    # Guard against extreme bankruptcy blowup on heavily overfit/cost-crushed strategies
    clipped_ret = np.clip(strat_returns, -0.95, 5.0)
    equity_curve = np.cumprod(1.0 + clipped_ret)
    avg_cost_bps = (total_cost_notional / max(total_turnover, 1e-8)) * 10_000.0
    fill_rate = filled_orders / max(submitted_orders, 1)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return SimulationResult(
        returns=strat_returns,
        equity_curve=equity_curve,
        positions=positions,
        turnover=turnover,
        total_cost_bps=float(avg_cost_bps),
        fill_rate=float(fill_rate),
        runtime_ms=float(runtime_ms),
        platform_name=platform_name,
    )
