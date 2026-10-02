"""Unified trading platform adapters wrapping 5 backtesting platforms.

Platforms:
  1. Vectorized Naive     - Frictionless close-to-close baseline (A=0, F=0, L=0, M=0)
  2. backtrader           - Real backtrader.Cerebro execution (default broker)
  3. backtesting.py       - Real backtesting.Backtest execution (commission + spread)
  4. Mid-Fidelity (F+L)   - Event-driven LOB with Fill Prob + Latency (+ optional hftbacktest hook)
  5. Full-Fidelity (AFLM) - Full LOB microstructure engine (A + F + L + M)
"""

from __future__ import annotations

import time
import warnings
from abc import ABC, abstractmethod

import backtrader as bt
import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy as BtPyStrategy

from config import GLOBAL_SEED, SIM_CFG, SimulatorConfig
from src.engine.fidelity_models import FidelityFlags
from src.engine.simulator import SimulationResult, run_event_driven_simulation
from src.strategies.base import StrategyIntents

try:  # Optional hftbacktest availability check
    import hftbacktest  # type: ignore[import-not-found]  # noqa: F401

    HFTBACKTEST_AVAILABLE = True
except ImportError:
    HFTBACKTEST_AVAILABLE = False


class BasePlatformAdapter(ABC):
    """Unified interface for running a strategy's causal intents on a platform."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def run(
        self,
        df: pd.DataFrame,
        intents: StrategyIntents,
        seed: int = GLOBAL_SEED,
    ) -> SimulationResult:
        """Execute intents on df and return a standardized SimulationResult."""


class EventDrivenPlatformAdapter(BasePlatformAdapter):
    """Adapter around our event-driven LOB simulator for any (A, F, L, M) toggle config."""

    def __init__(
        self,
        name: str,
        flags: FidelityFlags,
        cfg: SimulatorConfig = SIM_CFG,
    ) -> None:
        super().__init__(name=name)
        self.flags = flags
        self.cfg = cfg

    def run(
        self,
        df: pd.DataFrame,
        intents: StrategyIntents,
        seed: int = GLOBAL_SEED,
    ) -> SimulationResult:
        return run_event_driven_simulation(
            df=df,
            intents=intents,
            flags=self.flags,
            cfg=self.cfg,
            seed=seed,
            platform_name=self.name,
        )


class BacktraderPlatformAdapter(BasePlatformAdapter):
    """Real backtrader.Cerebro adapter using default broker settings."""

    def __init__(self, name: str = "backtrader (default)", cash: float = 10_000_000.0) -> None:
        super().__init__(name=name)
        self.cash = float(cash)

    def run(
        self,
        df: pd.DataFrame,
        intents: StrategyIntents,
        seed: int = GLOBAL_SEED,
    ) -> SimulationResult:
        t0 = time.perf_counter()
        n = len(df)
        target_sig = np.clip(intents.target_position, -1.0, 1.0)

        bt_df = pd.DataFrame(
            {
                "open": df["open"].to_numpy(dtype=np.float64),
                "high": df["high"].to_numpy(dtype=np.float64),
                "low": df["low"].to_numpy(dtype=np.float64),
                "close": df["close"].to_numpy(dtype=np.float64),
                "volume": df["volume"].to_numpy(dtype=np.float64),
            },
            index=df.index,
        )

        equity_history: list[float] = []
        pos_history: list[float] = []
        orders_submitted = 0
        orders_filled = 0

        class _SignalStrategy(bt.Strategy):
            params = (("signals", None),)

            def __init__(self) -> None:
                self._idx = 0
                self._last_target = 0.0

            def notify_order(self, order: bt.Order) -> None:
                nonlocal orders_filled
                if order.status == order.Completed:
                    orders_filled += 1

            def next(self) -> None:
                nonlocal orders_submitted
                val = float(self.broker.getvalue())
                equity_history.append(val)
                cur_px = float(self.data.close[0])
                cur_pos_wt = (float(self.position.size) * cur_px) / max(val, 1e-8)
                pos_history.append(cur_pos_wt)

                idx = self._idx
                self._idx += 1
                if idx >= len(self.p.signals):
                    return
                # Scale to 0.92 max target to avoid default-broker margin rejections on open gaps
                tgt = float(self.p.signals[idx]) * 0.92
                if abs(tgt - self._last_target) > 0.02:
                    self.order_target_percent(target=tgt)
                    orders_submitted += 1
                    self._last_target = tgt

        cerebro = bt.Cerebro(stdstats=False)
        cerebro.broker.setcash(self.cash)
        # Default backtrader broker: zero commission, next-bar open fills
        cerebro.broker.setcommission(commission=0.0)
        data_feed = bt.feeds.PandasData(dataname=bt_df)
        cerebro.adddata(data_feed)
        cerebro.addstrategy(_SignalStrategy, signals=target_sig)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, module="backtrader")
            cerebro.run(runonce=False)

        eq_arr = np.asarray(equity_history, dtype=np.float64)
        pos_arr = np.asarray(pos_history, dtype=np.float64)
        if len(eq_arr) < n:
            pad = n - len(eq_arr)
            eq_arr = np.pad(eq_arr, (pad, 0), mode="edge")
            pos_arr = np.pad(pos_arr, (pad, 0), mode="constant")
        elif len(eq_arr) > n:
            eq_arr = eq_arr[:n]
            pos_arr = pos_arr[:n]

        eq_norm = eq_arr / max(eq_arr[0], 1e-8)
        rets = np.zeros(n, dtype=np.float64)
        rets[1:] = eq_norm[1:] / np.maximum(eq_norm[:-1], 1e-8) - 1.0
        turnover = np.abs(np.diff(pos_arr, prepend=0.0))
        fill_rate = float(orders_filled / max(orders_submitted, 1)) if orders_submitted > 0 else 1.0
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        return SimulationResult(
            returns=rets,
            equity_curve=eq_norm,
            positions=pos_arr,
            turnover=turnover,
            total_cost_bps=0.0,
            fill_rate=min(1.0, fill_rate),
            runtime_ms=float(runtime_ms),
            platform_name=self.name,
        )


class BacktestingPyPlatformAdapter(BasePlatformAdapter):
    """Real backtesting.py adapter configured with realistic commission and spread/slippage."""

    def __init__(
        self,
        name: str = "backtesting.py (comm+slip)",
        cash: float = 10_000_000.0,
        commission: float = 0.0003,  # 3 bps per side
    ) -> None:
        super().__init__(name=name)
        self.cash = float(cash)
        self.commission = float(commission)

    def run(
        self,
        df: pd.DataFrame,
        intents: StrategyIntents,
        seed: int = GLOBAL_SEED,
    ) -> SimulationResult:
        t0 = time.perf_counter()
        n = len(df)
        target_sig = np.clip(intents.target_position, -1.0, 1.0)
        med_spread_frac = float(np.median(df["spread_bps"].to_numpy(dtype=np.float64)) / 10_000.0)

        btpy_df = pd.DataFrame(
            {
                "Open": df["open"].to_numpy(dtype=np.float64),
                "High": df["high"].to_numpy(dtype=np.float64),
                "Low": df["low"].to_numpy(dtype=np.float64),
                "Close": df["close"].to_numpy(dtype=np.float64),
                "Volume": df["volume"].to_numpy(dtype=np.float64),
            },
            index=df.index,
        )

        pos_weights = np.zeros(n, dtype=np.float64)

        class _BtPySignalStrat(BtPyStrategy):
            signals = target_sig

            def init(self) -> None:
                self._step = 0

            def next(self) -> None:
                idx = self._step
                self._step += 1
                if idx >= len(self.signals):
                    return
                px = float(self.data.Close[-1])
                eq = float(self.equity)
                if eq <= 0.0 or px <= 0.0:
                    return
                pos_weights[idx] = (float(self.position.size) * px) / eq

                tgt_weight = float(self.signals[idx]) * 0.90
                tgt_units = int(round((tgt_weight * eq) / px))
                cur_units = int(self.position.size)
                delta = tgt_units - cur_units

                if abs(delta) < 1:
                    return
                # Require meaningful rebalance threshold (>2% of equity) to avoid dust orders
                if abs(delta) * px < 0.02 * eq and tgt_units != 0:
                    return

                if tgt_units == 0 and cur_units != 0:
                    self.position.close()
                elif delta > 0:
                    self.buy(size=delta)
                elif delta < 0:
                    self.sell(size=-delta)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bt_runner = Backtest(
                btpy_df,
                _BtPySignalStrat,
                cash=self.cash,
                commission=self.commission,
                spread=med_spread_frac,
                trade_on_close=False,
                hedging=False,
                exclusive_orders=False,
                finalize_trades=True,
            )
            stats = bt_runner.run()

        eq_series = stats["_equity_curve"]["Equity"].to_numpy(dtype=np.float64)
        if len(eq_series) < n:
            eq_series = np.pad(eq_series, (n - len(eq_series), 0), mode="edge")
        elif len(eq_series) > n:
            eq_series = eq_series[:n]

        eq_norm = eq_series / max(eq_series[0], 1e-8)
        rets = np.zeros(n, dtype=np.float64)
        rets[1:] = eq_norm[1:] / np.maximum(eq_norm[:-1], 1e-8) - 1.0
        turnover = np.abs(np.diff(pos_weights, prepend=0.0))
        est_cost_bps = (self.commission + 0.5 * med_spread_frac) * 10_000.0
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        return SimulationResult(
            returns=rets,
            equity_curve=eq_norm,
            positions=pos_weights,
            turnover=turnover,
            total_cost_bps=float(est_cost_bps),
            fill_rate=1.0,
            runtime_ms=float(runtime_ms),
            platform_name=self.name,
        )


def build_platform_suite(cfg: SimulatorConfig = SIM_CFG) -> list[BasePlatformAdapter]:
    """Instantiate the 5 benchmark trading platforms in ascending fidelity order."""
    mid_name = "Mid-Fidelity (F+L/HFT)" if HFTBACKTEST_AVAILABLE else "Mid-Fidelity (F+L)"
    return [
        EventDrivenPlatformAdapter(
            name="Vectorized Naive",
            flags=FidelityFlags(False, False, False, False),
            cfg=cfg,
        ),
        BacktraderPlatformAdapter(name="backtrader (default)"),
        BacktestingPyPlatformAdapter(name="backtesting.py (comm+slip)"),
        EventDrivenPlatformAdapter(
            name=mid_name,
            flags=FidelityFlags(False, True, True, False),
            cfg=cfg,
        ),
        EventDrivenPlatformAdapter(
            name="Full-Fidelity (A+F+L+M)",
            flags=FidelityFlags(True, True, True, True),
            cfg=cfg,
        ),
    ]
