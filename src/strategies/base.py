"""Unified Strategy interface and strictly causal technical helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.synthetic_lob import strip_internal_columns

ORDER_MARKET: int = 0
ORDER_LIMIT: int = 1


@dataclass(frozen=True)
class StrategyIntents:
    """Causal per-bar target positions and order execution intents.

    Attributes
    ----------
    target_position : np.ndarray
        Target portfolio exposure in [-1.0, 1.0] decided at end of bar t
        using strictly causal data up to bar t.
    order_type : np.ndarray
        Integer array of length N: 0 = MARKET, 1 = LIMIT (passive).
    limit_offset_bps : np.ndarray
        Desired passive quote offset from mid-price in basis points (positive
        means passive inside/at best bid for buys and at best ask for sells).
    """

    target_position: np.ndarray
    order_type: np.ndarray
    limit_offset_bps: np.ndarray


class BaseStrategy(ABC):
    """Abstract base class for all benchmark strategies."""

    def __init__(
        self,
        name: str,
        archetype: str,
        subtype: str,
        n_trials_searched: int = 1,
    ) -> None:
        self.name = name
        self.archetype = archetype
        self.subtype = subtype
        self.n_trials_searched = int(n_trials_searched)

    def generate_intents(self, df: pd.DataFrame) -> StrategyIntents:
        """Generate strictly causal intents using only public market columns."""
        public_df = strip_internal_columns(df)
        intents = self._compute_intents(public_df)
        n = len(public_df)
        pos = np.clip(np.asarray(intents.target_position, dtype=np.float64), -1.0, 1.0)
        pos = np.nan_to_num(pos, nan=0.0, posinf=1.0, neginf=-1.0)
        otype = np.asarray(intents.order_type, dtype=np.int8)
        offset = np.nan_to_num(
            np.asarray(intents.limit_offset_bps, dtype=np.float64),
            nan=0.0,
        )
        if len(pos) != n or len(otype) != n or len(offset) != n:
            raise ValueError(f"Strategy {self.name} returned mismatched array lengths.")
        return StrategyIntents(
            target_position=pos,
            order_type=otype,
            limit_offset_bps=offset,
        )

    @abstractmethod
    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        """Subclass implementation returning StrategyIntents on public df."""


# ---------------------------------------------------------------------------
# Strictly causal NumPy / Pandas indicator utilities
# ---------------------------------------------------------------------------


def causal_ema(values: np.ndarray, span: int) -> np.ndarray:
    """Compute strictly causal exponential moving average."""
    return pd.Series(values).ewm(span=max(1, span), adjust=False).mean().to_numpy(dtype=np.float64)


def causal_sma(values: np.ndarray, window: int) -> np.ndarray:
    """Compute strictly causal simple moving average."""
    return (
        pd.Series(values)
        .rolling(max(1, window), min_periods=1)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def causal_std(values: np.ndarray, window: int, fallback: float = 1e-4) -> np.ndarray:
    """Compute strictly causal rolling standard deviation."""
    return (
        pd.Series(values)
        .rolling(max(2, window), min_periods=2)
        .std()
        .fillna(fallback)
        .clip(lower=1e-8)
        .to_numpy(dtype=np.float64)
    )


def causal_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute strictly causal Wilder-style RSI in [0, 100]."""
    diff = np.zeros_like(close, dtype=np.float64)
    diff[1:] = close[1:] - close[:-1]
    gains = np.where(diff > 0.0, diff, 0.0)
    losses = np.where(diff < 0.0, -diff, 0.0)
    avg_gain = pd.Series(gains).ewm(alpha=1.0 / max(1, period), adjust=False).mean().to_numpy()
    avg_loss = pd.Series(losses).ewm(alpha=1.0 / max(1, period), adjust=False).mean().to_numpy()
    rs = avg_gain / np.maximum(avg_loss, 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi[:2] = 50.0
    return rsi


def apply_deadband(raw_pos: np.ndarray, deadband: float = 0.08) -> np.ndarray:
    """Reduce unnecessary turnover by holding current position within a deadband."""
    n = len(raw_pos)
    out = np.zeros(n, dtype=np.float64)
    curr = 0.0
    for t in range(n):
        target = float(raw_pos[t])
        if abs(target - curr) >= deadband or (abs(target) < 1e-6 and abs(curr) > 0.0):
            curr = target
        out[t] = curr
    return out
