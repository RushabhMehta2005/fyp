"""Type A: 20 seeded random / noise strategies (expected OOS Sharpe ~ 0)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import GLOBAL_SEED
from src.strategies.base import ORDER_LIMIT, ORDER_MARKET, BaseStrategy, StrategyIntents


class RandomNoiseStrategy(BaseStrategy):
    """Zero-alpha seeded noise strategy with configurable holding persistence."""

    def __init__(
        self,
        idx: int,
        mode: str,
        persistence: float,
        threshold: float,
        use_limit: bool,
        seed: int,
    ) -> None:
        super().__init__(
            name=f"TypeA_Random_{idx:02d}",
            archetype="Type A",
            subtype=f"random_{mode}",
            n_trials_searched=1,
        )
        self.mode = mode
        self.persistence = persistence
        self.threshold = threshold
        self.use_limit = use_limit
        self.seed = seed

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        n = len(df)
        rng = np.random.default_rng(self.seed)
        pos = np.zeros(n, dtype=np.float64)

        if self.mode == "markov":
            # Random state machine switching among {-1, 0, +1}
            u = rng.random(n)
            states = rng.choice([-1.0, 0.0, 1.0], size=n)
            curr = float(states[0])
            for t in range(n):
                if u[t] > self.persistence:
                    curr = float(states[t])
                pos[t] = curr
        elif self.mode == "ar1_gauss":
            # Thresholded AR(1) Gaussian noise
            z = rng.standard_normal(n)
            x = np.zeros(n, dtype=np.float64)
            scale = np.sqrt(max(1e-6, 1.0 - self.persistence**2))
            for t in range(1, n):
                x[t] = self.persistence * x[t - 1] + scale * z[t]
            pos = np.where(x > self.threshold, 1.0, np.where(x < -self.threshold, -1.0, 0.0))
        else:
            # Continuous random walk clipped with periodic re-centering
            z = rng.standard_normal(n)
            x = np.zeros(n, dtype=np.float64)
            for t in range(1, n):
                x[t] = self.persistence * x[t - 1] + 0.4 * z[t]
            pos = np.tanh(x)

        if self.use_limit:
            otype = np.full(n, ORDER_LIMIT, dtype=np.int8)
            offset = 0.5 * df["spread_bps"].to_numpy(dtype=np.float64)
        else:
            otype = np.full(n, ORDER_MARKET, dtype=np.int8)
            offset = np.zeros(n, dtype=np.float64)

        return StrategyIntents(target_position=pos, order_type=otype, limit_offset_bps=offset)


def build_type_a_strategies(
    n_strategies: int = 20,
    seed: int = GLOBAL_SEED,
) -> list[BaseStrategy]:
    """Create 20 deterministic random/noise strategies spanning varied turnover regimes."""
    modes = ("markov", "ar1_gauss", "continuous")
    persistences = (0.72, 0.80, 0.86, 0.90, 0.94, 0.76, 0.84, 0.88, 0.92, 0.96)
    thresholds = (0.35, 0.55, 0.75, 0.95, 0.45)

    strategies: list[BaseStrategy] = []
    for i in range(n_strategies):
        mode = modes[i % len(modes)]
        pers = persistences[i % len(persistences)]
        thresh = thresholds[i % len(thresholds)]
        use_limit = (i % 5 == 4)  # 20% passive limit noise strategies
        strategies.append(
            RandomNoiseStrategy(
                idx=i + 1,
                mode=mode,
                persistence=pers,
                threshold=thresh,
                use_limit=use_limit,
                seed=seed + 1000 + i * 37,
            )
        )
    return strategies
