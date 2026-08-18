"""Global configuration, deterministic seeds, paths, and experiment parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Deterministic seed used across all experiments
GLOBAL_SEED: int = 42

# Project directory layout
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_CACHE_DIR: Path = PROJECT_ROOT / "data_cache"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"

# Ensure output directories exist on import
for _d in (DATA_CACHE_DIR, TABLES_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Parameters for the controlled L1 limit-order-book bar generator."""

    n_bars: int = 2400  # Divisible by S=12 CSCV blocks (200 bars/block)
    is_fraction: float = 0.50  # 1200 IS bars, 1200 OOS bars
    bars_per_year: int = 1512  # 6 trading hours/day * 252 trading days
    initial_price: float = 100.0
    base_vol_per_bar: float = 0.0032  # ~12.4% annualized base vol
    base_spread_bps: float = 4.5  # Base quoted spread (bps)
    base_depth: float = 5000.0  # Top-of-book depth in shares
    base_volume: float = 45000.0  # Bar volume in shares
    trend_ar_phi: float = 0.968  # Persistent slow trend component (~30-bar correlation time)
    trend_innovation_std: float = 0.000068  # Weak but persistent trend drift
    latent_ar_phi: float = 0.93  # Slow observable mean-reverting latent factor
    latent_signal_strength: float = 0.00023  # Weak realistic predictable IC (~0.055)
    toxicity_corr: float = 0.68  # Correlation between informed flow and next-bar move
    seed: int = GLOBAL_SEED


@dataclass(frozen=True)
class RealDataConfig:
    """Parameters for real market data fetching and caching."""

    tickers: tuple[str, ...] = ("SPY", "QQQ", "BTC-USD", "ETH-USD")
    start_date: str = "2016-01-01"
    end_date: str = "2025-12-31"
    is_fraction: float = 0.50
    equity_bars_per_year: int = 252
    crypto_bars_per_year: int = 365


@dataclass(frozen=True)
class SimulatorConfig:
    """Default parameters for the event-driven simulator and fidelity toggles."""

    initial_capital: float = 1_000_000.0
    commission_bps: float = 0.5  # Exchange/broker fee per side (bps) for fidelity runs
    # Adverse Selection (A)
    adverse_selection_kappa: float = 1.15  # Multiplier on toxic flow adverse move
    passive_toxic_penalty_bps: float = 2.8  # Baseline adverse selection on passive fills
    # Fill Probability (F)
    queue_position_alpha: float = 0.50  # Queue depth competition parameter
    favorable_fill_prob_base: float = 0.25  # Fill prob when order would be profitable
    adverse_fill_prob_base: float = 0.92  # Fill prob when informed flow sweeps book
    # Latency Injection (L)
    latency_lognorm_mu: float = 0.05  # Log-normal delay scale (in bar fractions)
    latency_lognorm_sigma: float = 0.45
    latency_max_bars: int = 2  # Discrete tick/bar delay cap
    # Market Impact (M)
    temp_impact_eta: float = 0.09  # Temporary sqrt impact coefficient
    perm_impact_gamma: float = 0.03  # Permanent sqrt impact coefficient
    participation_scale: float = 1.0  # Capital-to-ADV scaling factor


@dataclass(frozen=True)
class OverfittingMetricConfig:
    """Parameters for CSCV, DSR, CPCV, and WFV."""

    cscv_n_blocks: int = 12  # C(12, 6) = 924 exact combinations
    cpcv_n_blocks: int = 12
    cpcv_n_test_blocks: int = 6
    cpcv_purge_bars: int = 5
    cpcv_embargo_bars: int = 5
    wfv_n_splits: int = 6
    wfv_train_bars: int = 900
    wfv_test_bars: int = 250
    dsr_significance_level: float = 0.95


SYNTHETIC_CFG = SyntheticDataConfig()
REAL_DATA_CFG = RealDataConfig()
SIM_CFG = SimulatorConfig()
METRIC_CFG = OverfittingMetricConfig()
