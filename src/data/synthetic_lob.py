"""Controlled L1 limit-order-book (LOB) synthetic market bar generator.

Generates deterministic OHLCV + L1 microstructure bars (mid-price, quoted spread,
top-of-book depth, Markov volatility/liquidity regimes, weak persistent trend
and latent alpha signal, and internal correlated order-flow toxicity).

Strictly enforces causal separation:
- Public columns (visible to strategies): open, high, low, close, mid, bid, ask,
  spread, spread_bps, bid_depth, ask_depth, volume, volatility, regime, latent_alpha.
- Simulator-internal columns (never passed to strategies): informed_flow,
  toxicity_mult, next_bar_return_shock.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SYNTHETIC_CFG, SyntheticDataConfig

PUBLIC_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "mid",
    "bid",
    "ask",
    "spread",
    "spread_bps",
    "bid_depth",
    "ask_depth",
    "volume",
    "volatility",
    "regime",
    "latent_alpha",
)

INTERNAL_COLUMNS: tuple[str, ...] = (
    "informed_flow",
    "toxicity_mult",
)


def strip_internal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a view/copy containing only public columns observable by strategies."""
    cols = [c for c in PUBLIC_COLUMNS if c in df.columns]
    return df[cols].copy()


def generate_synthetic_lob(cfg: SyntheticDataConfig = SYNTHETIC_CFG) -> pd.DataFrame:
    """Generate a controlled L1 microstructure bar DataFrame.

    Parameters
    ----------
    cfg : SyntheticDataConfig
        Configuration specifying sample length, volatility, spread, depth,
        latent alpha strength, toxicity correlation, and RNG seed.

    Returns
    -------
    pd.DataFrame
        Datetime-indexed market dataset with both public OHLCV/L1 fields and
        internal simulator microstructure state.
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_bars

    # 1. Markov regime chain: 0=Calm, 1=Trending, 2=Turbulent/Illiquid
    trans = np.array(
        [
            [0.968, 0.025, 0.007],
            [0.024, 0.966, 0.010],
            [0.045, 0.045, 0.910],
        ],
        dtype=np.float64,
    )
    regime = np.zeros(n, dtype=np.int64)
    u_reg = rng.random(n)
    for t in range(1, n):
        probs = trans[regime[t - 1]]
        if u_reg[t] < probs[0]:
            regime[t] = 0
        elif u_reg[t] < probs[0] + probs[1]:
            regime[t] = 1
        else:
            regime[t] = 2

    vol_mult = np.array([0.85, 1.08, 1.85])[regime]
    spread_mult = np.array([0.80, 1.12, 2.30])[regime]
    depth_mult = np.array([1.25, 0.90, 0.40])[regime]
    tox_mult = np.array([0.80, 1.08, 1.75])[regime]
    trend_scale = np.array([0.90, 1.35, 0.65])[regime]

    # 2. Persistent slow trend drift (AR(1)) + observable slow latent alpha factor
    trend = np.zeros(n, dtype=np.float64)
    latent_alpha = np.zeros(n, dtype=np.float64)
    z_trend = rng.standard_normal(n)
    z_latent = rng.standard_normal(n)
    lat_innov = np.sqrt(1.0 - cfg.latent_ar_phi**2)

    for t in range(1, n):
        trend[t] = (
            cfg.trend_ar_phi * trend[t - 1]
            + cfg.trend_innovation_std * trend_scale[t] * z_trend[t]
        )
        latent_alpha[t] = cfg.latent_ar_phi * latent_alpha[t - 1] + lat_innov * z_latent[t]

    # 3. Volatility clustering (GARCH-style recursion) + mild fat-tail shocks
    eps_raw = rng.standard_t(df=7.0, size=n) / np.sqrt(7.0 / 5.0)  # unit variance
    local_vol = np.full(n, cfg.base_vol_per_bar, dtype=np.float64)
    garch_var = np.full(n, cfg.base_vol_per_bar**2, dtype=np.float64)
    log_ret = np.zeros(n, dtype=np.float64)

    for t in range(1, n):
        target_var = (cfg.base_vol_per_bar * vol_mult[t]) ** 2
        garch_var[t] = (
            0.12 * target_var
            + 0.08 * (local_vol[t - 1] * eps_raw[t - 1]) ** 2
            + 0.80 * garch_var[t - 1]
        )
        local_vol[t] = float(np.sqrt(max(garch_var[t], 1e-10)))
        # Strictly causal: r[t] uses trend[t-1] and latent_alpha[t-1]
        # plus slight microstructure bid-ask bounce noise (~5% of shock)
        log_ret[t] = (
            trend[t - 1]
            + cfg.latent_signal_strength * latent_alpha[t - 1]
            + local_vol[t] * eps_raw[t]
        )

    # 4. Mid-price and consistent OHLC bars
    mid = cfg.initial_price * np.exp(np.cumsum(log_ret))
    open_px = np.empty(n, dtype=np.float64)
    open_px[0] = cfg.initial_price
    open_px[1:] = mid[:-1]

    wick_up = np.abs(rng.standard_normal(n)) * 0.55 * local_vol
    wick_dn = np.abs(rng.standard_normal(n)) * 0.55 * local_vol
    high_px = np.maximum(open_px, mid) * np.exp(wick_up)
    low_px = np.minimum(open_px, mid) * np.exp(-wick_dn)

    # 5. L1 Spread, Bid/Ask, Top-of-Book Depth, and Volume
    vol_ratio = local_vol / cfg.base_vol_per_bar
    spread_noise = rng.lognormal(mean=0.0, sigma=0.18, size=n)
    spread_bps = np.clip(
        cfg.base_spread_bps * spread_mult * (0.65 + 0.35 * vol_ratio) * spread_noise,
        1.0,
        45.0,
    )
    spread = mid * (spread_bps / 10_000.0)
    bid = mid - 0.5 * spread
    ask = mid + 0.5 * spread

    depth_noise_b = rng.lognormal(mean=0.0, sigma=0.25, size=n)
    depth_noise_a = rng.lognormal(mean=0.0, sigma=0.25, size=n)
    bid_depth = np.maximum(200.0, cfg.base_depth * depth_mult / np.sqrt(vol_ratio) * depth_noise_b)
    ask_depth = np.maximum(200.0, cfg.base_depth * depth_mult / np.sqrt(vol_ratio) * depth_noise_a)

    vol_noise = rng.lognormal(mean=0.0, sigma=0.30, size=n)
    volume = np.maximum(
        2000.0,
        cfg.base_volume * (0.7 + 0.6 * vol_ratio) * np.where(regime == 2, 1.35, 1.0) * vol_noise,
    )

    # 6. Causal realized volatility estimate (observable at bar t)
    ret_series = pd.Series(log_ret)
    realized_vol = (
        ret_series.rolling(20, min_periods=2)
        .std()
        .fillna(cfg.base_vol_per_bar)
        .clip(lower=1e-5)
        .to_numpy()
    )

    # 7. Internal order-flow toxicity (correlated with next-bar shock eps_raw[t+1])
    # Strictly internal to simulator — never exposed to strategies!
    next_shock = np.zeros(n, dtype=np.float64)
    next_shock[:-1] = eps_raw[1:]
    rho = float(np.clip(cfg.toxicity_corr, 0.0, 0.99))
    u_tox = rng.standard_normal(n)
    informed_flow = (rho * next_shock + np.sqrt(1.0 - rho**2) * u_tox) * tox_mult

    # Build hourly business-day timestamps (6 bars per business day)
    n_days = int(np.ceil(n / 6)) + 5
    bdays = pd.bdate_range("2022-01-03", periods=n_days)
    timestamps = []
    for day in bdays:
        for hr in (10, 11, 12, 13, 14, 15):
            timestamps.append(day + pd.Timedelta(hours=hr))
            if len(timestamps) >= n:
                break
        if len(timestamps) >= n:
            break
    index = pd.DatetimeIndex(timestamps[:n], name="timestamp")

    df = pd.DataFrame(
        {
            "open": open_px,
            "high": high_px,
            "low": low_px,
            "close": mid,
            "mid": mid,
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "spread_bps": spread_bps,
            "bid_depth": bid_depth,
            "ask_depth": ask_depth,
            "volume": volume,
            "volatility": realized_vol,
            "regime": regime,
            "latent_alpha": latent_alpha,
            "informed_flow": informed_flow,
            "toxicity_mult": tox_mult,
        },
        index=index,
    )
    df.attrs["name"] = "SYNTHETIC_L1"
    df.attrs["bars_per_year"] = cfg.bars_per_year
    df.attrs["is_fraction"] = cfg.is_fraction
    df.attrs["has_latent_alpha"] = True
    return df
