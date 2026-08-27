"""Real market data loader via yfinance with local CSV caching and causal L1 proxies."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from config import DATA_CACHE_DIR, GLOBAL_SEED, REAL_DATA_CFG, RealDataConfig


def _download_raw_ohlcv(ticker: str, start: str, end: str, cache_path: Path) -> pd.DataFrame:
    """Download daily OHLCV from yfinance or load from local CSV cache."""
    if cache_path.exists():
        raw = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if not raw.empty and {"open", "high", "low", "close", "volume"}.issubset(raw.columns):
            return raw

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"Failed to download market data for {ticker} via yfinance.")

    # Flatten MultiIndex columns returned by newer yfinance versions
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [str(col[0]).lower() for col in raw.columns]
    else:
        raw.columns = [str(c).lower() for c in raw.columns]

    keep = [c for c in ("open", "high", "low", "close", "volume") if c in raw.columns]
    raw = raw[keep].dropna().copy()
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw.index.name = "timestamp"
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    raw.to_csv(cache_path)
    return raw


def load_real_market_data(
    ticker: str,
    cfg: RealDataConfig = REAL_DATA_CFG,
    cache_dir: Path = DATA_CACHE_DIR,
    seed: int = GLOBAL_SEED,
) -> pd.DataFrame:
    """Load real market OHLCV data enriched with causal microstructure proxy fields.

    Adds realistic spread (bps), bid/ask quotes, top-of-book depth proxies,
    causal rolling volatility, regime labels, and internal order-flow toxicity.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("/", "_").replace("-", "_")
    cache_path = cache_dir / f"{safe_name}_{cfg.start_date}_{cfg.end_date}.csv"

    raw = _download_raw_ohlcv(ticker, cfg.start_date, cfg.end_date, cache_path)
    n = len(raw)
    if n < 240:
        raise ValueError(f"Insufficient history for {ticker}: only {n} bars.")

    # Trim oldest excess bars so length is a clean multiple of 12 for exact S=12 CSCV
    usable_n = (n // 12) * 12
    raw = raw.iloc[-usable_n:].copy()
    n = len(raw)

    is_crypto = ticker.upper().endswith("-USD")
    bars_per_year = cfg.crypto_bars_per_year if is_crypto else cfg.equity_bars_per_year

    close = raw["close"].to_numpy(dtype=np.float64)
    open_px = raw["open"].to_numpy(dtype=np.float64)
    high_px = raw["high"].to_numpy(dtype=np.float64)
    low_px = raw["low"].to_numpy(dtype=np.float64)
    volume = np.maximum(raw["volume"].to_numpy(dtype=np.float64), 1000.0)

    log_ret = np.zeros(n, dtype=np.float64)
    log_ret[1:] = np.log(np.maximum(close[1:], 1e-8) / np.maximum(close[:-1], 1e-8))
    ret_s = pd.Series(log_ret)

    # Causal rolling volatility (fixed prior avoids any bar-0 lookahead)
    prior_vol = 0.035 if is_crypto else 0.011
    realized_vol = (
        ret_s.rolling(20, min_periods=2)
        .std()
        .fillna(prior_vol)
        .clip(lower=1e-4)
        .to_numpy()
    )
    long_vol = (
        ret_s.rolling(60, min_periods=5)
        .std()
        .fillna(prior_vol)
        .clip(lower=1e-4)
        .to_numpy()
    )

    # Causal volatility regime (0=calm, 1=normal/trend, 2=stress)
    vol_ratio = realized_vol / np.maximum(long_vol, 1e-5)
    regime = np.where(vol_ratio > 1.35, 2, np.where(vol_ratio > 0.90, 1, 0)).astype(np.int64)

    # Realistic microstructure spread proxy (causal High-Low range + asset baseline)
    base_spread_bps = 8.0 if is_crypto else 2.5
    hl_range_bps = np.clip((high_px - low_px) / np.maximum(close, 1e-8) * 10_000.0, 1.0, 1500.0)
    # Effective spread scales modestly with bar range and volatility regime
    spread_bps = np.clip(
        base_spread_bps * (0.55 + 0.45 * vol_ratio) + 0.015 * hl_range_bps,
        1.0 if not is_crypto else 3.0,
        60.0 if is_crypto else 25.0,
    )
    spread = close * (spread_bps / 10_000.0)
    bid = close - 0.5 * spread
    ask = close + 0.5 * spread

    # Top-of-book depth proxy (~1.5% of rolling 20-bar ADV, thinner in stress)
    adv = (
        pd.Series(volume)
        .rolling(20, min_periods=1)
        .mean()
        .clip(lower=1000.0)
        .to_numpy()
    )
    depth_scale = np.where(regime == 2, 0.45, np.where(regime == 1, 0.85, 1.15))
    bid_depth = np.maximum(100.0, 0.015 * adv * depth_scale)
    ask_depth = np.maximum(100.0, 0.015 * adv * depth_scale)

    # Internal simulator toxicity proxy (correlated with standardized next-bar return)
    rng = np.random.default_rng(seed + abs(hash(ticker)) % 10_000)
    next_z = np.zeros(n, dtype=np.float64)
    next_z[:-1] = np.clip(log_ret[1:] / np.maximum(realized_vol[:-1], 1e-4), -5.0, 5.0)
    rho = 0.62
    tox_mult = np.array([0.80, 1.05, 1.65])[regime]
    informed_flow = (rho * next_z + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)) * tox_mult

    # Causal proxy for slow valuation/trend factor (not synthetic oracle)
    log_px = pd.Series(np.log(np.maximum(close, 1e-8)))
    slow_ema = log_px.ewm(span=120, adjust=False).mean()
    std_ema = (log_px - slow_ema).rolling(60, min_periods=5).std().fillna(0.05).clip(lower=1e-4)
    latent_proxy = ((log_px - slow_ema) / std_ema).clip(-3.0, 3.0).to_numpy()

    df = pd.DataFrame(
        {
            "open": open_px,
            "high": high_px,
            "low": low_px,
            "close": close,
            "mid": close,
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "spread_bps": spread_bps,
            "bid_depth": bid_depth,
            "ask_depth": ask_depth,
            "volume": volume,
            "volatility": realized_vol,
            "regime": regime,
            "latent_alpha": latent_proxy,
            "informed_flow": informed_flow,
            "toxicity_mult": tox_mult,
        },
        index=raw.index,
    )
    df.attrs["name"] = ticker
    df.attrs["bars_per_year"] = bars_per_year
    df.attrs["is_fraction"] = cfg.is_fraction
    df.attrs["has_latent_alpha"] = False
    return df


def load_all_real_datasets(
    tickers: tuple[str, ...] = REAL_DATA_CFG.tickers,
) -> dict[str, pd.DataFrame]:
    """Load all configured real-market tickers, warning gracefully if any fails."""
    datasets: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            datasets[ticker] = load_real_market_data(ticker)
        except Exception as exc:
            warnings.warn(f"Skipping {ticker} due to load error: {exc}", RuntimeWarning)
    return datasets
