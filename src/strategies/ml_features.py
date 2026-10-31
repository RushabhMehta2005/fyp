"""Strictly causal ML feature engineering for Type B-ML and Regularized ML strategies.

Computes 28 strictly causal features using ONLY public OHLCV/L1 data up to bar t
(internal simulator columns such as `informed_flow` are explicitly stripped).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.synthetic_lob import strip_internal_columns
from src.strategies.base import causal_ema, causal_rsi, causal_sma, causal_std


def _causal_lag_log_ret(close: np.ndarray, lag: int) -> np.ndarray:
    """Strictly causal k-bar log return: log(close[t] / close[t - lag])."""
    out = np.zeros(len(close), dtype=np.float64)
    if lag < len(close):
        out[lag:] = np.log(np.maximum(close[lag:], 1e-8) / np.maximum(close[:-lag], 1e-8))
    return out


def build_causal_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct a 28-feature strictly causal matrix from public market columns.

    Feature groups:
      - Multi-horizon lagged log returns (7): ret_1, ret_2, ret_3, ret_5, ret_10, ret_20, ret_40
      - Rolling volatility & vol ratios (5): vol_5, vol_20, vol_60, vol_ratio_5_20, vol_ratio_20_60
      - Oscillators & trend spreads (6): rsi_7, rsi_14, macd_norm, macd_hist, bb_z_10, bb_z_20
      - Higher moments & bar geometry (4): skew_20, kurt_20, hl_range_norm, close_bar_pos
      - L1 volume / spread / depth z-scores (3): spread_z_20, volume_z_20, depth_imbalance
      - Nonlinear interaction terms (3): ret1_x_volratio, rsi14_x_bbz20, ret5_x_spreadz
    """
    pub = strip_internal_columns(df)
    close = pub["close"].to_numpy(dtype=np.float64)
    high = pub["high"].to_numpy(dtype=np.float64)
    low = pub["low"].to_numpy(dtype=np.float64)
    volume = pub["volume"].to_numpy(dtype=np.float64)
    spread_bps = pub["spread_bps"].to_numpy(dtype=np.float64)
    bid_depth = pub["bid_depth"].to_numpy(dtype=np.float64)
    ask_depth = pub["ask_depth"].to_numpy(dtype=np.float64)

    # 1. Multi-horizon lagged log returns
    r1 = _causal_lag_log_ret(close, 1)
    r2 = _causal_lag_log_ret(close, 2)
    r3 = _causal_lag_log_ret(close, 3)
    r5 = _causal_lag_log_ret(close, 5)
    r10 = _causal_lag_log_ret(close, 10)
    r20 = _causal_lag_log_ret(close, 20)
    r40 = _causal_lag_log_ret(close, 40)

    # 2. Rolling volatility & volatility ratios (strictly causal)
    r1_s = pd.Series(r1)
    vol_5 = causal_std(r1, 5, fallback=0.004)
    vol_20 = causal_std(r1, 20, fallback=0.004)
    vol_60 = causal_std(r1, 60, fallback=0.004)
    vol_ratio_5_20 = np.clip(vol_5 / np.maximum(vol_20, 1e-6), 0.1, 5.0)
    vol_ratio_20_60 = np.clip(vol_20 / np.maximum(vol_60, 1e-6), 0.1, 5.0)

    # 3. Oscillators & MACD / Bollinger z-scores
    rsi_7 = (causal_rsi(close, 7) - 50.0) / 50.0
    rsi_14 = (causal_rsi(close, 14) - 50.0) / 50.0

    ema_12 = causal_ema(close, 12)
    ema_26 = causal_ema(close, 26)
    macd_norm = (ema_12 - ema_26) / np.maximum(close, 1e-8)
    macd_sig = causal_ema(macd_norm, 9)
    macd_hist = macd_norm - macd_sig

    sma_10 = causal_sma(close, 10)
    sd_10 = causal_std(close, 10, fallback=1e-4)
    bb_z_10 = np.clip((close - sma_10) / np.maximum(sd_10, 1e-8), -4.0, 4.0)

    sma_20 = causal_sma(close, 20)
    sd_20 = causal_std(close, 20, fallback=1e-4)
    bb_z_20 = np.clip((close - sma_20) / np.maximum(sd_20, 1e-8), -4.0, 4.0)

    # 4. Higher moments & candle geometry
    skew_20 = r1_s.rolling(20, min_periods=5).skew().fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=np.float64)
    kurt_20 = r1_s.rolling(20, min_periods=5).kurt().fillna(0.0).clip(-3.0, 10.0).to_numpy(dtype=np.float64)
    hl_range_norm = np.clip((high - low) / np.maximum(close, 1e-8), 0.0, 0.5)
    close_bar_pos = np.clip((close - low) / np.maximum(high - low, 1e-8), 0.0, 1.0) - 0.5

    # 5. Microstructure spread, volume, and L1 depth z-scores
    sp_mean = causal_sma(spread_bps, 20)
    sp_std = causal_std(spread_bps, 20, fallback=1.0)
    spread_z_20 = np.clip((spread_bps - sp_mean) / np.maximum(sp_std, 1e-6), -4.0, 4.0)

    log_vol = np.log1p(np.maximum(volume, 0.0))
    lv_mean = causal_sma(log_vol, 20)
    lv_std = causal_std(log_vol, 20, fallback=0.2)
    volume_z_20 = np.clip((log_vol - lv_mean) / np.maximum(lv_std, 1e-6), -4.0, 4.0)

    depth_imbalance = (bid_depth - ask_depth) / np.maximum(bid_depth + ask_depth, 1.0)

    # 6. Nonlinear cross-feature interactions
    ret1_x_volratio = (r1 / np.maximum(vol_20, 1e-5)) * vol_ratio_5_20
    rsi14_x_bbz20 = rsi_14 * bb_z_20
    ret5_x_spreadz = (r5 / np.maximum(vol_20 * np.sqrt(5.0), 1e-5)) * spread_z_20

    feats = pd.DataFrame(
        {
            "ret_1": r1,
            "ret_2": r2,
            "ret_3": r3,
            "ret_5": r5,
            "ret_10": r10,
            "ret_20": r20,
            "ret_40": r40,
            "vol_5": vol_5,
            "vol_20": vol_20,
            "vol_60": vol_60,
            "vol_ratio_5_20": vol_ratio_5_20,
            "vol_ratio_20_60": vol_ratio_20_60,
            "rsi_7": rsi_7,
            "rsi_14": rsi_14,
            "macd_norm": macd_norm,
            "macd_hist": macd_hist,
            "bb_z_10": bb_z_10,
            "bb_z_20": bb_z_20,
            "skew_20": skew_20,
            "kurt_20": kurt_20,
            "hl_range_norm": hl_range_norm,
            "close_bar_pos": close_bar_pos,
            "spread_z_20": spread_z_20,
            "volume_z_20": volume_z_20,
            "depth_imbalance": depth_imbalance,
            "ret1_x_volratio": np.clip(ret1_x_volratio, -8.0, 8.0),
            "rsi14_x_bbz20": np.clip(rsi14_x_bbz20, -6.0, 6.0),
            "ret5_x_spreadz": np.clip(ret5_x_spreadz, -8.0, 8.0),
        },
        index=pub.index,
    )
    return feats.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def build_core_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct 3 low-frequency economically grounded causal features for Regularized ML."""
    pub = strip_internal_columns(df)
    close = pub["close"].to_numpy(dtype=np.float64)
    vol = pub["volatility"].to_numpy(dtype=np.float64)
    has_latent = bool(df.attrs.get("has_latent_alpha", False))

    ema_f = causal_ema(close, 16)
    ema_s = causal_ema(close, 64)
    trend_z = np.clip(
        (ema_f - ema_s) / np.maximum(close * vol * np.sqrt(32.0), 1e-6),
        -4.0,
        4.0,
    )

    mom_60 = _causal_lag_log_ret(close, 60)
    mom_z = np.clip(mom_60 / np.maximum(vol * np.sqrt(60.0), 1e-6), -4.0, 4.0)

    if has_latent and "latent_alpha" in pub.columns:
        factor_3 = causal_ema(pub["latent_alpha"].to_numpy(dtype=np.float64), span=6)
    else:
        ema_120 = causal_ema(close, 120)
        factor_3 = np.clip(
            (close - ema_120) / np.maximum(close * vol * np.sqrt(60.0), 1e-6),
            -4.0,
            4.0,
        )

    return pd.DataFrame(
        {
            "slow_trend_z": trend_z,
            "slow_mom_z": mom_z,
            "fundamental_factor": np.clip(factor_3, -4.0, 4.0),
        },
        index=pub.index,
    ).replace([np.inf, -np.inf], 0.0).fillna(0.0)
