"""Type B-ML: 12 Machine-Learning Overfit Strategies + 2 Regularized Honest ML Baselines.

All models are trained STRICTLY on the In-Sample window df.iloc[:is_end] using
strictly causal features (src/strategies/ml_features.py) and strictly inside-IS
forward labels (last training bar <= is_end - 1 - horizon) so there is zero
lookahead bias into the Out-of-Sample window.

Type B-ML Families (12 strategies):
  1. Unregularized Random Forests (3 variants)
  2. Deep Gradient Boosted Trees (3 variants)
  3. Over-parameterized Neural Nets / MLPs (2 sklearn MLPs + 1 PyTorch 3-layer MLP)
  4. Low-Turnover Memorizing ML Models (3 variants with min-holding period 12-16 bars)
     — specifically designed to evade microstructure friction (D3) while collapsing
       on unseen OOS / generative synthetic paths (D2, D4).

Regularized ML Baselines (2 strategies):
  - Heavily L2-regularized Ridge & LogisticRegression on 3 core slow economic features
    with volatility targeting and rebalance deadband.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from config import GLOBAL_SEED
from src.data.synthetic_lob import strip_internal_columns
from src.strategies.base import (
    ORDER_MARKET,
    BaseStrategy,
    StrategyIntents,
    apply_deadband,
    causal_ema,
)
from src.strategies.ml_features import build_causal_ml_features, build_core_macro_features


def _apply_min_holding_period(raw_pos: np.ndarray, min_hold: int) -> np.ndarray:
    """Strictly causal minimum holding period filter to enforce low turnover."""
    n = len(raw_pos)
    out = np.zeros(n, dtype=np.float64)
    curr = 0.0
    held = min_hold
    for t in range(n):
        sig = float(raw_pos[t])
        if held >= min_hold and abs(sig - curr) > 0.25:
            curr = sig
            held = 1
        else:
            held += 1
        out[t] = curr
    return out


class _TorchOverfitMLP(nn.Module):
    """Lightweight over-parameterized 3-layer PyTorch MLP trained with zero weight decay."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _TorchMLPWrapper:
    """Sklearn-compatible wrapper for the deterministic CPU PyTorch overfit MLP."""

    def __init__(self, in_dim: int, epochs: int = 200, lr: float = 0.008, seed: int = 42) -> None:
        self.in_dim = in_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.model = _TorchOverfitMLP(in_dim)

    def fit(self, x: np.ndarray, y: np.ndarray) -> _TorchMLPWrapper:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.model = _TorchOverfitMLP(self.in_dim)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=0.0)
        loss_fn = nn.BCEWithLogitsLoss()

        x_t = torch.tensor(x, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        self.model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            logits = self.model(x_t)
            loss = loss_fn(logits, y_t)
            loss.backward()
            opt.step()
        self.model.eval()
        return self

    def predict_signal(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(x, dtype=torch.float32)).numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return np.where(probs >= 0.5, 1.0, -1.0)


class OverfitMLStrategy(BaseStrategy):
    """High-capacity ML strategy fitted strictly on IS features -> next-h-bar returns."""

    def __init__(
        self,
        name: str,
        subtype: str,
        model: Any,
        scaler: StandardScaler,
        is_regressor: bool = False,
        is_torch: bool = False,
        min_hold: int = 1,
        smooth_span: int = 1,
        warmup: int = 45,
        n_trials_searched: int = 50,
    ) -> None:
        super().__init__(
            name=name,
            archetype="Type B-ML",
            subtype=subtype,
            n_trials_searched=n_trials_searched,
        )
        self.model = model
        self.scaler = scaler
        self.is_regressor = is_regressor
        self.is_torch = is_torch
        self.min_hold = min_hold
        self.smooth_span = smooth_span
        self.warmup = warmup

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        feats = build_causal_ml_features(df).to_numpy(dtype=np.float64)
        return self.compute_intents_from_features(feats)

    def compute_intents_from_features(self, feats: np.ndarray) -> StrategyIntents:
        """Fast-path inference when the 28 causal ML features are precomputed for a path."""
        n = len(feats)
        x_scaled = self.scaler.transform(feats)

        if self.is_torch:
            raw_sig = self.model.predict_signal(x_scaled)
        elif self.is_regressor:
            pred = self.model.predict(x_scaled)
            scale = max(float(np.std(pred[: min(n, 200)])), 1e-5)
            raw_sig = np.tanh(pred / (0.6 * scale))
        else:
            probs = self.model.predict_proba(x_scaled)[:, 1]
            # Crisp high-confidence directional sizing from memorized probabilities
            raw_sig = np.where(probs > 0.52, 1.0, np.where(probs < 0.48, -1.0, 0.0))

        pos = np.asarray(raw_sig, dtype=np.float64)
        if self.smooth_span > 1:
            pos = np.tanh(2.5 * causal_ema(pos, span=self.smooth_span))
        if self.min_hold > 1:
            pos = _apply_min_holding_period(pos, min_hold=self.min_hold)

        pos[: min(self.warmup, n // 6)] = 0.0
        return StrategyIntents(
            target_position=np.clip(pos, -1.0, 1.0),
            order_type=np.full(n, ORDER_MARKET, dtype=np.int8),
            limit_offset_bps=np.zeros(n, dtype=np.float64),
        )


class RegularizedMLStrategy(BaseStrategy):
    """Honest, heavily L2-regularized ML baseline on 3 core low-frequency economic features."""

    def __init__(
        self,
        name: str,
        subtype: str,
        model: Any,
        scaler: StandardScaler,
        is_classifier: bool = False,
        target_ann_vol: float = 0.12,
        deadband: float = 0.10,
        warmup: int = 60,
    ) -> None:
        super().__init__(
            name=name,
            archetype="Reg-ML",
            subtype=subtype,
            n_trials_searched=2,
        )
        self.model = model
        self.scaler = scaler
        self.is_classifier = is_classifier
        self.target_ann_vol = target_ann_vol
        self.deadband = deadband
        self.warmup = warmup

    def _compute_intents(self, df: pd.DataFrame) -> StrategyIntents:
        n = len(df)
        feats = build_core_macro_features(df).to_numpy(dtype=np.float64)
        x_scaled = self.scaler.transform(feats)
        vol = df["volatility"].to_numpy(dtype=np.float64)
        bars_per_year = float(df.attrs.get("bars_per_year", 1512))

        if self.is_classifier:
            probs = self.model.predict_proba(x_scaled)[:, 1]
            # Smooth directional score centered around 0.5
            sig = np.tanh(8.0 * (probs - 0.5))
        else:
            pred = self.model.predict(x_scaled)
            # Strictly causal per-bar volatility normalization (zero full-sample leakage)
            sig = np.tanh(pred / np.maximum(vol * 0.5, 1e-5))

        target_bar_vol = self.target_ann_vol / np.sqrt(bars_per_year)
        vol_scalar = np.clip(target_bar_vol / np.maximum(vol, 1e-5), 0.30, 1.0)
        raw_pos = np.clip(sig * vol_scalar, -1.0, 1.0)
        raw_pos[: min(self.warmup, n // 8)] = 0.0
        pos = apply_deadband(causal_ema(raw_pos, span=6), deadband=self.deadband)

        return StrategyIntents(
            target_position=pos,
            order_type=np.full(n, ORDER_MARKET, dtype=np.int8),
            limit_offset_bps=np.zeros(n, dtype=np.float64),
        )


def _prepare_is_xy(
    df_is: pd.DataFrame,
    feats_is: np.ndarray,
    horizon: int,
    warmup: int = 45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly inside-IS (X, y_binary, y_cont) with zero OOS boundary leakage.

    Last valid training bar is `len(df_is) - 1 - horizon`, ensuring the forward
    return `close[t + horizon] / close[t] - 1` strictly uses bars < len(df_is).
    """
    close_is = df_is["close"].to_numpy(dtype=np.float64)
    n_is = len(close_is)
    end_idx = n_is - horizon
    if end_idx <= warmup + 20:
        raise ValueError(f"IS window too short ({n_is}) for horizon={horizon}.")

    x_tr = feats_is[warmup:end_idx]
    fwd_ret = close_is[warmup + horizon : end_idx + horizon] / np.maximum(close_is[warmup:end_idx], 1e-8) - 1.0
    y_bin = (fwd_ret > 0.0).astype(np.int64)
    return x_tr, y_bin, fwd_ret


def build_type_b_ml_strategies(
    df: pd.DataFrame,
    is_end: int,
    seed: int = GLOBAL_SEED,
) -> tuple[list[BaseStrategy], list[BaseStrategy]]:
    """Train 12 Type B-ML overfit strategies and 2 Regularized ML baselines strictly on IS.

    Parameters
    ----------
    df : pd.DataFrame
        Full market dataset (ONLY df.iloc[:is_end] is accessed during training!).
    is_end : int
        Exclusive end index of the In-Sample training window.
    seed : int
        Deterministic global RNG seed.

    Returns
    -------
    ml_overfit : list[BaseStrategy]
        12 overfit ML strategies (3 RF, 3 GBT, 3 MLP, 3 Low-Turnover ML).
    ml_regularized : list[BaseStrategy]
        2 heavily L2-regularized honest ML baselines (Ridge, Logistic).
    """
    # Strictly isolate IS slice before any feature computation or scaling
    df_is = strip_internal_columns(df.iloc[:is_end])
    df_is.attrs = dict(df.attrs)

    feats_is_full = build_causal_ml_features(df_is).to_numpy(dtype=np.float64)
    warmup = 45

    scaler_28 = StandardScaler()
    scaler_28.fit(feats_is_full[warmup:])
    feats_is_scaled = scaler_28.transform(feats_is_full)

    # 1-bar forward labels strictly inside IS
    x_h1, y_bin_h1, y_cont_h1 = _prepare_is_xy(df_is, feats_is_scaled, horizon=1, warmup=warmup)

    ml_overfit: list[BaseStrategy] = []

    # ------------------------------------------------------------------
    # Family 1: Unregularized / Deep Random Forests (3 variants)
    # ------------------------------------------------------------------
    rf_specs = [
        ("TypeB_ML_RF_01", RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=3, max_samples=0.80, random_state=seed + 101, n_jobs=1), False),
        ("TypeB_ML_RF_02", RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, max_samples=0.75, random_state=seed + 102, n_jobs=1), False),
        ("TypeB_ML_RF_03", RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=3, max_samples=0.80, random_state=seed + 103, n_jobs=1), True),
    ]
    for name, mdl, is_reg in rf_specs:
        mdl.fit(x_h1, y_cont_h1 if is_reg else y_bin_h1)
        ml_overfit.append(
            OverfitMLStrategy(
                name=name,
                subtype="ml_rf",
                model=mdl,
                scaler=scaler_28,
                is_regressor=is_reg,
                warmup=warmup,
                n_trials_searched=80,
            )
        )

    # ------------------------------------------------------------------
    # Family 2: Deep Gradient Boosted Trees (3 variants)
    # ------------------------------------------------------------------
    gbt_specs = [
        ("TypeB_ML_GBT_01", GradientBoostingClassifier(n_estimators=95, max_depth=5, learning_rate=0.10, subsample=0.80, min_samples_leaf=4, random_state=seed + 201)),
        ("TypeB_ML_GBT_02", GradientBoostingClassifier(n_estimators=125, max_depth=4, learning_rate=0.12, subsample=0.80, min_samples_leaf=3, random_state=seed + 202)),
        ("TypeB_ML_GBT_03", HistGradientBoostingClassifier(max_iter=110, max_depth=8, min_samples_leaf=6, l2_regularization=0.0, learning_rate=0.10, random_state=seed + 203)),
    ]
    for name, mdl in gbt_specs:
        mdl.fit(x_h1, y_bin_h1)
        ml_overfit.append(
            OverfitMLStrategy(
                name=name,
                subtype="ml_gbt",
                model=mdl,
                scaler=scaler_28,
                warmup=warmup,
                n_trials_searched=100,
            )
        )

    # ------------------------------------------------------------------
    # Family 3: Over-parameterized Neural Nets / MLPs (3 variants)
    # ------------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp1 = MLPClassifier(
            hidden_layer_sizes=(96, 48),
            alpha=1e-5,
            max_iter=120,
            early_stopping=False,
            random_state=seed + 301,
        ).fit(x_h1, y_bin_h1)
        mlp2 = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1e-4,
            max_iter=110,
            early_stopping=False,
            random_state=seed + 302,
        ).fit(x_h1, y_bin_h1)

    torch_mlp = _TorchMLPWrapper(in_dim=x_h1.shape[1], epochs=85, lr=0.005, seed=seed + 303).fit(x_h1, y_bin_h1)

    ml_overfit.extend(
        [
            OverfitMLStrategy("TypeB_ML_MLP_01", "ml_mlp", mlp1, scaler_28, warmup=warmup, n_trials_searched=120),
            OverfitMLStrategy("TypeB_ML_MLP_02", "ml_mlp", mlp2, scaler_28, warmup=warmup, n_trials_searched=120),
            OverfitMLStrategy("TypeB_ML_MLP_03", "ml_mlp", torch_mlp, scaler_28, is_torch=True, warmup=warmup, n_trials_searched=120),
        ]
    )

    # ------------------------------------------------------------------
    # Family 4: Low-Turnover Memorizing ML Models (3 variants)
    # Trained on multi-bar (12-16 bar) forward returns inside IS + min_hold filter
    # => LOW turnover (~0.05/bar), evading microstructure friction (D3), yet
    #    memorizing IS noise so they collapse OOS and on synthetic paths (D2, D4)!
    # ------------------------------------------------------------------
    x_h12, y_bin_h12, _ = _prepare_is_xy(df_is, feats_is_scaled, horizon=12, warmup=warmup)
    x_h15, y_bin_h15, _ = _prepare_is_xy(df_is, feats_is_scaled, horizon=15, warmup=warmup)
    x_h10, y_bin_h10, _ = _prepare_is_xy(df_is, feats_is_scaled, horizon=10, warmup=warmup)

    lt_rf = RandomForestClassifier(
        n_estimators=120, max_depth=None, min_samples_leaf=1, random_state=seed + 401, n_jobs=1
    ).fit(x_h12, y_bin_h12)
    lt_gbt = GradientBoostingClassifier(
        n_estimators=180, max_depth=6, learning_rate=0.14, min_samples_leaf=1, random_state=seed + 402
    ).fit(x_h15, y_bin_h15)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lt_mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=1e-6,
            max_iter=380,
            early_stopping=False,
            random_state=seed + 403,
        ).fit(x_h10, y_bin_h10)

    ml_overfit.extend(
        [
            OverfitMLStrategy("TypeB_ML_LowTurn_01", "ml_low_turnover", lt_rf, scaler_28, min_hold=14, smooth_span=3, warmup=warmup, n_trials_searched=100),
            OverfitMLStrategy("TypeB_ML_LowTurn_02", "ml_low_turnover", lt_gbt, scaler_28, min_hold=16, smooth_span=3, warmup=warmup, n_trials_searched=100),
            OverfitMLStrategy("TypeB_ML_LowTurn_03", "ml_low_turnover", lt_mlp, scaler_28, min_hold=12, smooth_span=3, warmup=warmup, n_trials_searched=100),
        ]
    )

    # ------------------------------------------------------------------
    # Regularized / Honest ML Baselines (2 models on 3 core macro features)
    # ------------------------------------------------------------------
    core_is = build_core_macro_features(df_is).to_numpy(dtype=np.float64)
    warmup_core = 60
    scaler_core = StandardScaler()
    scaler_core.fit(core_is[warmup_core:])
    core_is_scaled = scaler_core.transform(core_is)
    x_core, y_bin_core, y_cont_core = _prepare_is_xy(df_is, core_is_scaled, horizon=5, warmup=warmup_core)

    ridge = Ridge(alpha=500.0).fit(x_core, y_cont_core)
    logit = LogisticRegression(C=0.01, max_iter=500, random_state=seed + 501).fit(x_core, y_bin_core)

    ml_regularized: list[BaseStrategy] = [
        RegularizedMLStrategy("RegML_Ridge_01", "reg_ml_ridge", ridge, scaler_core, is_classifier=False, warmup=warmup_core),
        RegularizedMLStrategy("RegML_Logit_02", "reg_ml_logit", logit, scaler_core, is_classifier=True, warmup=warmup_core),
    ]

    return ml_overfit, ml_regularized
