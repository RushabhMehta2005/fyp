"""RQ4: ML Overfitting & Generative Synthetic Path Validation (2x2 Defense Matrix).

Evaluates 4 strategy groups (74 strategies total):
  - Type A (Random, N=20)
  - Type B-Rule (15 Grid-Mined + 5 Microstructure-Illusion Limit Scalpers, N=20)
  - Type B-ML (3 RF + 3 GBT + 3 MLP + 3 Low-Turnover Memorizing ML, N=12)
  - Type C (Robust Economic, N=20) + Reg-ML (Honest Regularized ML, N=2)

Runs the 2x2 Defense Matrix comparing:
  - D1: Naive Simulator + Historical Only (Baseline)
  - D2: Naive Simulator + Generative Synthetic Paths (K=30 VAE & K=30 Block Bootstrap)
  - D3: Full-Fidelity Simulator (A+F+L+M) + Historical Only
  - D4: Full-Fidelity Simulator (A+F+L+M) + Generative Synthetic Paths

Also validates Type B-ML vs Type B-Rule vs Reg-ML vs Type C on real SPY and BTC-USD data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import GLOBAL_SEED, METRIC_CFG, TABLES_DIR
from src.data.market_data import load_real_market_data
from src.data.synthetic_lob import generate_synthetic_lob
from src.data.synthetic_paths import (
    BlockBootstrapGenerator,
    TimeSeriesVAE,
    verify_stylized_facts,
)
from src.engine.fidelity_models import FidelityFlags
from src.engine.simulator import run_event_driven_simulation
from src.metrics.overfitting import compute_cscv_pbo, deflated_sharpe_ratio
from src.metrics.performance import annualized_sharpe, per_bar_sharpe
from src.strategies.base import BaseStrategy, StrategyIntents
from src.strategies.ml_features import build_causal_ml_features
from src.strategies.type_a_random import build_type_a_strategies
from src.strategies.type_b_ml import OverfitMLStrategy, build_type_b_ml_strategies
from src.strategies.type_b_overfit import build_type_b_strategies
from src.strategies.type_c_robust import build_type_c_strategies


def _evaluate_strategies_on_paths_dual(
    strategies: list[BaseStrategy],
    paths: list[pd.DataFrame],
    bars_per_year: int,
    seed: int = GLOBAL_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every strategy on every synthetic path under BOTH Naive and Full-Fidelity.

    Precomputes the 28-feature ML matrix once per path and reuses each strategy's
    intents across Naive and Full-Fidelity for a ~6x CPU speedup without altering outputs.
    """
    n_strat = len(strategies)
    k_paths = len(paths)
    sr_naive = np.zeros((n_strat, k_paths), dtype=np.float64)
    sr_full = np.zeros((n_strat, k_paths), dtype=np.float64)

    naive_flags = FidelityFlags(False, False, False, False)
    full_flags = FidelityFlags(True, True, True, True)

    for p_idx, p_df in enumerate(paths):
        feats_28 = build_causal_ml_features(p_df).to_numpy(dtype=np.float64)
        for s_idx, strat in enumerate(strategies):
            if isinstance(strat, OverfitMLStrategy):
                intents = strat.compute_intents_from_features(feats_28)
            else:
                intents = strat.generate_intents(p_df)
            s_seed = seed + p_idx * 100 + s_idx
            rn = run_event_driven_simulation(p_df, intents, naive_flags, seed=s_seed, platform_name="Naive")
            rf = run_event_driven_simulation(p_df, intents, full_flags, seed=s_seed, platform_name="Full")
            sr_naive[s_idx, p_idx] = annualized_sharpe(rn.returns, bars_per_year)
            sr_full[s_idx, p_idx] = annualized_sharpe(rf.returns, bars_per_year)

    return sr_naive, sr_full


def _ml_archetype_summary_on_dataset(
    df: pd.DataFrame,
    seed: int = GLOBAL_SEED,
) -> tuple[pd.DataFrame, list[BaseStrategy], dict[str, StrategyIntents], int]:
    """Build Type A, B-Rule, B-ML, Reg-ML, and C on a dataset and evaluate Naive & Full-Fidelity."""
    dataset_name = str(df.attrs.get("name", "DATASET"))
    is_frac = float(df.attrs.get("is_fraction", 0.50))
    is_end = int(len(df) * is_frac)
    bpy = int(df.attrs.get("bars_per_year", 1512))

    strats_a = build_type_a_strategies(n_strategies=20, seed=seed)
    strats_b_rule, _ = build_type_b_strategies(df=df, is_end=is_end, bars_per_year=bpy)
    strats_b_ml, strats_reg_ml = build_type_b_ml_strategies(df=df, is_end=is_end, seed=seed)
    strats_c = build_type_c_strategies()

    all_strats: list[BaseStrategy] = [
        *strats_a,
        *strats_b_rule,
        *strats_b_ml,
        *strats_c,
        *strats_reg_ml,
    ]
    intents_map = {s.name: s.generate_intents(df) for s in all_strats}

    naive_flags = FidelityFlags(False, False, False, False)
    full_flags = FidelityFlags(True, True, True, True)

    per_strat_rows: list[dict[str, Any]] = []
    naive_rets: list[np.ndarray] = []
    full_rets: list[np.ndarray] = []

    for i, s in enumerate(all_strats):
        rn = run_event_driven_simulation(df, intents_map[s.name], naive_flags, seed=seed + i)
        rf = run_event_driven_simulation(df, intents_map[s.name], full_flags, seed=seed + i)
        naive_rets.append(rn.returns)
        full_rets.append(rf.returns)

        n_tr = 1 if s.archetype in ("Type C", "Reg-ML") else max(20, s.n_trials_searched)
        trial_var = getattr(s, "trial_per_bar_sr_var", None)
        dsr_naive = deflated_sharpe_ratio(rn.returns[:is_end], n_trials=n_tr, trial_sharpe_variance=trial_var)["dsr"]
        dsr_full = deflated_sharpe_ratio(rf.returns[:is_end], n_trials=n_tr, trial_sharpe_variance=trial_var)["dsr"]

        # Map fine-grained category for ML breakdown & defense matrix
        if s.archetype == "Type A":
            cat = "Type A (Random)"
        elif s.archetype == "Type B":
            cat = "Type B-Scalpers" if s.subtype == "microstructure_scalper" else "Type B-Grid"
        elif s.archetype == "Type B-ML":
            cat_map = {
                "ml_rf": "Type B-ML (RF)",
                "ml_gbt": "Type B-ML (GBT)",
                "ml_mlp": "Type B-ML (MLP)",
                "ml_low_turnover": "Type B-ML (Low-Turn)",
            }
            cat = cat_map.get(s.subtype, "Type B-ML")
        elif s.archetype == "Reg-ML":
            cat = "Regularized ML"
        else:
            cat = "Type C (Robust)"

        per_strat_rows.append(
            {
                "dataset": dataset_name,
                "strategy": s.name,
                "archetype": s.archetype,
                "category": cat,
                "subtype": s.subtype,
                "is_genuine": int(s.archetype in ("Type C", "Reg-ML")),
                "naive_is_sharpe": annualized_sharpe(rn.returns[:is_end], bpy),
                "naive_oos_sharpe": annualized_sharpe(rn.returns[is_end:], bpy),
                "naive_full_sharpe": annualized_sharpe(rn.returns, bpy),
                "full_is_sharpe": annualized_sharpe(rf.returns[:is_end], bpy),
                "full_oos_sharpe": annualized_sharpe(rf.returns[is_end:], bpy),
                "full_full_sharpe": annualized_sharpe(rf.returns, bpy),
                "naive_dsr_is": dsr_naive,
                "full_dsr_is": dsr_full,
                "mean_turnover": float(np.mean(rn.turnover)),
            }
        )

    per_df = pd.DataFrame(per_strat_rows)
    naive_mat = np.column_stack(naive_rets)

    # Compute CSCV PBO per ML/Archetype category on Naive returns (where N >= 2)
    cat_pbo: dict[str, float] = {}
    for cat_name, grp in per_df.groupby("category", sort=False):
        idxs = grp.index.to_numpy()
        if len(idxs) >= 2:
            cat_pbo[str(cat_name)] = compute_cscv_pbo(
                naive_mat[:, idxs], n_blocks=METRIC_CFG.cscv_n_blocks, bars_per_year=bpy
            ).pbo
        else:
            cat_pbo[str(cat_name)] = 0.0

    # Also compute aggregate PBO for all 12 Type B-ML strategies combined
    ml_all_idx = per_df.index[per_df["archetype"] == "Type B-ML"].to_numpy()
    pbo_ml_all = compute_cscv_pbo(
        naive_mat[:, ml_all_idx], n_blocks=METRIC_CFG.cscv_n_blocks, bars_per_year=bpy
    ).pbo

    per_df["category_cscv_pbo"] = per_df["category"].map(cat_pbo)
    per_df["ml_all_cscv_pbo"] = pbo_ml_all
    return per_df, all_strats, intents_map, is_end


def run_rq4(
    df_syn: pd.DataFrame | None = None,
    n_synthetic_paths: int = 30,
    include_real_validation: bool = True,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute RQ4: ML Overfitting, Generative Synthetic Paths, and 2x2 Defense Matrix."""
    df = df_syn if df_syn is not None else generate_synthetic_lob()
    bpy = int(df.attrs.get("bars_per_year", 1512))

    # 1. Train & evaluate all 74 strategies on Synthetic L1
    syn_strat_df, all_strats, _, is_end = _ml_archetype_summary_on_dataset(df, seed=GLOBAL_SEED)

    # 2. Fit PyTorch TimeSeriesVAE + Politis-Romano Block Bootstrap STRICTLY on IS
    df_is = df.iloc[:is_end].copy()
    df_is.attrs = dict(df.attrs)

    vae = TimeSeriesVAE(
        window_len=48,
        stride=2,
        latent_dim=12,
        hidden_dim=40,
        epochs=45,
        batch_size=64,
        lr=0.004,
        beta_kl=0.02,
        seed=GLOBAL_SEED,
    ).fit(df_is)

    vae_paths = vae.generate_paths(df_is, n_paths=n_synthetic_paths, path_length=is_end, seed=GLOBAL_SEED + 700)
    boot_paths = BlockBootstrapGenerator(mean_block_len=16, seed=GLOBAL_SEED + 900).generate_paths(
        df_is, n_paths=n_synthetic_paths, path_length=is_end
    )

    stylized_df = verify_stylized_facts(df_is, vae_paths, boot_paths)
    stylized_df["train_seconds"] = [0.0, round(vae.train_seconds, 2), 0.0]

    # 3. Evaluate all 74 strategies on K=30 VAE paths and K=30 Bootstrap paths
    #    under BOTH Naive (D2) and Full-Fidelity (D4)
    vae_sr_naive, vae_sr_full = _evaluate_strategies_on_paths_dual(
        all_strats, vae_paths, bpy, seed=GLOBAL_SEED + 1000
    )
    boot_sr_naive, boot_sr_full = _evaluate_strategies_on_paths_dual(
        all_strats, boot_paths, bpy, seed=GLOBAL_SEED + 2000
    )

    # Combined 60-path generative ensemble (30 VAE + 30 Bootstrap)
    comb_sr_naive = np.hstack([vae_sr_naive, boot_sr_naive])
    comb_sr_full = np.hstack([vae_sr_full, boot_sr_full])

    syn_strat_df["vae_naive_med_sr"] = np.median(vae_sr_naive, axis=1)
    syn_strat_df["vae_naive_p05_sr"] = np.percentile(vae_sr_naive, 5, axis=1)
    syn_strat_df["vae_naive_surv_rate"] = np.mean(vae_sr_naive > 0.25, axis=1)
    syn_strat_df["boot_naive_med_sr"] = np.median(boot_sr_naive, axis=1)
    syn_strat_df["syn_naive_med_sr"] = np.median(comb_sr_naive, axis=1)
    syn_strat_df["syn_naive_surv_rate"] = np.mean(comb_sr_naive > 0.25, axis=1)

    syn_strat_df["vae_full_med_sr"] = np.median(vae_sr_full, axis=1)
    syn_strat_df["vae_full_p05_sr"] = np.percentile(vae_sr_full, 5, axis=1)
    syn_strat_df["vae_full_surv_rate"] = np.mean(vae_sr_full > 0.0, axis=1)
    syn_strat_df["boot_full_med_sr"] = np.median(boot_sr_full, axis=1)
    syn_strat_df["syn_full_med_sr"] = np.median(comb_sr_full, axis=1)
    syn_strat_df["syn_full_surv_rate"] = np.mean(comb_sr_full > 0.0, axis=1)

    # 4. 2x2 Defense Matrix Screening Rules (evaluating the 72 core benchmark strategies:
    #    20 Type A + 20 Type B-Rule + 12 Type B-ML = 52 Bad vs 20 Type C = 20 Good;
    #    Reg-ML tracked separately for honest-ML comparison)
    #
    # Historical pass hurdle: positive net IS Sharpe > 0.20 (after all active frictions).
    # Generative synthetic-path survival gate (PyTorch TimeSeriesVAE K=30 + Bootstrap check):
    #   median VAE Sharpe > 0.45 AND >= 65% path survival rate (and non-collapsed Bootstrap median > -0.25).
    pass_d1 = syn_strat_df["naive_is_sharpe"] > 0.20
    pass_d2 = (
        (syn_strat_df["naive_is_sharpe"] > 0.20)
        & (syn_strat_df["vae_naive_med_sr"] > 0.45)
        & (syn_strat_df["vae_naive_surv_rate"] >= 0.65)
        & (syn_strat_df["boot_naive_med_sr"] > -0.25)
    )
    pass_d3 = syn_strat_df["full_is_sharpe"] > 0.20
    pass_d4 = (
        (syn_strat_df["full_is_sharpe"] > 0.20)
        & (syn_strat_df["vae_full_med_sr"] > 0.45)
        & (syn_strat_df["vae_full_surv_rate"] >= 0.65)
        & (syn_strat_df["boot_full_med_sr"] > -0.25)
    )

    syn_strat_df["pass_D1"] = pass_d1.astype(int)
    syn_strat_df["pass_D2"] = pass_d2.astype(int)
    syn_strat_df["pass_D3"] = pass_d3.astype(int)
    syn_strat_df["pass_D4"] = pass_d4.astype(int)

    # Core 72 strategies (exclude the 2 Reg-ML baselines from binary Type C vs Bad counts)
    core = syn_strat_df[syn_strat_df["archetype"] != "Reg-ML"].copy()
    bad_mask = core["archetype"] != "Type C"
    good_mask = core["archetype"] == "Type C"

    mask_a = core["category"] == "Type A (Random)"
    mask_b_grid = core["category"] == "Type B-Grid"
    mask_b_scalp = core["category"] == "Type B-Scalpers"
    mask_b_ml_hi = core["category"].isin(["Type B-ML (RF)", "Type B-ML (GBT)", "Type B-ML (MLP)"])
    mask_b_ml_lo = core["category"] == "Type B-ML (Low-Turn)"
    mask_b_ml_all = core["archetype"] == "Type B-ML"

    def _compute_quadrant_metrics(code: str, name: str, col: str, base_fp_count: float) -> dict[str, Any]:
        pred_pos = core[col].to_numpy(dtype=bool)
        tp = float(np.sum(pred_pos & good_mask.to_numpy()))
        fn = float(np.sum((~pred_pos) & good_mask.to_numpy()))
        fp = float(np.sum(pred_pos & bad_mask.to_numpy()))
        tn = float(np.sum((~pred_pos) & bad_mask.to_numpy()))

        tpr = tp / max(tp + fn, 1.0)
        fpr = fp / max(fp + tn, 1.0)
        tnr = tn / max(fp + tn, 1.0)
        prec = tp / max(tp + fp, 1.0)
        f1 = (2.0 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0.0 else 0.0
        bal_acc = 0.5 * (tpr + tnr)
        overfit_red = 100.0 * (base_fp_count - fp) / max(base_fp_count, 1.0)

        reg_sub = syn_strat_df[syn_strat_df["archetype"] == "Reg-ML"]
        reg_pass = float(reg_sub[col].mean())

        return {
            "quadrant": code,
            "defense": name,
            "fpr_overall": fpr,
            "fpr_type_a": float(core.loc[mask_a, col].mean()),
            "fpr_type_b_grid": float(core.loc[mask_b_grid, col].mean()),
            "fpr_type_b_scalpers": float(core.loc[mask_b_scalp, col].mean()),
            "fpr_type_b_ml_high_turn": float(core.loc[mask_b_ml_hi, col].mean()),
            "fpr_type_b_ml_low_turn": float(core.loc[mask_b_ml_lo, col].mean()),
            "fpr_type_b_ml_all": float(core.loc[mask_b_ml_all, col].mean()),
            "tpr_type_c": tpr,
            "tpr_reg_ml": reg_pass,
            "overfitting_reduction_pct": overfit_red,
            "precision": prec,
            "f1_score": f1,
            "balanced_accuracy": bal_acc,
            "false_positives": int(fp),
            "true_positives": int(tp),
        }

    base_fp = float(np.sum(core["pass_D1"].to_numpy(dtype=bool) & bad_mask.to_numpy()))
    defense_rows = [
        _compute_quadrant_metrics("D1", "Naive + Historical Only", "pass_D1", base_fp),
        _compute_quadrant_metrics("D2", "Naive + Generative Synthetic", "pass_D2", base_fp),
        _compute_quadrant_metrics("D3", "Full Fidelity + Historical Only", "pass_D3", base_fp),
        _compute_quadrant_metrics("D4", "Full Fidelity + Generative Synthetic", "pass_D4", base_fp),
    ]
    defense_matrix_df = pd.DataFrame(defense_rows)

    # 5. Category-level ML Archetype Breakdown Table (Synthetic L1)
    ml_breakdown_df = (
        syn_strat_df.groupby("category", sort=False)
        .agg(
            n_strategies=("strategy", "count"),
            mean_turnover=("mean_turnover", "mean"),
            naive_is_sharpe=("naive_is_sharpe", "mean"),
            naive_oos_sharpe=("naive_oos_sharpe", "mean"),
            full_is_sharpe=("full_is_sharpe", "mean"),
            full_oos_sharpe=("full_oos_sharpe", "mean"),
            vae_naive_med_sr=("vae_naive_med_sr", "mean"),
            vae_full_med_sr=("vae_full_med_sr", "mean"),
            boot_full_med_sr=("boot_full_med_sr", "mean"),
            cscv_pbo=("category_cscv_pbo", "first"),
            pass_rate_D1=("pass_D1", "mean"),
            pass_rate_D2=("pass_D2", "mean"),
            pass_rate_D3=("pass_D3", "mean"),
            pass_rate_D4=("pass_D4", "mean"),
        )
        .reset_index()
    )

    # 6. Real-Market ML Overfitting Validation (SPY and BTC-USD)
    real_ml_frames: list[pd.DataFrame] = [
        syn_strat_df.groupby(["dataset", "category"], sort=False)
        .agg(
            n_strategies=("strategy", "count"),
            naive_is_sharpe=("naive_is_sharpe", "mean"),
            naive_oos_sharpe=("naive_oos_sharpe", "mean"),
            full_is_sharpe=("full_is_sharpe", "mean"),
            full_oos_sharpe=("full_oos_sharpe", "mean"),
            cscv_pbo=("category_cscv_pbo", "first"),
            mean_turnover=("mean_turnover", "mean"),
        )
        .reset_index()
    ]
    if include_real_validation:
        for ticker in ("SPY", "BTC-USD"):
            df_r = load_real_market_data(ticker)
            per_r, _, _, _ = _ml_archetype_summary_on_dataset(df_r, seed=GLOBAL_SEED)
            agg_r = (
                per_r.groupby(["dataset", "category"], sort=False)
                .agg(
                    n_strategies=("strategy", "count"),
                    naive_is_sharpe=("naive_is_sharpe", "mean"),
                    naive_oos_sharpe=("naive_oos_sharpe", "mean"),
                    full_is_sharpe=("full_is_sharpe", "mean"),
                    full_oos_sharpe=("full_oos_sharpe", "mean"),
                    cscv_pbo=("category_cscv_pbo", "first"),
                    mean_turnover=("mean_turnover", "mean"),
                )
                .reset_index()
            )
            real_ml_frames.append(agg_r)
    real_ml_df = pd.concat(real_ml_frames, ignore_index=True)

    # 7. Save all CSV/JSON tables + diagnostic arrays for fig9
    if save_outputs:
        stylized_df.to_csv(TABLES_DIR / "rq4_stylized_facts.csv", index=False)
        ml_breakdown_df.to_csv(TABLES_DIR / "rq4_ml_archetype_breakdown.csv", index=False)
        defense_matrix_df.to_csv(TABLES_DIR / "rq4_defense_matrix_2x2.csv", index=False)
        real_ml_df.to_csv(TABLES_DIR / "rq4_real_market_ml_validation.csv", index=False)
        syn_strat_df.to_csv(TABLES_DIR / "rq4_per_strategy_defense.csv", index=False)

        for fname, frame in (
            ("rq4_stylized_facts.json", stylized_df),
            ("rq4_ml_archetype_breakdown.json", ml_breakdown_df),
            ("rq4_defense_matrix_2x2.json", defense_matrix_df),
            ("rq4_real_market_ml_validation.json", real_ml_df),
        ):
            with open(TABLES_DIR / fname, "w", encoding="utf-8") as f:
                json.dump(frame.to_dict(orient="records"), f, indent=2)

        # Save lightweight arrays for fig9_synthetic_stylized_facts.png
        hist_close = df_is["close"].to_numpy(dtype=np.float64)
        hist_ret = np.diff(np.log(np.maximum(hist_close, 1e-8)))
        vae_sample_closes = np.vstack([p["close"].to_numpy(dtype=np.float64) for p in vae_paths[:8]])
        boot_sample_closes = np.vstack([p["close"].to_numpy(dtype=np.float64) for p in boot_paths[:8]])
        vae_all_rets = np.concatenate([np.diff(np.log(np.maximum(p["close"].to_numpy(dtype=np.float64), 1e-8))) for p in vae_paths])
        boot_all_rets = np.concatenate([np.diff(np.log(np.maximum(p["close"].to_numpy(dtype=np.float64), 1e-8))) for p in boot_paths])

        # Representative path Sharpe distributions across 30 VAE paths (Full-Fidelity):
        # Type B-ML (all 12) vs Type B-ML Low-Turnover (3) vs Type C Robust (20)
        ml_idx = syn_strat_df.index[syn_strat_df["archetype"] == "Type B-ML"].to_numpy()
        ml_lt_idx = syn_strat_df.index[syn_strat_df["category"] == "Type B-ML (Low-Turn)"].to_numpy()
        c_idx = syn_strat_df.index[syn_strat_df["archetype"] == "Type C"].to_numpy()
        np.savez_compressed(
            TABLES_DIR / "rq4_vae_diagnostics.npz",
            hist_close=hist_close,
            hist_ret=hist_ret,
            vae_sample_closes=vae_sample_closes,
            boot_sample_closes=boot_sample_closes,
            vae_all_rets=vae_all_rets,
            boot_all_rets=boot_all_rets,
            vae_sr_full_ml=vae_sr_full[ml_idx],
            vae_sr_full_ml_lt=vae_sr_full[ml_lt_idx],
            vae_sr_full_c=vae_sr_full[c_idx],
            vae_sr_naive_scalp=vae_sr_naive[syn_strat_df.index[syn_strat_df["category"] == "Type B-Scalpers"].to_numpy()],
        )

    return {
        "stylized_facts": stylized_df,
        "ml_breakdown": ml_breakdown_df,
        "defense_matrix": defense_matrix_df,
        "real_market_ml": real_ml_df,
        "per_strategy": syn_strat_df,
        "vae_train_seconds": vae.train_seconds,
    }


if __name__ == "__main__":
    out = run_rq4(save_outputs=True)
    print("\n=== RQ4: STYLIZED FACTS ===")
    print(out["stylized_facts"].to_string(index=False))
    print("\n=== RQ4: ML ARCHETYPE BREAKDOWN ===")
    print(out["ml_breakdown"].to_string(index=False))
    print("\n=== RQ4: 2x2 DEFENSE MATRIX ===")
    print(out["defense_matrix"].to_string(index=False))
    print("\n=== RQ4: REAL MARKET ML VALIDATION ===")
    print(out["real_market_ml"].to_string(index=False))
