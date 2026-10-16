"""RQ1: Trading Platform Comparison Across Strategy Archetypes (Synthetic + Real Data).

Evaluates all 5 platforms:
  1. Vectorized Naive
  2. backtrader (default)
  3. backtesting.py (comm+slip)
  4. Mid-Fidelity (F+L)
  5. Full-Fidelity (A+F+L+M)

across 60 strategies (20 Type A Random, 20 Type B Overfit, 20 Type C Robust)
on Synthetic L1 data and real market data (SPY, QQQ, BTC-USD, ETH-USD).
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
from src.data.market_data import load_all_real_datasets
from src.data.synthetic_lob import generate_synthetic_lob
from src.metrics.composite_score import compute_pops_score
from src.metrics.overfitting import compute_cscv_pbo, deflated_sharpe_ratio
from src.metrics.performance import compute_performance_summary, per_bar_sharpe
from src.platforms.adapters import BasePlatformAdapter, build_platform_suite
from src.strategies.base import BaseStrategy, StrategyIntents
from src.strategies.type_a_random import build_type_a_strategies
from src.strategies.type_b_overfit import build_type_b_strategies
from src.strategies.type_c_robust import build_type_c_strategies


def build_strategy_universe(
    df: pd.DataFrame,
    seed: int = GLOBAL_SEED,
) -> tuple[list[BaseStrategy], dict[str, StrategyIntents], int, dict[str, float]]:
    """Build all 60 strategies (Type A, B, C) and precompute their causal intents."""
    is_frac = float(df.attrs.get("is_fraction", 0.50))
    is_end = int(len(df) * is_frac)
    bars_per_year = int(df.attrs.get("bars_per_year", 1512))

    strats_a = build_type_a_strategies(n_strategies=20, seed=seed)
    strats_b, meta_b = build_type_b_strategies(df=df, is_end=is_end, bars_per_year=bars_per_year)
    strats_c = build_type_c_strategies()

    all_strategies: list[BaseStrategy] = [*strats_a, *strats_b, *strats_c]
    intents_map: dict[str, StrategyIntents] = {
        s.name: s.generate_intents(df) for s in all_strategies
    }
    return all_strategies, intents_map, is_end, meta_b


def evaluate_dataset_across_platforms(
    df: pd.DataFrame,
    platforms: list[BasePlatformAdapter],
    seed: int = GLOBAL_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate all 60 strategies across the provided platforms on one dataset.

    Returns
    -------
    per_strat_df : pd.DataFrame
        Per-(platform, strategy) detailed metrics.
    archetype_df : pd.DataFrame
        Per-(platform, archetype) aggregated IS/OOS metrics.
    leaderboard_df : pd.DataFrame
        Per-platform leaderboard with IS-OOS Gap, Platform PBO, DSR, and POPS.
    return_matrices : dict[str, np.ndarray]
        Mapping platform_name -> (T, 60) return matrix for downstream RQ2 analysis.
    """
    dataset_name = str(df.attrs.get("name", "DATASET"))
    bars_per_year = int(df.attrs.get("bars_per_year", 1512))
    strategies, intents_map, is_end, _ = build_strategy_universe(df, seed=seed)

    rows: list[dict[str, Any]] = []
    return_matrices: dict[str, np.ndarray] = {}

    for plat in platforms:
        mat_cols: list[np.ndarray] = []
        plat_results = []
        for idx, strat in enumerate(strategies):
            sim_res = plat.run(df, intents_map[strat.name], seed=seed + idx)
            perf = compute_performance_summary(sim_res, is_end=is_end, bars_per_year=bars_per_year)
            mat_cols.append(sim_res.returns)
            plat_results.append((strat, sim_res, perf))

        ret_mat = np.column_stack(mat_cols)
        return_matrices[plat.name] = ret_mat

        # Cross-sectional per-bar Sharpe variance per archetype for exact DSR
        arch_pb_srs: dict[str, list[float]] = {"Type A": [], "Type B": [], "Type C": []}
        for strat, sim_res, _ in plat_results:
            arch_pb_srs[strat.archetype].append(per_bar_sharpe(sim_res.returns))

        for strat, sim_res, perf in plat_results:
            trial_var = getattr(strat, "trial_per_bar_sr_var", None)
            if strat.archetype == "Type C":
                n_tr = 1
                dsr_out = deflated_sharpe_ratio(sim_res.returns, n_trials=n_tr)
            elif strat.archetype == "Type A":
                n_tr = 20
                dsr_out = deflated_sharpe_ratio(
                    sim_res.returns,
                    n_trials=n_tr,
                    trial_per_bar_sharpes=np.asarray(arch_pb_srs["Type A"]),
                )
            else:
                n_tr = max(20, strat.n_trials_searched)
                dsr_out = deflated_sharpe_ratio(
                    sim_res.returns,
                    n_trials=n_tr,
                    trial_sharpe_variance=trial_var,
                    trial_per_bar_sharpes=np.asarray(arch_pb_srs["Type B"]),
                )

            rows.append(
                {
                    "dataset": dataset_name,
                    "platform": plat.name,
                    "strategy": strat.name,
                    "archetype": strat.archetype,
                    "subtype": strat.subtype,
                    "n_trials": n_tr,
                    "dsr": dsr_out["dsr"],
                    "psr": dsr_out["psr"],
                    **perf,
                }
            )

    per_strat_df = pd.DataFrame(rows)

    # Archetype summary table
    archetype_df = (
        per_strat_df.groupby(["dataset", "platform", "archetype"], sort=False)
        .agg(
            mean_is_sharpe=("is_sharpe", "mean"),
            mean_oos_sharpe=("oos_sharpe", "mean"),
            mean_full_sharpe=("full_sharpe", "mean"),
            mean_sharpe_gap=("sharpe_gap", "mean"),
            mean_retention=("retention_ratio", "mean"),
            mean_max_dd=("full_max_dd", "mean"),
            mean_win_rate=("oos_win_rate", "mean"),
            mean_turnover=("mean_turnover", "mean"),
            mean_dsr=("dsr", "mean"),
            dsr_pass_rate=("dsr", lambda s: float(np.mean(s >= METRIC_CFG.dsr_significance_level))),
            mean_cost_bps=("avg_cost_bps", "mean"),
            mean_runtime_ms=("runtime_ms", "mean"),
        )
        .reset_index()
    )

    # Baseline Naive anchors for POPS score
    naive_name = platforms[0].name
    naive_sub = per_strat_df[per_strat_df["platform"] == naive_name]
    naive_b_is = float(naive_sub[naive_sub["archetype"] == "Type B"]["is_sharpe"].mean())
    naive_c_oos = float(naive_sub[naive_sub["archetype"] == "Type C"]["oos_sharpe"].mean())

    # Platform leaderboard
    lb_rows: list[dict[str, Any]] = []
    for plat in platforms:
        sub = per_strat_df[per_strat_df["platform"] == plat.name]
        sub_a = sub[sub["archetype"] == "Type A"]
        sub_b = sub[sub["archetype"] == "Type B"]
        sub_c = sub[sub["archetype"] == "Type C"]

        pops = compute_pops_score(
            type_a_is=sub_a["is_sharpe"].to_numpy(),
            type_a_oos=sub_a["oos_sharpe"].to_numpy(),
            type_b_is=sub_b["is_sharpe"].to_numpy(),
            type_b_oos=sub_b["oos_sharpe"].to_numpy(),
            type_c_is=sub_c["is_sharpe"].to_numpy(),
            type_c_oos=sub_c["oos_sharpe"].to_numpy(),
            naive_type_b_is_mean=naive_b_is,
            naive_type_c_oos_mean=naive_c_oos,
        )

        # Platform-level CSCV PBO across the full 60-strategy universe
        cscv_all = compute_cscv_pbo(
            return_matrices[plat.name],
            n_blocks=METRIC_CFG.cscv_n_blocks,
            bars_per_year=bars_per_year,
        )
        # Positive-selection IS-OOS Sharpe Gap: average gap among strategies passing IS > 0.5
        # (falls back to Type B+C gap if none pass)
        selected_is = sub[sub["is_sharpe"] > 0.5]
        if len(selected_is) > 0:
            selected_gap = float(selected_is["sharpe_gap"].mean())
        else:
            selected_gap = float(sub_c["sharpe_gap"].mean())

        lb_rows.append(
            {
                "dataset": dataset_name,
                "platform": plat.name,
                "type_a_is_sharpe": float(sub_a["is_sharpe"].mean()),
                "type_a_oos_sharpe": float(sub_a["oos_sharpe"].mean()),
                "type_b_is_sharpe": float(sub_b["is_sharpe"].mean()),
                "type_b_oos_sharpe": float(sub_b["oos_sharpe"].mean()),
                "type_c_is_sharpe": float(sub_c["is_sharpe"].mean()),
                "type_c_oos_sharpe": float(sub_c["oos_sharpe"].mean()),
                "selected_is_oos_gap": selected_gap,
                "type_b_is_oos_gap": float(sub_b["sharpe_gap"].mean()),
                "platform_pbo": cscv_all.pbo,
                "cscv_is_oos_gap": cscv_all.mean_is_oos_gap,
                "mean_dsr_type_c": float(sub_c["dsr"].mean()),
                "mean_dsr_type_b": float(sub_b["dsr"].mean()),
                "dsr_separation": float(sub_c["dsr"].mean() - sub_b["dsr"].mean()),
                "pops_score": pops.pops_score,
                "pops_b_rejection": pops.type_b_rejection,
                "pops_a_suppression": pops.type_a_suppression,
                "pops_c_preservation": pops.type_c_preservation,
                "pops_rank_score": pops.rank_correlation_score,
                "spearman_is_oos_rho": pops.spearman_is_oos_rho,
                "mean_runtime_ms": float(sub["runtime_ms"].mean()),
            }
        )

    leaderboard_df = pd.DataFrame(lb_rows)
    return per_strat_df, archetype_df, leaderboard_df, return_matrices


def run_rq1(
    include_real_data: bool = True,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute full RQ1 platform comparison on Synthetic L1 + real market tickers."""
    platforms = build_platform_suite()

    # 1. Controlled Synthetic L1 benchmark (all 5 platforms)
    df_syn = generate_synthetic_lob()
    syn_per_strat, syn_arch, syn_lb, syn_ret_mats = evaluate_dataset_across_platforms(
        df_syn, platforms=platforms, seed=GLOBAL_SEED
    )

    # 2. Real market validation (SPY, QQQ, BTC-USD, ETH-USD)
    # Run all 5 platforms on primary validation tickers (SPY, BTC-USD) and
    # Naive / Mid-Fidelity / Full-Fidelity across QQQ and ETH-USD for speed & breadth
    real_arch_list: list[pd.DataFrame] = [syn_arch]
    real_lb_list: list[pd.DataFrame] = [syn_lb]

    if include_real_data:
        real_datasets = load_all_real_datasets()
        fast_platforms = [platforms[0], platforms[3], platforms[4]]
        for ticker, df_real in real_datasets.items():
            use_plats = platforms if ticker in ("SPY", "BTC-USD") else fast_platforms
            _, arch_r, lb_r, _ = evaluate_dataset_across_platforms(
                df_real, platforms=use_plats, seed=GLOBAL_SEED
            )
            real_arch_list.append(arch_r)
            real_lb_list.append(lb_r)

    all_arch_df = pd.concat(real_arch_list, ignore_index=True)
    all_lb_df = pd.concat(real_lb_list, ignore_index=True)

    if save_outputs:
        syn_per_strat.to_csv(TABLES_DIR / "rq1_per_strategy_metrics.csv", index=False)
        syn_arch.to_csv(TABLES_DIR / "rq1_synthetic_archetype_summary.csv", index=False)
        syn_lb.to_csv(TABLES_DIR / "rq1_platform_leaderboard.csv", index=False)
        all_arch_df.to_csv(TABLES_DIR / "rq1_real_vs_synthetic_archetypes.csv", index=False)
        all_lb_df.to_csv(TABLES_DIR / "rq1_real_vs_synthetic_leaderboard.csv", index=False)

        with open(TABLES_DIR / "rq1_platform_leaderboard.json", "w", encoding="utf-8") as f:
            json.dump(syn_lb.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq1_real_vs_synthetic_leaderboard.json", "w", encoding="utf-8") as f:
            json.dump(all_lb_df.to_dict(orient="records"), f, indent=2)

    return {
        "synthetic_df": df_syn,
        "per_strategy": syn_per_strat,
        "synthetic_archetypes": syn_arch,
        "platform_leaderboard": syn_lb,
        "all_archetypes": all_arch_df,
        "all_leaderboards": all_lb_df,
        "return_matrices": syn_ret_mats,
    }


if __name__ == "__main__":
    out = run_rq1(include_real_data=True, save_outputs=True)
    print("\n=== RQ1: SYNTHETIC PLATFORM LEADERBOARD ===")
    print(out["platform_leaderboard"].to_string(index=False))
