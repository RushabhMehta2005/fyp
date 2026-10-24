"""RQ3: Full 2^4 = 16 Factorial Microstructure Ablation, Shapley Importance & MVSF Pareto Frontier.

Evaluates every combination of (Adverse Selection A, Fill Probability F,
Latency Injection L, Market Impact M) across all 60 strategies, computes exact
game-theoretic Shapley feature importances, identifies the Minimum Viable
Simulation Fidelity (MVSF) Pareto frontier, and extracts progressive equity
curve collapse trajectories for representative Type B vs Type C strategies.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import GLOBAL_SEED, METRIC_CFG, TABLES_DIR
from experiments.run_rq1_platforms import build_strategy_universe
from src.data.synthetic_lob import generate_synthetic_lob
from src.engine.fidelity_models import FidelityFlags
from src.engine.simulator import run_event_driven_simulation
from src.metrics.composite_score import compute_pops_score
from src.metrics.overfitting import compute_cscv_pbo
from src.metrics.performance import annualized_sharpe


def compute_exact_shapley(
    value_by_subset: dict[frozenset[str], float],
    features: tuple[str, ...] = ("A", "F", "L", "M"),
) -> dict[str, float]:
    """Compute exact cooperative-game Shapley value for each feature in `features`.

    Formula:
        phi_i = sum_{S subset N\\{i}} [ |S|! (|N|-|S|-1)! / |N|! ] * (v(S U {i}) - v(S))
    """
    n = len(features)
    n_fact = math.factorial(n)
    shapley: dict[str, float] = {}

    for feat in features:
        others = [f for f in features if f != feat]
        phi = 0.0
        for r in range(len(others) + 1):
            weight = (math.factorial(r) * math.factorial(n - r - 1)) / n_fact
            for subset_tuple in itertools.combinations(others, r):
                s_set = frozenset(subset_tuple)
                s_with = s_set | {feat}
                phi += weight * (value_by_subset[s_with] - value_by_subset[s_set])
        shapley[feat] = float(phi)
    return shapley


def compute_pareto_frontier(
    df: pd.DataFrame,
    cost_col: str = "complexity_cost",
    benefit_col: str = "pops_score",
) -> pd.DataFrame:
    """Identify non-dominated (Pareto-optimal) configurations: lower cost, higher benefit."""
    ordered = df.sort_values([cost_col, benefit_col], ascending=[True, False]).reset_index(drop=True)
    pareto_mask: list[bool] = []
    best_benefit = -np.inf
    for _, row in ordered.iterrows():
        val = float(row[benefit_col])
        if val > best_benefit + 1e-9:
            pareto_mask.append(True)
            best_benefit = val
        else:
            pareto_mask.append(False)
    ordered["is_pareto"] = pareto_mask
    return ordered


def run_rq3(
    df_syn: pd.DataFrame | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute RQ3 16-config factorial ablation, Shapley attribution, and MVSF frontier."""
    df = df_syn if df_syn is not None else generate_synthetic_lob()
    bars_per_year = int(df.attrs.get("bars_per_year", 1512))
    strategies, intents_map, is_end, _ = build_strategy_universe(df, seed=GLOBAL_SEED)

    # Relative implementation & runtime complexity weights for each microstructure module
    # (A: toxic flow model, F: L1 queue/depth tracking, L: event-queue latency, M: impact state)
    module_complexity = {"A": 1.4, "F": 1.2, "L": 0.9, "M": 1.0}

    # Evaluate all 16 combinations of (A, F, L, M)
    raw_records: list[dict[str, Any]] = []
    naive_b_is_mean = 0.0
    naive_c_oos_mean = 0.0
    naive_b_scalp_is = 0.0

    # Run None first to establish naive baseline anchors
    configs: list[FidelityFlags] = [
        FidelityFlags(
            adverse_selection=bool(a),
            fill_probability=bool(f),
            latency_injection=bool(l),
            market_impact=bool(m),
        )
        for a, f, l, m in itertools.product((0, 1), repeat=4)
    ]

    cached_is_oos: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for cfg_flags in configs:
        ret_cols: list[np.ndarray] = []
        runtimes: list[float] = []
        for i, strat in enumerate(strategies):
            sim = run_event_driven_simulation(
                df=df,
                intents=intents_map[strat.name],
                flags=cfg_flags,
                seed=GLOBAL_SEED + i,
                platform_name=cfg_flags.label,
            )
            ret_cols.append(sim.returns)
            runtimes.append(sim.runtime_ms)

        ret_mat = np.column_stack(ret_cols)
        is_srs = np.array([annualized_sharpe(ret_mat[:is_end, j], bars_per_year) for j in range(60)])
        oos_srs = np.array([annualized_sharpe(ret_mat[is_end:, j], bars_per_year) for j in range(60)])
        cached_is_oos[cfg_flags.label] = (is_srs, oos_srs, ret_mat, float(np.mean(runtimes)))

        if cfg_flags.bitmask == 0:
            naive_b_is_mean = float(np.mean(is_srs[20:40]))
            naive_c_oos_mean = float(np.mean(oos_srs[40:60]))
            naive_b_scalp_is = float(np.mean(is_srs[35:40]))

    # Compute full metrics for all 16 configs
    v_b_reduction: dict[frozenset[str], float] = {}
    v_pops: dict[frozenset[str], float] = {}
    v_scalp_reduction: dict[frozenset[str], float] = {}
    v_pbo_reduction: dict[frozenset[str], float] = {}

    naive_pbo = compute_cscv_pbo(
        cached_is_oos["None"][2], n_blocks=METRIC_CFG.cscv_n_blocks, bars_per_year=bars_per_year
    ).pbo

    for cfg_flags in configs:
        is_srs, oos_srs, ret_mat, mean_rt_ms = cached_is_oos[cfg_flags.label]
        pops = compute_pops_score(
            type_a_is=is_srs[0:20],
            type_a_oos=oos_srs[0:20],
            type_b_is=is_srs[20:40],
            type_b_oos=oos_srs[20:40],
            type_c_is=is_srs[40:60],
            type_c_oos=oos_srs[40:60],
            naive_type_b_is_mean=naive_b_is_mean,
            naive_type_c_oos_mean=naive_c_oos_mean,
        )
        pbo = compute_cscv_pbo(
            ret_mat, n_blocks=METRIC_CFG.cscv_n_blocks, bars_per_year=bars_per_year
        ).pbo

        b_is = float(np.mean(is_srs[20:40]))
        b_grid_is = float(np.mean(is_srs[20:35]))
        b_scalp_is = float(np.mean(is_srs[35:40]))
        c_oos = float(np.mean(oos_srs[40:60]))

        # Overfitting reduction: delta in inflated Type B IS Sharpe eliminated vs Naive
        b_sharpe_drop = float(naive_b_is_mean - b_is)
        # Normalized overfitting reduction index (0% = Naive, 100% = Full AFLM)
        scalp_drop = float(naive_b_scalp_is - b_scalp_is)
        pbo_drop = float(naive_pbo - pbo)

        active_set = frozenset(
            k
            for k, enabled in (
                ("A", cfg_flags.adverse_selection),
                ("F", cfg_flags.fill_probability),
                ("L", cfg_flags.latency_injection),
                ("M", cfg_flags.market_impact),
            )
            if enabled
        )
        v_b_reduction[active_set] = b_sharpe_drop
        v_pops[active_set] = pops.pops_score
        v_scalp_reduction[active_set] = scalp_drop
        v_pbo_reduction[active_set] = pbo_drop

        # Engineering + simulation complexity index (1.0 base + module weights)
        complexity_cost = 1.0 + sum(module_complexity[k] for k in active_set)

        raw_records.append(
            {
                "config": cfg_flags.label,
                "A": int(cfg_flags.adverse_selection),
                "F": int(cfg_flags.fill_probability),
                "L": int(cfg_flags.latency_injection),
                "M": int(cfg_flags.market_impact),
                "n_modules": cfg_flags.n_enabled,
                "complexity_cost": round(complexity_cost, 2),
                "mean_runtime_ms": mean_rt_ms,
                "type_a_is_sharpe": float(np.mean(is_srs[0:20])),
                "type_b_is_sharpe": b_is,
                "type_b_oos_sharpe": float(np.mean(oos_srs[20:40])),
                "type_b_grid_is_sharpe": b_grid_is,
                "type_b_scalp_is_sharpe": b_scalp_is,
                "type_c_is_sharpe": float(np.mean(is_srs[40:60])),
                "type_c_oos_sharpe": c_oos,
                "type_c_preservation_pct": float(100.0 * c_oos / max(naive_c_oos_mean, 1e-6)),
                "type_b_sharpe_drop": b_sharpe_drop,
                "platform_pbo": pbo,
                "pops_score": pops.pops_score,
                "spearman_rho": pops.spearman_is_oos_rho,
            }
        )

    ablation_df = pd.DataFrame(raw_records)
    full_drop = float(ablation_df.loc[ablation_df["config"] == "A+F+L+M", "type_b_sharpe_drop"].iloc[0])
    ablation_df["overfitting_reduction_pct"] = (
        100.0 * ablation_df["type_b_sharpe_drop"] / max(full_drop, 1e-6)
    )
    ablation_df = ablation_df.sort_values("pops_score", ascending=False).reset_index(drop=True)

    # Exact Shapley values for A, F, L, M
    shap_drop = compute_exact_shapley(v_b_reduction)
    shap_pops = compute_exact_shapley(v_pops)
    shap_scalp = compute_exact_shapley(v_scalp_reduction)
    shap_pbo = compute_exact_shapley(v_pbo_reduction)

    tot_drop = sum(max(0.0, v) for v in shap_drop.values()) or 1.0
    tot_pops = sum(max(0.0, v) for v in shap_pops.values()) or 1.0
    tot_scalp = sum(max(0.0, v) for v in shap_scalp.values()) or 1.0

    feature_names = {
        "A": "Adverse Selection (A)",
        "F": "Fill Probability (F)",
        "L": "Latency Injection (L)",
        "M": "Market Impact (M)",
    }
    shapley_rows: list[dict[str, Any]] = []
    for k in ("A", "F", "L", "M"):
        # Solo effect (adding feature k to None)
        solo_drop = v_b_reduction[frozenset({k})] - v_b_reduction[frozenset()]
        solo_pops = v_pops[frozenset({k})] - v_pops[frozenset()]
        shapley_rows.append(
            {
                "feature_code": k,
                "feature_name": feature_names[k],
                "shapley_type_b_drop": shap_drop[k],
                "shapley_type_b_pct": 100.0 * max(0.0, shap_drop[k]) / tot_drop,
                "shapley_scalper_drop": shap_scalp[k],
                "shapley_scalper_pct": 100.0 * max(0.0, shap_scalp[k]) / tot_scalp,
                "shapley_pops_gain": shap_pops[k],
                "shapley_pops_pct": 100.0 * max(0.0, shap_pops[k]) / tot_pops,
                "shapley_pbo_reduction": shap_pbo[k],
                "solo_type_b_drop": solo_drop,
                "solo_pops_gain": solo_pops,
            }
        )
    shapley_df = (
        pd.DataFrame(shapley_rows)
        .sort_values("shapley_type_b_pct", ascending=False)
        .reset_index(drop=True)
    )

    # Minimum Viable Simulation Fidelity (MVSF) Pareto frontier (POPS vs Complexity)
    pareto_df = compute_pareto_frontier(ablation_df, cost_col="complexity_cost", benefit_col="pops_score")

    # Progressive Equity Curve Collapse: Representative Type B (Overfit) vs Type C (Robust)
    # Pick the top IS Type B grid/scalper strategy and top Type C strategy on Naive
    naive_is = cached_is_oos["None"][0]
    naive_oos = cached_is_oos["None"][1]
    rep_b_idx = 20 + int(np.argmax(naive_is[20:40]))
    # Prefer a representative Type B strategy with strong naive IS and clear OOS collapse
    rep_b_candidates = list(range(20, 40))
    rep_b_idx = max(rep_b_candidates, key=lambda idx: float(naive_is[idx] - 0.5 * naive_oos[idx]))
    # Pick a representative Type C strategy with balanced strong IS and OOS Sharpe
    rep_c_candidates = list(range(40, 60))
    rep_c_idx = max(rep_c_candidates, key=lambda idx: float(min(naive_is[idx], naive_oos[idx])))

    rep_b = strategies[rep_b_idx]
    rep_c = strategies[rep_c_idx]

    progressive_stages = [
        ("None (Naive)", FidelityFlags(False, False, False, False)),
        ("+L", FidelityFlags(False, False, True, False)),
        ("+L+F", FidelityFlags(False, True, True, False)),
        ("+L+F+M", FidelityFlags(False, True, True, True)),
        ("+L+F+M+A (Full)", FidelityFlags(True, True, True, True)),
    ]

    eq_data: dict[str, Any] = {
        "timestamp": df.index.astype(str).to_numpy(),
        "bar": np.arange(len(df)),
        "is_end": is_end,
        "rep_b_name": rep_b.name,
        "rep_c_name": rep_c.name,
    }
    eq_df_cols: dict[str, Any] = {"timestamp": df.index}
    for stage_label, st_flags in progressive_stages:
        sim_b = run_event_driven_simulation(df, intents_map[rep_b.name], st_flags, seed=GLOBAL_SEED + rep_b_idx)
        sim_c = run_event_driven_simulation(df, intents_map[rep_c.name], st_flags, seed=GLOBAL_SEED + rep_c_idx)
        eq_df_cols[f"B__{stage_label}"] = sim_b.equity_curve
        eq_df_cols[f"C__{stage_label}"] = sim_c.equity_curve

    equity_collapse_df = pd.DataFrame(eq_df_cols)

    if save_outputs:
        ablation_df.to_csv(TABLES_DIR / "rq3_ablation_16_configs.csv", index=False)
        shapley_df.to_csv(TABLES_DIR / "rq3_shapley_importance.csv", index=False)
        pareto_df.to_csv(TABLES_DIR / "rq3_pareto_frontier.csv", index=False)
        equity_collapse_df.to_csv(TABLES_DIR / "rq3_equity_collapse.csv", index=False)

        with open(TABLES_DIR / "rq3_ablation_16_configs.json", "w", encoding="utf-8") as f:
            json.dump(ablation_df.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq3_shapley_importance.json", "w", encoding="utf-8") as f:
            json.dump(shapley_df.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq3_pareto_frontier.json", "w", encoding="utf-8") as f:
            json.dump(pareto_df.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq3_equity_collapse_meta.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "is_end": is_end,
                    "rep_b_name": rep_b.name,
                    "rep_b_subtype": rep_b.subtype,
                    "rep_c_name": rep_c.name,
                    "rep_c_subtype": rep_c.subtype,
                    "stages": [s[0] for s in progressive_stages],
                },
                f,
                indent=2,
            )

    return {
        "ablation_16": ablation_df,
        "shapley_importance": shapley_df,
        "pareto_frontier": pareto_df,
        "equity_collapse": equity_collapse_df,
        "rep_b_name": rep_b.name,
        "rep_c_name": rep_c.name,
        "is_end": is_end,
    }


if __name__ == "__main__":
    res = run_rq3(save_outputs=True)
    print("\n=== RQ3: 16-CONFIG FACTORIAL ABLATION (RANKED BY POPS) ===")
    print(res["ablation_16"][["config", "n_modules", "type_b_is_sharpe", "type_c_oos_sharpe", "overfitting_reduction_pct", "platform_pbo", "pops_score"]].to_string(index=False))
    print("\n=== RQ3: EXACT SHAPLEY FEATURE IMPORTANCE ===")
    print(res["shapley_importance"].to_string(index=False))
