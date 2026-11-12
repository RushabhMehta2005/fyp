"""Master experiment runner executing RQ1, RQ2, RQ3 and generating all 7 figures."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR, TABLES_DIR
from experiments.run_rq1_platforms import run_rq1
from experiments.run_rq2_metrics import run_rq2
from experiments.run_rq3_ablation import run_rq3
from experiments.run_rq4_ml_synthetic import run_rq4
from plotting.generate_figures import generate_all_figures


def _print_banner(title: str) -> None:
    line = "=" * 92
    print(f"\n{line}\n{title}\n{line}")


def main() -> None:
    """Execute end-to-end benchmark suite, save all tables/figures, and print summary."""
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:8.3f}")

    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # RQ1: Platform Comparison (Synthetic L1 + Real Market Data)
    # ------------------------------------------------------------------
    _print_banner("RQ1: PLATFORM COMPARISON ACROSS STRATEGY ARCHETYPES (SYNTHETIC + REAL DATA)")
    t1 = time.perf_counter()
    rq1 = run_rq1(include_real_data=True, save_outputs=True)
    print(f"RQ1 completed in {time.perf_counter() - t1:.2f}s\n")

    print("--- RQ1 Table 1A: Synthetic L1 Archetype Performance (Naive vs. Full-Fidelity & All Platforms) ---")
    arch_cols = [
        "platform",
        "archetype",
        "mean_is_sharpe",
        "mean_oos_sharpe",
        "mean_sharpe_gap",
        "mean_retention",
        "mean_max_dd",
        "mean_turnover",
        "mean_dsr",
    ]
    print(rq1["synthetic_archetypes"][arch_cols].to_string(index=False))

    print("\n--- RQ1 Table 1B: Synthetic L1 5-Platform Leaderboard ---")
    lb_cols = [
        "platform",
        "type_a_oos_sharpe",
        "type_b_is_sharpe",
        "type_b_oos_sharpe",
        "type_c_is_sharpe",
        "type_c_oos_sharpe",
        "cscv_is_oos_gap",
        "platform_pbo",
        "mean_dsr_type_c",
        "mean_dsr_type_b",
        "spearman_is_oos_rho",
        "pops_score",
    ]
    print(rq1["platform_leaderboard"][lb_cols].to_string(index=False))

    print("\n--- RQ1 Table 1C: External Validation Across Synthetic & Real Market Datasets ---")
    real_cols = [
        "dataset",
        "platform",
        "type_b_is_sharpe",
        "type_b_oos_sharpe",
        "type_c_oos_sharpe",
        "platform_pbo",
        "spearman_is_oos_rho",
        "pops_score",
    ]
    print(rq1["all_leaderboards"][real_cols].to_string(index=False))

    # ------------------------------------------------------------------
    # RQ2: Overfitting Detection Metrics (CSCV PBO, DSR, CPCV vs WFV, POPS)
    # ------------------------------------------------------------------
    _print_banner("RQ2: OVERFITTING DETECTION METRICS (CSCV PBO, DSR, CPCV vs WFV, POPS)")
    t2 = time.perf_counter()
    rq2 = run_rq2(
        df_syn=rq1["synthetic_df"],
        return_matrices=rq1["return_matrices"],
        save_outputs=True,
    )
    print(f"RQ2 completed in {time.perf_counter() - t2:.2f}s\n")

    print("--- RQ2 Table 2A: Exact CSCV PBO (S=12, 924 splits) & Deflated Sharpe Ratio (DSR) ---")
    print(rq2["archetype_metrics"].to_string(index=False))

    print("\n--- RQ2 Table 2B: Purged & Embargoed CPCV vs. Rolling Walk-Forward Validation (WFV) ---")
    print(rq2["cpcv_vs_wfv"].to_string(index=False))

    print("\n--- RQ2 Table 2C: POPS Composite Score Validation & Extreme-Fee Stress Test ---")
    print(rq2["pops_validation"].to_string(index=False))

    # ------------------------------------------------------------------
    # RQ3: Full 2^4 = 16 Factorial Ablation, Shapley Attribution & MVSF Frontier
    # ------------------------------------------------------------------
    _print_banner("RQ3: 16-CONFIG FACTORIAL ABLATION, SHAPLEY IMPORTANCE & MVSF PARETO FRONTIER")
    t3 = time.perf_counter()
    rq3 = run_rq3(df_syn=rq1["synthetic_df"], save_outputs=True)
    print(f"RQ3 completed in {time.perf_counter() - t3:.2f}s\n")

    print("--- RQ3 Table 3A: All 16 (A, F, L, M) Configurations Ranked by POPS Score ---")
    ab_cols = [
        "config",
        "n_modules",
        "complexity_cost",
        "type_b_is_sharpe",
        "type_b_scalp_is_sharpe",
        "type_c_oos_sharpe",
        "type_c_preservation_pct",
        "overfitting_reduction_pct",
        "platform_pbo",
        "pops_score",
    ]
    print(rq3["ablation_16"][ab_cols].to_string(index=False))

    print("\n--- RQ3 Table 3B: Exact Game-Theoretic Shapley Feature Importance ---")
    print(rq3["shapley_importance"].to_string(index=False))

    print("\n--- RQ3 Table 3C: Minimum Viable Simulation Fidelity (MVSF) Pareto Frontier ---")
    pf_cols = [
        "config",
        "n_modules",
        "complexity_cost",
        "mean_runtime_ms",
        "overfitting_reduction_pct",
        "platform_pbo",
        "pops_score",
        "is_pareto",
    ]
    pareto_only = rq3["pareto_frontier"][rq3["pareto_frontier"]["is_pareto"]]
    print(pareto_only[pf_cols].to_string(index=False))

    # ------------------------------------------------------------------
    # RQ4: ML Overfitting & Generative Synthetic Market Path Validation
    # ------------------------------------------------------------------
    _print_banner("RQ4: ML OVERFITTING & GENERATIVE SYNTHETIC PATH VALIDATION (2x2 DEFENSE MATRIX)")
    t4_rq = time.perf_counter()
    rq4 = run_rq4(df_syn=rq1["synthetic_df"], n_synthetic_paths=30, include_real_validation=True, save_outputs=True)
    print(f"RQ4 completed in {time.perf_counter() - t4_rq:.2f}s (TimeSeriesVAE train={rq4['vae_train_seconds']:.2f}s)\n")

    print("--- RQ4 Table 4A: Generative Stylized Facts Verification (Historical vs. VAE vs. Bootstrap) ---")
    print(rq4["stylized_facts"].to_string(index=False))

    print("\n--- RQ4 Table 4B: ML & Rule-Based Archetype Breakdown (Synthetic L1) ---")
    ml_cols = [
        "category",
        "n_strategies",
        "mean_turnover",
        "naive_is_sharpe",
        "naive_oos_sharpe",
        "full_is_sharpe",
        "full_oos_sharpe",
        "vae_full_med_sr",
        "boot_full_med_sr",
        "cscv_pbo",
    ]
    print(rq4["ml_breakdown"][ml_cols].to_string(index=False))

    print("\n--- RQ4 Table 4C: 2x2 Defense Matrix (Microstructure Fidelity vs. Generative Synthetic Paths) ---")
    dm_cols = [
        "quadrant",
        "defense",
        "fpr_type_a",
        "fpr_type_b_grid",
        "fpr_type_b_scalpers",
        "fpr_type_b_ml_high_turn",
        "fpr_type_b_ml_low_turn",
        "tpr_type_c",
        "overfitting_reduction_pct",
        "f1_score",
        "balanced_accuracy",
    ]
    print(rq4["defense_matrix"][dm_cols].to_string(index=False))

    print("\n--- RQ4 Table 4D: Real-Market ML Overfitting Validation (Synthetic L1, SPY, BTC-USD) ---")
    print(rq4["real_market_ml"].to_string(index=False))

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    _print_banner("PUBLICATION-GRADE 300-DPI FIGURE GENERATION")
    t4 = time.perf_counter()
    fig_paths = generate_all_figures(TABLES_DIR, FIGURES_DIR)
    print(f"Generated {len(fig_paths)} figures in {time.perf_counter() - t4:.2f}s:")
    for fp in fig_paths:
        print(f"  [OK] {fp.name} ({fp.stat().st_size / 1024:.1f} KB)")

    total_elapsed = time.perf_counter() - t_start
    _print_banner(f"ALL BENCHMARK EXPERIMENTS COMPLETED IN {total_elapsed:.2f}s")


if __name__ == "__main__":
    main()
