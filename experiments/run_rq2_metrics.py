"""RQ2: Overfitting Detection Metrics (CSCV PBO, DSR, CPCV vs WFV) & POPS Validation.

Analyzes:
  1. Exact CSCV PBO (S=12 -> 924 splits) and full logit distributions across
     Type A (Random), Type B (Overfit: Grid-Mined & All), and Type C (Robust).
  2. Deflated Sharpe Ratio (DSR) discrimination power (Type C retention vs
     Type A/B rejection).
  3. Purged & Embargoed CPCV vs Rolling Walk-Forward Validation (WFV).
  4. POPS composite score validation across platforms plus a degenerate
     "Excessive-Cost" stress test confirming POPS penalizes signal destruction.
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

from config import GLOBAL_SEED, METRIC_CFG, SIM_CFG, TABLES_DIR, SimulatorConfig
from experiments.run_rq1_platforms import build_strategy_universe
from src.data.synthetic_lob import generate_synthetic_lob
from src.engine.fidelity_models import FidelityFlags
from src.engine.simulator import run_event_driven_simulation
from src.metrics.composite_score import compute_pops_score
from src.metrics.overfitting import (
    compute_cpcv_purged,
    compute_cscv_pbo,
    compute_walk_forward_validation,
    deflated_sharpe_ratio,
)
from src.metrics.performance import annualized_sharpe, per_bar_sharpe
from src.platforms.adapters import EventDrivenPlatformAdapter


def run_rq2(
    df_syn: pd.DataFrame | None = None,
    return_matrices: dict[str, np.ndarray] | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute RQ2 overfitting metric discrimination and POPS validation experiments."""
    df = df_syn if df_syn is not None else generate_synthetic_lob()
    bars_per_year = int(df.attrs.get("bars_per_year", 1512))
    strategies, intents_map, is_end, _ = build_strategy_universe(df, seed=GLOBAL_SEED)

    # Naive return matrix (T x 60) — primary testbed for statistical overfitting detectors
    if return_matrices is not None and "Vectorized Naive" in return_matrices:
        naive_mat = return_matrices["Vectorized Naive"]
    else:
        naive_flags = FidelityFlags(False, False, False, False)
        naive_mat = np.column_stack(
            [
                run_event_driven_simulation(df, intents_map[s.name], naive_flags, seed=GLOBAL_SEED + i).returns
                for i, s in enumerate(strategies)
            ]
        )

    # Slices: 0..19 = Type A, 20..34 = Type B Grid, 35..39 = Type B Scalpers, 40..59 = Type C
    groups = {
        "Type A (Random)": (list(range(0, 20)), strategies[0:20]),
        "Type B (All Overfit)": (list(range(20, 40)), strategies[20:40]),
        "Type B (Grid-Mined)": (list(range(20, 35)), strategies[20:35]),
        "Type C (Robust)": (list(range(40, 60)), strategies[40:60]),
        "All 60 Strategies": (list(range(0, 60)), strategies[0:60]),
    }

    archetype_rows: list[dict[str, Any]] = []
    cpcv_wfv_rows: list[dict[str, Any]] = []
    logits_payload: dict[str, list[float]] = {}

    for group_label, (col_idx, strat_slice) in groups.items():
        sub_mat = naive_mat[:, col_idx]
        cscv = compute_cscv_pbo(
            sub_mat,
            n_blocks=METRIC_CFG.cscv_n_blocks,
            bars_per_year=bars_per_year,
        )
        cpcv = compute_cpcv_purged(
            sub_mat,
            n_blocks=METRIC_CFG.cpcv_n_blocks,
            n_test_blocks=METRIC_CFG.cpcv_n_test_blocks,
            purge_bars=METRIC_CFG.cpcv_purge_bars,
            embargo_bars=METRIC_CFG.cpcv_embargo_bars,
            bars_per_year=bars_per_year,
        )
        wfv = compute_walk_forward_validation(
            sub_mat,
            n_splits=METRIC_CFG.wfv_n_splits,
            train_fraction=0.40,
            bars_per_year=bars_per_year,
        )

        # Compute DSR per strategy in group
        pb_srs = np.array([per_bar_sharpe(sub_mat[:, j]) for j in range(sub_mat.shape[1])])
        dsr_vals: list[float] = []
        is_srs: list[float] = []
        oos_srs: list[float] = []
        for j, s in enumerate(strat_slice):
            r_col = sub_mat[:, j]
            is_srs.append(annualized_sharpe(r_col[:is_end], bars_per_year))
            oos_srs.append(annualized_sharpe(r_col[is_end:], bars_per_year))
            trial_var = getattr(s, "trial_per_bar_sr_var", None)
            if s.archetype == "Type C":
                dsr_res = deflated_sharpe_ratio(r_col, n_trials=1)
            elif s.archetype == "Type A":
                dsr_res = deflated_sharpe_ratio(r_col, n_trials=20, trial_per_bar_sharpes=pb_srs)
            else:
                dsr_res = deflated_sharpe_ratio(
                    r_col,
                    n_trials=max(20, s.n_trials_searched),
                    trial_sharpe_variance=trial_var,
                    trial_per_bar_sharpes=pb_srs,
                )
            dsr_vals.append(dsr_res["dsr"])

        dsr_arr = np.asarray(dsr_vals, dtype=np.float64)
        is_arr = np.asarray(is_srs, dtype=np.float64)
        oos_arr = np.asarray(oos_srs, dtype=np.float64)

        archetype_rows.append(
            {
                "group": group_label,
                "n_strategies": len(col_idx),
                "mean_is_sharpe": float(np.mean(is_arr)),
                "mean_oos_sharpe": float(np.mean(oos_arr)),
                "mean_is_oos_gap": float(np.mean(is_arr - oos_arr)),
                "cscv_pbo": cscv.pbo,
                "cscv_median_logit": float(np.median(cscv.logits)),
                "cscv_prob_oos_loss": cscv.prob_oos_loss,
                "cscv_mean_gap": cscv.mean_is_oos_gap,
                "mean_dsr": float(np.mean(dsr_arr)),
                "dsr_pass_95": float(np.mean(dsr_arr >= METRIC_CFG.dsr_significance_level)),
                "dsr_reject_rate": float(np.mean(dsr_arr < METRIC_CFG.dsr_significance_level)),
                "n_cscv_splits": cscv.n_splits,
            }
        )

        logits_payload[group_label] = [round(float(x), 5) for x in cscv.logits]

        for cv_res in (cpcv, wfv):
            cpcv_wfv_rows.append(
                {
                    "group": group_label,
                    "method": cv_res.method,
                    "n_splits": cv_res.n_splits,
                    "pbo": cv_res.pbo,
                    "mean_is_winner_sharpe": cv_res.mean_is_winner_sharpe,
                    "mean_oos_winner_sharpe": cv_res.mean_oos_winner_sharpe,
                    "mean_is_oos_gap": cv_res.mean_is_oos_gap,
                    "std_oos_winner_sharpe": cv_res.std_oos_winner_sharpe,
                    "prob_oos_loss": cv_res.prob_oos_loss,
                }
            )

    archetype_metrics_df = pd.DataFrame(archetype_rows)
    cpcv_vs_wfv_df = pd.DataFrame(cpcv_wfv_rows)

    # POPS score validation including degenerate "Excessive-Fee (150 bps)" stress test
    # demonstrating that POPS does not reward trivial cost-explosion engines.
    stress_cfg = SimulatorConfig(
        commission_bps=150.0,
        adverse_selection_kappa=SIM_CFG.adverse_selection_kappa,
        passive_toxic_penalty_bps=SIM_CFG.passive_toxic_penalty_bps,
        temp_impact_eta=SIM_CFG.temp_impact_eta,
        perm_impact_gamma=SIM_CFG.perm_impact_gamma,
    )
    validation_engines = [
        EventDrivenPlatformAdapter("Vectorized Naive", FidelityFlags(False, False, False, False)),
        EventDrivenPlatformAdapter("Mid-Fidelity (F+L)", FidelityFlags(False, True, True, False)),
        EventDrivenPlatformAdapter("Full-Fidelity (A+F+L+M)", FidelityFlags(True, True, True, True)),
        EventDrivenPlatformAdapter("Degenerate Extreme-Fee (150bps)", FidelityFlags(True, True, True, True), cfg=stress_cfg),
    ]

    naive_b_is = float(np.mean([annualized_sharpe(naive_mat[:is_end, i], bars_per_year) for i in range(20, 40)]))
    naive_c_oos = float(np.mean([annualized_sharpe(naive_mat[is_end:, i], bars_per_year) for i in range(40, 60)]))

    pops_rows: list[dict[str, Any]] = []
    for eng in validation_engines:
        mat = np.column_stack(
            [eng.run(df, intents_map[s.name], seed=GLOBAL_SEED + i).returns for i, s in enumerate(strategies)]
        )
        is_all = np.array([annualized_sharpe(mat[:is_end, i], bars_per_year) for i in range(60)])
        oos_all = np.array([annualized_sharpe(mat[is_end:, i], bars_per_year) for i in range(60)])
        pops = compute_pops_score(
            type_a_is=is_all[0:20],
            type_a_oos=oos_all[0:20],
            type_b_is=is_all[20:40],
            type_b_oos=oos_all[20:40],
            type_c_is=is_all[40:60],
            type_c_oos=oos_all[40:60],
            naive_type_b_is_mean=naive_b_is,
            naive_type_c_oos_mean=naive_c_oos,
        )
        pops_rows.append(
            {
                "engine": eng.name,
                "pops_score": pops.pops_score,
                "pops_v1": pops.pops_v1,
                "type_c_gate": pops.type_c_gate,
                "type_b_rejection": pops.type_b_rejection,
                "type_a_suppression": pops.type_a_suppression,
                "type_c_preservation": pops.type_c_preservation,
                "rank_correlation_score": pops.rank_correlation_score,
                "spearman_rho": pops.spearman_is_oos_rho,
                "type_b_is_mean": float(np.mean(is_all[20:40])),
                "type_c_oos_mean": float(np.mean(oos_all[40:60])),
            }
        )

    pops_val_df = pd.DataFrame(pops_rows)

    if save_outputs:
        archetype_metrics_df.to_csv(TABLES_DIR / "rq2_archetype_overfitting_metrics.csv", index=False)
        cpcv_vs_wfv_df.to_csv(TABLES_DIR / "rq2_cpcv_vs_wfv.csv", index=False)
        pops_val_df.to_csv(TABLES_DIR / "rq2_pops_validation.csv", index=False)

        with open(TABLES_DIR / "rq2_archetype_overfitting_metrics.json", "w", encoding="utf-8") as f:
            json.dump(archetype_metrics_df.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq2_cpcv_vs_wfv.json", "w", encoding="utf-8") as f:
            json.dump(cpcv_vs_wfv_df.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq2_pops_validation.json", "w", encoding="utf-8") as f:
            json.dump(pops_val_df.to_dict(orient="records"), f, indent=2)
        with open(TABLES_DIR / "rq2_cscv_logits.json", "w", encoding="utf-8") as f:
            json.dump(logits_payload, f)

    return {
        "archetype_metrics": archetype_metrics_df,
        "cpcv_vs_wfv": cpcv_vs_wfv_df,
        "pops_validation": pops_val_df,
        "cscv_logits": logits_payload,
    }


if __name__ == "__main__":
    res = run_rq2(save_outputs=True)
    print("\n=== RQ2: ARCHETYPE OVERFITTING METRICS ===")
    print(res["archetype_metrics"].to_string(index=False))
    print("\n=== RQ2: CPCV vs WFV ===")
    print(res["cpcv_vs_wfv"].to_string(index=False))
    print("\n=== RQ2: POPS VALIDATION ===")
    print(res["pops_validation"].to_string(index=False))
