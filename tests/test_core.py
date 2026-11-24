"""Core unit tests verifying causality, exact overfitting math, fidelity monotonicity, and platform adapters."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import GLOBAL_SEED, SIM_CFG, SimulatorConfig
from experiments.run_rq1_platforms import build_strategy_universe
from experiments.run_rq3_ablation import compute_exact_shapley
from experiments.run_rq4_ml_synthetic import run_rq4
from src.data.synthetic_lob import INTERNAL_COLUMNS, generate_synthetic_lob, strip_internal_columns
from src.data.synthetic_paths import (
    BlockBootstrapGenerator,
    TimeSeriesVAE,
    verify_stylized_facts,
)
from src.engine.fidelity_models import FidelityFlags
from src.engine.simulator import run_event_driven_simulation
from src.metrics.composite_score import compute_pops_score
from src.metrics.overfitting import (
    EULER_MASCHERONI,
    compute_cpcv_purged,
    compute_cscv_pbo,
    compute_walk_forward_validation,
    deflated_sharpe_ratio,
    expected_max_sharpe,
)
from src.metrics.performance import annualized_sharpe
from src.platforms.adapters import EventDrivenPlatformAdapter, build_platform_suite
from src.strategies.ml_features import build_causal_ml_features, build_core_macro_features
from src.strategies.type_b_ml import build_type_b_ml_strategies


@pytest.fixture(scope="module")
def synthetic_bundle():
    """Shared deterministic synthetic L1 dataset and 60-strategy universe."""
    df = generate_synthetic_lob()
    strategies, intents_map, is_end, meta_b = build_strategy_universe(df, seed=GLOBAL_SEED)
    return df, strategies, intents_map, is_end, meta_b


def test_internal_columns_stripped(synthetic_bundle) -> None:
    """Strategies must never receive simulator-only internal toxicity columns."""
    df, _, _, _, _ = synthetic_bundle
    pub = strip_internal_columns(df)
    for col in INTERNAL_COLUMNS:
        assert col in df.columns
        assert col not in pub.columns


def test_no_lookahead_bias_all_strategies(synthetic_bundle) -> None:
    """Verify bit-for-bit causality: future price shocks cannot alter past intents."""
    df, strategies, intents_map, is_end, _ = synthetic_bundle
    cutoff = is_end + 250  # Strictly after IS fitting window

    # Perturb every public market column strictly after `cutoff`
    df_perturbed = df.copy()
    rng = np.random.default_rng(999)
    n_after = len(df) - (cutoff + 1)
    shock = np.exp(rng.normal(0.0, 0.25, size=n_after))
    for col in ("open", "high", "low", "close", "mid", "bid", "ask"):
        df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc(col)] *= shock
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("volatility")] *= 3.0
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("latent_alpha")] = rng.standard_normal(n_after)

    for strat in strategies:
        orig = intents_map[strat.name]
        pert = strat.generate_intents(df_perturbed)
        np.testing.assert_allclose(
            orig.target_position[: cutoff + 1],
            pert.target_position[: cutoff + 1],
            rtol=0.0,
            atol=1e-12,
            err_msg=f"Lookahead bias detected in {strat.name} target_position!",
        )
        np.testing.assert_array_equal(
            orig.order_type[: cutoff + 1],
            pert.order_type[: cutoff + 1],
            err_msg=f"Lookahead bias detected in {strat.name} order_type!",
        )


def test_naive_archetype_behavior(synthetic_bundle) -> None:
    """Verify naive simulation exhibits classic Type A/B/C empirical properties."""
    df, strategies, intents_map, is_end, _ = synthetic_bundle
    bpy = int(df.attrs["bars_per_year"])
    naive = FidelityFlags(False, False, False, False)

    sr_by_arch: dict[str, tuple[list[float], list[float]]] = {
        "Type A": ([], []),
        "Type B": ([], []),
        "Type C": ([], []),
    }
    for i, s in enumerate(strategies):
        res = run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + i)
        sr_by_arch[s.archetype][0].append(annualized_sharpe(res.returns[:is_end], bpy))
        sr_by_arch[s.archetype][1].append(annualized_sharpe(res.returns[is_end:], bpy))

    a_oos = float(np.mean(sr_by_arch["Type A"][1]))
    b_is = float(np.mean(sr_by_arch["Type B"][0]))
    b_oos = float(np.mean(sr_by_arch["Type B"][1]))
    c_is = float(np.mean(sr_by_arch["Type C"][0]))
    c_oos = float(np.mean(sr_by_arch["Type C"][1]))

    assert abs(a_oos) < 0.65, f"Expected Type A OOS Sharpe near 0, got {a_oos:.2f}"
    assert b_is > 1.5, f"Expected inflated Type B IS Sharpe > 1.5, got {b_is:.2f}"
    assert (b_is - b_oos) > 1.0, f"Expected severe Type B OOS collapse, got gap {b_is - b_oos:.2f}"
    assert c_is > 0.7 and c_oos > 0.8, f"Expected robust Type C IS/OOS > 0.7/0.8, got {c_is:.2f}/{c_oos:.2f}"


def test_cscv_pbo_math_and_properties(synthetic_bundle) -> None:
    """Verify exact S=12 CSCV math (924 splits), logit formula, and Type B > Type C PBO."""
    rng = np.random.default_rng(123)
    # 1. Pure noise matrix -> PBO near 0.5
    noise_mat = rng.normal(0.0, 0.01, size=(1200, 15))
    res_noise = compute_cscv_pbo(noise_mat, n_blocks=12, bars_per_year=252)
    assert res_noise.n_splits == math.comb(12, 6) == 924
    assert len(res_noise.logits) == 924
    expected_logits = np.log(res_noise.omegas / (1.0 - res_noise.omegas))
    np.testing.assert_allclose(res_noise.logits, expected_logits, rtol=1e-12, atol=1e-12)
    assert abs(res_noise.pbo - float(np.mean(res_noise.logits <= 0.0))) < 1e-12
    assert 0.25 <= res_noise.pbo <= 0.75

    # 2. Dominant true-alpha strategy among noise -> PBO near 0
    alpha_mat = noise_mat.copy()
    alpha_mat[:, 0] = rng.normal(0.004, 0.01, size=1200)
    res_alpha = compute_cscv_pbo(alpha_mat, n_blocks=12, bars_per_year=252)
    assert res_alpha.pbo < 0.05

    # 3. Benchmark Type B (grid-mined & all) has strictly higher PBO than Type C on Naive
    df, strategies, intents_map, _, _ = synthetic_bundle
    bpy = int(df.attrs["bars_per_year"])
    naive = FidelityFlags()
    mat_b_grid = np.column_stack(
        [run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + i).returns for i, s in enumerate(strategies[20:35])]
    )
    mat_b_all = np.column_stack(
        [run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + i).returns for i, s in enumerate(strategies[20:40])]
    )
    mat_c = np.column_stack(
        [run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + i).returns for i, s in enumerate(strategies[40:60])]
    )
    pbo_b_grid = compute_cscv_pbo(mat_b_grid, n_blocks=12, bars_per_year=bpy).pbo
    pbo_b_all = compute_cscv_pbo(mat_b_all, n_blocks=12, bars_per_year=bpy).pbo
    pbo_c = compute_cscv_pbo(mat_c, n_blocks=12, bars_per_year=bpy).pbo
    assert pbo_b_grid > pbo_c + 0.25, f"Expected PBO(Type B grid) >> PBO(Type C), got {pbo_b_grid:.3f} vs {pbo_c:.3f}"
    assert pbo_b_all > pbo_c + 0.10, f"Expected PBO(Type B all) > PBO(Type C), got {pbo_b_all:.3f} vs {pbo_c:.3f}"


def test_dsr_math_and_discrimination(synthetic_bundle) -> None:
    """Verify exact Bailey & Lopez de Prado (2014) DSR formula and Type C vs A/B discrimination."""
    # Exact closed-form check for expected_max_sharpe
    n_trials = 100
    v_sr = 0.0025
    manual = np.sqrt(v_sr) * (
        (1.0 - EULER_MASCHERONI) * norm.ppf(1.0 - 1.0 / n_trials)
        + EULER_MASCHERONI * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    )
    assert abs(expected_max_sharpe(n_trials, v_sr) - manual) < 1e-12
    assert expected_max_sharpe(1, v_sr) == 0.0

    # Monotonicity in N trials: larger trial count lowers DSR
    rng = np.random.default_rng(7)
    ret = rng.normal(0.001, 0.01, size=1000)
    dsr_1 = deflated_sharpe_ratio(ret, n_trials=1, trial_sharpe_variance=0.001)["dsr"]
    dsr_10 = deflated_sharpe_ratio(ret, n_trials=10, trial_sharpe_variance=0.001)["dsr"]
    dsr_200 = deflated_sharpe_ratio(ret, n_trials=200, trial_sharpe_variance=0.001)["dsr"]
    assert dsr_1 > dsr_10 > dsr_200

    # Benchmark discrimination: DSR retains strong Type C while rejecting Type A and Type B grid
    df, strategies, intents_map, _, _ = synthetic_bundle
    naive = FidelityFlags()
    dsr_a = [
        deflated_sharpe_ratio(
            run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + i).returns,
            n_trials=20,
        )["dsr"]
        for i, s in enumerate(strategies[0:20])
    ]
    dsr_b_grid = [
        deflated_sharpe_ratio(
            run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + 20 + i).returns,
            n_trials=s.n_trials_searched,
            trial_sharpe_variance=getattr(s, "trial_per_bar_sr_var", None),
        )["dsr"]
        for i, s in enumerate(strategies[20:35])
    ]
    dsr_c = [
        deflated_sharpe_ratio(
            run_event_driven_simulation(df, intents_map[s.name], naive, seed=GLOBAL_SEED + 40 + i).returns,
            n_trials=1,
        )["dsr"]
        for i, s in enumerate(strategies[40:60])
    ]
    assert float(np.mean(dsr_c)) > 0.85, f"Expected high Type C mean DSR, got {np.mean(dsr_c):.3f}"
    assert float(np.mean(dsr_b_grid)) < 0.25, f"Expected low Type B grid mean DSR, got {np.mean(dsr_b_grid):.3f}"
    assert float(np.mean(dsr_a)) < 0.35, f"Expected low Type A mean DSR, got {np.mean(dsr_a):.3f}"


def test_fidelity_toggles_monotonically_reduce_type_b(synthetic_bundle) -> None:
    """Verify toggling A, F, L, M monotonically reduces inflated Type B Sharpe while sparing Type C."""
    df, strategies, intents_map, is_end, _ = synthetic_bundle
    bpy = int(df.attrs["bars_per_year"])

    def _mean_sr(strat_slice, flags: FidelityFlags, oos: bool = False) -> float:
        vals = []
        for i, s in enumerate(strat_slice):
            res = run_event_driven_simulation(df, intents_map[s.name], flags, seed=GLOBAL_SEED + i)
            seg = res.returns[is_end:] if oos else res.returns[:is_end]
            vals.append(annualized_sharpe(seg, bpy))
        return float(np.mean(vals))

    chain = [
        FidelityFlags(False, False, False, False),  # None
        FidelityFlags(False, False, True, False),   # +L
        FidelityFlags(False, True, True, False),    # +L+F
        FidelityFlags(False, True, True, True),     # +L+F+M
        FidelityFlags(True, True, True, True),      # +L+F+M+A
    ]
    b_chain_is = [_mean_sr(strategies[20:40], fl, oos=False) for fl in chain]
    for prev, curr in zip(b_chain_is[:-1], b_chain_is[1:]):
        assert curr < prev, f"Expected monotonic Type B IS Sharpe reduction, got chain {b_chain_is}"

    # Every individual toggle reduces Type B IS Sharpe relative to None
    base_b = b_chain_is[0]
    for single_fl in (
        FidelityFlags(True, False, False, False),
        FidelityFlags(False, True, False, False),
        FidelityFlags(False, False, True, False),
        FidelityFlags(False, False, False, True),
    ):
        assert _mean_sr(strategies[20:40], single_fl, oos=False) < base_b

    # Full-fidelity degrades Type B vastly more than low-turnover Type C
    c_naive_oos = _mean_sr(strategies[40:60], chain[0], oos=True)
    c_full_oos = _mean_sr(strategies[40:60], chain[-1], oos=True)
    b_drop = b_chain_is[0] - b_chain_is[-1]
    c_drop = c_naive_oos - c_full_oos
    assert b_drop > 4.0 * max(c_drop, 0.05), f"Expected Type B drop ({b_drop:.2f}) >> Type C drop ({c_drop:.2f})"
    assert c_full_oos > 0.7 * c_naive_oos, "Type C should retain >70% of OOS Sharpe under Full-Fidelity"


def test_cpcv_wfv_and_shapley_efficiency(synthetic_bundle) -> None:
    """Verify purged CPCV, WFV, and exact Shapley efficiency axiom."""
    rng = np.random.default_rng(55)
    m = rng.normal(0.0, 0.01, size=(1200, 10))
    cpcv = compute_cpcv_purged(m, n_blocks=12, n_test_blocks=6, purge_bars=5, embargo_bars=5, bars_per_year=252)
    wfv = compute_walk_forward_validation(m, n_splits=6, train_fraction=0.40, bars_per_year=252)
    assert cpcv.n_splits == 924
    assert wfv.n_splits == 6
    assert 0.0 <= cpcv.pbo <= 1.0
    assert 0.0 <= wfv.pbo <= 1.0

    # Exact Shapley efficiency axiom: sum(phi_i) == v(N) - v(empty)
    features = ("A", "F", "L", "M")
    values = {}
    for mask in range(16):
        s = frozenset(features[i] for i in range(4) if (mask >> i) & 1)
        values[s] = float(len(s) ** 1.4 + (0.7 if "A" in s and "F" in s else 0.0))
    phi = compute_exact_shapley(values, features=features)
    assert abs(sum(phi.values()) - (values[frozenset(features)] - values[frozenset()])) < 1e-10


def test_all_five_platforms_run_cleanly(synthetic_bundle) -> None:
    """Verify Vectorized Naive, backtrader, backtesting.py, Mid-Fidelity, and Full-Fidelity execute cleanly."""
    df, strategies, intents_map, _, _ = synthetic_bundle
    platforms = build_platform_suite()
    assert len(platforms) == 5

    sample_strat = strategies[40]  # Representative Type C strategy
    intents = intents_map[sample_strat.name]
    for plat in platforms:
        res = plat.run(df, intents, seed=GLOBAL_SEED)
        assert len(res.returns) == len(df)
        assert len(res.equity_curve) == len(df)
        assert np.all(np.isfinite(res.returns))
        assert np.all(np.isfinite(res.equity_curve))
        assert res.equity_curve[0] > 0.0


def test_no_lookahead_bias_ml_features_and_models(synthetic_bundle) -> None:
    """Verify zero lookahead in ml_features.py and type_b_ml.py (training AND inference)."""
    df, _, _, is_end, _ = synthetic_bundle

    # Perturb everything strictly inside OOS (rows >= is_end)
    df_oos_pert = df.copy()
    rng = np.random.default_rng(777)
    n_oos = len(df) - is_end
    shock = np.exp(rng.normal(0.0, 0.30, size=n_oos))
    for col in ("open", "high", "low", "close", "mid", "bid", "ask"):
        df_oos_pert.iloc[is_end:, df_oos_pert.columns.get_loc(col)] *= shock
    df_oos_pert.iloc[is_end:, df_oos_pert.columns.get_loc("volatility")] *= 2.5
    df_oos_pert.iloc[is_end:, df_oos_pert.columns.get_loc("spread_bps")] *= 2.0

    # 1. Causal feature matrices must match bit-for-bit on [:is_end]
    f_orig = build_causal_ml_features(df).to_numpy()
    f_pert = build_causal_ml_features(df_oos_pert).to_numpy()
    np.testing.assert_allclose(f_orig[:is_end], f_pert[:is_end], rtol=0.0, atol=1e-12)

    c_orig = build_core_macro_features(df).to_numpy()
    c_pert = build_core_macro_features(df_oos_pert).to_numpy()
    np.testing.assert_allclose(c_orig[:is_end], c_pert[:is_end], rtol=0.0, atol=1e-12)

    # 2. Training strictly on [:is_end] must produce identical IS predictions even when OOS is scrambled
    ml_orig, reg_orig = build_type_b_ml_strategies(df, is_end=is_end, seed=GLOBAL_SEED)
    ml_pert, reg_pert = build_type_b_ml_strategies(df_oos_pert, is_end=is_end, seed=GLOBAL_SEED)
    assert len(ml_orig) == 12
    assert len(reg_orig) == 2

    for s1, s2 in zip([*ml_orig, *reg_orig], [*ml_pert, *reg_pert]):
        p1 = s1.generate_intents(df).target_position[:is_end]
        p2 = s2.generate_intents(df_oos_pert).target_position[:is_end]
        np.testing.assert_allclose(
            p1,
            p2,
            rtol=0.0,
            atol=1e-10,
            err_msg=f"Training/IS lookahead leakage detected in {s1.name}!",
        )

    # 3. Inference causality: perturbing rows > cutoff must not change predictions <= cutoff
    cutoff = is_end + 250
    df_cut_pert = df.copy()
    n_tail = len(df) - (cutoff + 1)
    tail_shock = np.exp(rng.normal(0.0, 0.25, size=n_tail))
    for col in ("open", "high", "low", "close", "mid", "bid", "ask"):
        df_cut_pert.iloc[cutoff + 1 :, df_cut_pert.columns.get_loc(col)] *= tail_shock
    for s in [*ml_orig, *reg_orig]:
        i1 = s.generate_intents(df).target_position[: cutoff + 1]
        i2 = s.generate_intents(df_cut_pert).target_position[: cutoff + 1]
        np.testing.assert_allclose(
            i1,
            i2,
            rtol=0.0,
            atol=1e-10,
            err_msg=f"Inference lookahead leakage detected in {s.name}!",
        )


def test_timeseries_vae_and_block_bootstrap(synthetic_bundle) -> None:
    """Verify PyTorch TimeSeriesVAE and BlockBootstrapGenerator produce finite realistic paths."""
    df, _, _, is_end, _ = synthetic_bundle
    df_is = df.iloc[:is_end].copy()
    df_is.attrs = dict(df.attrs)

    vae = TimeSeriesVAE(epochs=12, seed=GLOBAL_SEED).fit(df_is)
    vae_paths = vae.generate_paths(df_is, n_paths=5, path_length=600, seed=GLOBAL_SEED + 700)
    boot_paths = BlockBootstrapGenerator(mean_block_len=16, seed=GLOBAL_SEED + 900).generate_paths(
        df_is, n_paths=5, path_length=600
    )

    assert len(vae_paths) == 5
    assert len(boot_paths) == 5
    for p in [*vae_paths, *boot_paths]:
        assert len(p) == 600
        assert np.all(np.isfinite(p["close"].to_numpy()))
        assert np.all(p["close"].to_numpy() > 0.0)
        assert np.all(p["spread_bps"].to_numpy() >= 1.0)

    sf = verify_stylized_facts(df_is, vae_paths, boot_paths)
    assert len(sf) == 3
    vae_row = sf[sf["source"] == "PyTorch TimeSeriesVAE"].iloc[0]
    assert vae_row["kurtosis"] > 3.1, f"Expected fat-tailed VAE returns (kurtosis > 3.1), got {vae_row['kurtosis']:.2f}"
    assert vae_row["ks_distance"] < 0.12, f"Expected close VAE marginal fit (KS < 0.12), got {vae_row['ks_distance']:.3f}"


def test_gated_pops_v2_penalizes_extreme_fee(synthetic_bundle) -> None:
    """Verify Gated POPS v2 scores Extreme-Fee < 25 while Mid & Full-Fidelity score > 85."""
    df, strategies, intents_map, is_end, _ = synthetic_bundle
    bpy = int(df.attrs["bars_per_year"])

    stress_cfg = SimulatorConfig(
        commission_bps=150.0,
        adverse_selection_kappa=SIM_CFG.adverse_selection_kappa,
        passive_toxic_penalty_bps=SIM_CFG.passive_toxic_penalty_bps,
        temp_impact_eta=SIM_CFG.temp_impact_eta,
        perm_impact_gamma=SIM_CFG.perm_impact_gamma,
    )
    engines = {
        "naive": EventDrivenPlatformAdapter("Naive", FidelityFlags(False, False, False, False)),
        "mid": EventDrivenPlatformAdapter("Mid", FidelityFlags(False, True, True, False)),
        "full": EventDrivenPlatformAdapter("Full", FidelityFlags(True, True, True, True)),
        "extreme": EventDrivenPlatformAdapter("Extreme", FidelityFlags(True, True, True, True), cfg=stress_cfg),
    }

    sr_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, eng in engines.items():
        mat = np.column_stack(
            [eng.run(df, intents_map[s.name], seed=GLOBAL_SEED + i).returns for i, s in enumerate(strategies)]
        )
        is_sr = np.array([annualized_sharpe(mat[:is_end, i], bpy) for i in range(60)])
        oos_sr = np.array([annualized_sharpe(mat[is_end:, i], bpy) for i in range(60)])
        sr_cache[key] = (is_sr, oos_sr)

    nb = float(np.mean(sr_cache["naive"][0][20:40]))
    nc = float(np.mean(sr_cache["naive"][1][40:60]))

    scores = {}
    for key, (is_sr, oos_sr) in sr_cache.items():
        scores[key] = compute_pops_score(
            is_sr[0:20], oos_sr[0:20], is_sr[20:40], oos_sr[20:40], is_sr[40:60], oos_sr[40:60], nb, nc
        )

    assert scores["extreme"].pops_score < 25.0, f"Expected Extreme-Fee POPS v2 < 25, got {scores['extreme'].pops_score:.2f}"
    assert scores["mid"].pops_score > 85.0, f"Expected Mid-Fidelity POPS v2 > 85, got {scores['mid'].pops_score:.2f}"
    assert scores["full"].pops_score > 85.0, f"Expected Full-Fidelity POPS v2 > 85, got {scores['full'].pops_score:.2f}"
    assert scores["full"].pops_score > scores["naive"].pops_score + 40.0


def test_rq4_combined_defense_d4_beats_d1_d2_d3(synthetic_bundle) -> None:
    """Verify Combined Defense (D4) achieves strictly higher Balanced Accuracy and F1 than D1, D2, D3."""
    df, _, _, _, _ = synthetic_bundle
    rq4 = run_rq4(df_syn=df, n_synthetic_paths=15, include_real_validation=False, save_outputs=False)
    dm = rq4["defense_matrix"].set_index("quadrant")

    for prev in ("D1", "D2", "D3"):
        assert dm.loc["D4", "balanced_accuracy"] > dm.loc[prev, "balanced_accuracy"], (
            f"Expected D4 Balanced Accuracy ({dm.loc['D4', 'balanced_accuracy']:.3f}) > "
            f"{prev} ({dm.loc[prev, 'balanced_accuracy']:.3f})"
        )
        assert dm.loc["D4", "f1_score"] > dm.loc[prev, "f1_score"], (
            f"Expected D4 F1 ({dm.loc['D4', 'f1_score']:.3f}) > {prev} ({dm.loc[prev, 'f1_score']:.3f})"
        )

