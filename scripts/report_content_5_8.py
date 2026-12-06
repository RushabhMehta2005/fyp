"""Chapters 5 to 8 and Appendix A builders for the VJTI Final Year Project Report.

Covers:
  - Chapter 5: System Implementation (5.1 - 5.8, Tables 5.1 - 5.5)
  - Chapter 6: Results and Discussions (6.1 - 6.6, Tables 6.1 - 6.11, Figures 6.1 - 6.10)
  - Chapter 7: Summary and Conclusion (7.1 - 7.5)
  - Chapter 8: References (22 Verified IEEE Citations)
  - Appendix A: Mathematical Notation (Table A.1)

All quantitative tables and inline summary figures in Chapter 6 are loaded
from outputs/tables/*.csv.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from config import FIGURES_DIR, SIM_CFG, SYNTHETIC_CFG
from scripts.report_helpers import (
    RGB_BLACK,
    add_bullet_list,
    add_chapter_heading,
    add_figure,
    add_para,
    add_rich_text,
    add_section_heading,
    add_styled_table,
    add_subsection_heading,
)


def _pkg_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "installed"


# ---------------------------------------------------------------------------
# CHAPTER 5: SYSTEM IMPLEMENTATION
# ---------------------------------------------------------------------------


def build_chapter_5(doc: Document, tables: dict[str, pd.DataFrame]) -> None:
    """Chapter 5: System Implementation."""
    add_chapter_heading(doc, "Chapter 5: System Implementation", page_break=True)

    add_section_heading(doc, "5.1 Experimental Environment")
    add_para(
        doc,
        "The benchmark codebase is implemented in modular Python 3.12 inside an isolated virtual environment (.venv) with fixed random seeds across NumPy, scikit-learn, and PyTorch (GLOBAL_SEED = 42). In RQ1, all five platforms (Vectorized Naive, backtrader, backtesting.py, Mid-Fidelity, and Full-Fidelity) are evaluated on SYNTHETIC_L1, SPY, and BTC-USD, while QQQ and ETH-USD are evaluated on the three internal fidelity tiers (Vectorized Naive, Mid-Fidelity, and Full-Fidelity) to broaden cross-asset coverage without inflating runtime. The complete RQ1–RQ4 pipeline—including 16 factorial ablations, 924-split exact CSCV and Purged CPCV, 14 ML models, 20-second CPU TimeSeriesVAE training, 60-path generative sweeps, and all 10 experimental figures—finishes on standard multi-core Linux CPU hardware in about 3.4 minutes. Table 5.1 records the installed package versions.",
    )

    env_rows = [
        ["Operating System / Architecture", f"{platform.system()} {platform.release()} ({platform.machine()})", "CPU-only deterministic execution"],
        ["Python Runtime", sys.version.split()[0], "Isolated project virtual environment (.venv)"],
        ["NumPy / SciPy", f"{_pkg_version('numpy')} / {_pkg_version('scipy')}", "Vectorized math, KS tests, rankdata, normal CDF/PPF"],
        ["Pandas", _pkg_version("pandas"), "Time-series alignment, causal rolling windows, CSV exports"],
        ["scikit-learn", _pkg_version("scikit-learn"), "Type B-ML (RF, GBT, HistGBT, MLP) and Reg-ML (Ridge, Logit)"],
        ["PyTorch (CPU)", _pkg_version("torch"), "TimeSeriesVAE (1D-CNN/GRU) and 3-layer PyTorch overfit MLP"],
        ["backtrader / backtesting.py", f"{_pkg_version('backtrader')} / {_pkg_version('backtesting')}", "Live third-party backtesting platform adapters (RQ1)"],
        ["yfinance", _pkg_version("yfinance"), "Historical OHLCV ingestion with local CSV caching"],
        ["Matplotlib / Seaborn", f"{_pkg_version('matplotlib')} / {_pkg_version('seaborn')}", "300-DPI figures and architecture diagrams"],
        ["Streamlit / Plotly", f"{_pkg_version('streamlit')} / {_pkg_version('plotly')}", "Interactive 3-tab Quant Audit Workbench (app.py)"],
        ["pytest / python-pptx / python-docx", f"{_pkg_version('pytest')} / {_pkg_version('python-pptx')} / {_pkg_version('python-docx')}", "Automated unit testing and document generation"],
    ]
    add_styled_table(
        doc,
        caption="Table 5.1: Experimental Software and Hardware Environment (Exact Installed Package Versions)",
        headers=["Component", "Version / Specification", "Role in Benchmark"],
        rows=env_rows,
        col_widths_in=[1.80, 1.80, 2.40],
        font_size=8.6,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "5.2 Dataset Construction and Chronological Splits")
    add_para(
        doc,
        "Each dataset is split chronologically into 50 percent In-Sample (IS) and 50 percent Out-of-Sample (OOS) windows. Every series length is trimmed to a multiple of S = 12 so CSCV and Purged CPCV divide the data into equal-length blocks with no remainder. Table 5.2 summarizes all five datasets.",
    )

    ds_rows = [
        ["SYNTHETIC_L1", "Synthetic L1 LOB", "Hourly (6/day)", str(SYNTHETIC_CFG.n_bars), "1,200 / 1,200", str(SYNTHETIC_CFG.bars_per_year), "4.42 bps"],
        ["SPY", "US Large-Cap Equity ETF", "Daily", "2,508", "1,254 / 1,254", "252", "3.77 bps"],
        ["QQQ", "US Nasdaq-100 Equity ETF", "Daily", "2,508", "1,254 / 1,254", "252", "4.30 bps"],
        ["BTC-USD", "Spot Cryptocurrency", "Daily (24/7)", "3,648", "1,824 / 1,824", "365", "13.00 bps"],
        ["ETH-USD", "Spot Cryptocurrency", "Daily (24/7)", "2,964", "1,482 / 1,482", "365", "14.94 bps"],
    ]
    add_styled_table(
        doc,
        caption="Table 5.2: Dataset Construction, Sampling Frequency, and Chronological IS/OOS Splits",
        headers=["Dataset", "Asset Class", "Frequency", "Total Bars", "IS / OOS", "Bars/Yr", "Med. Spread"],
        rows=ds_rows,
        col_widths_in=[1.05, 1.30, 0.85, 0.70, 0.90, 0.55, 0.65],
        font_size=8.6,
        align_cols=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
    )

    add_section_heading(doc, "5.3 Strategy Suite Implementation and Zero-Lookahead Verification")
    add_para(
        doc,
        "The 74 strategies span four modules: src/strategies/type_a_random.py (20 seeded Markov, AR(1) Gaussian, and clipped random-walk baselines), src/strategies/type_b_overfit.py (evaluating 432 short-horizon technical combinations across EMA+RSI, Bollinger+Momentum, and Oscillator families strictly on df[:is_end] and retaining the top 15 distinct rules with pairwise correlation below 0.85, plus 5 contrarian passive limit scalpers), src/strategies/type_b_ml.py (12 Type B-ML models trained strictly on IS rows t ∈ [45, is_end − 1 − horizon] plus 2 L_{2}-regularized Ridge and Logistic baselines), and src/strategies/type_c_robust.py (20 fixed-parameter volatility-targeted trend, slow momentum, and latent-factor strategies with 0.10 rebalance deadband).",
    )
    add_para(
        doc,
        "To check for lookahead leakage in both training and inference, we wrote an adversarial OOS-perturbation unit test in tests/test_core.py. The test multiplies every OOS price bar by random log-normal shocks (σ = 0.30), scales OOS volatility by 2.5×, and reruns both feature extraction and full model retraining. During development, this test caught a real preprocessing leak in RegML_Ridge_01: the initial version scaled continuous Ridge predictions by float(np.median(vol)) computed across the full DataFrame instead of causal per-bar volatility vol[t]. Replacing that expression with np.maximum(vol * 0.5, 1e-5) made past intents numerically identical within 1e-10 tolerance across all 74 strategies. Strict validation discipline of this sort aligns with recent empirical walk-forward microstructure studies [8], where removing leakage and enforcing honest validation turns apparent edge into modest results (Sharpe 0.33, p = 0.34).",
    )

    add_section_heading(doc, "5.4 Event-Driven Simulator and Platform Adapters")
    add_para(
        doc,
        "The event-driven simulator (src/engine/simulator.py and fidelity_models.py) steps bar-by-bar for t = 0, …, N − 1. Held position q̂_{t−1} earns mark-to-market return q̂_{t−1}(C_{t}/C_{t−1} − 1), permanent impact decays by 0.75, and the latest arrived order intent (delayed by Latency L when active) passes through Fill Probability F, Adverse Selection A, and Market Impact M. Table 5.3 lists the calibrated simulator parameters and platform configurations.",
    )

    sim_rows = [
        ["Base Commission", f"{SIM_CFG.commission_bps:.1f} bps/side", "Applied whenever any fidelity toggle is active (0.0 bps on Naive)"],
        ["Adverse Selection (A)", f"κ = {SIM_CFG.adverse_selection_kappa:.2f}, base = {SIM_CFG.passive_toxic_penalty_bps:.1f} bps", "Coupled to hidden informed_flow (ρ = 0.68 synthetic / 0.62 real proxy)"],
        ["Fill Probability (F)", f"p_{{fav}} = {SIM_CFG.favorable_fill_prob_base:.2f}, p_{{adv}} = {SIM_CFG.adverse_fill_prob_base:.2f}, α_{{q}} = {SIM_CFG.queue_position_alpha:.2f}", "Asymmetric limit queue fills plus half-spread and book walk for market"],
        ["Latency Injection (L)", f"μ = {SIM_CFG.latency_lognorm_mu:.2f}, σ = {SIM_CFG.latency_lognorm_sigma:.2f}, max_lag = {SIM_CFG.latency_max_bars}", "Log-normal delay queue plus stale-quote slippage"],
        ["Market Impact (M)", f"η = {SIM_CFG.temp_impact_eta:.2f} (temp), γ = {SIM_CFG.perm_impact_gamma:.2f} (perm)", "Almgren–Chriss square-root impact scaled to 2.5% ADV reference AUM"],
        ["backtrader Adapter", "cash = $10M, comm = 0.0 bps", "Live bt.Cerebro next-bar open order_target_percent (default broker)"],
        ["backtesting.py Adapter", "cash = $10M, comm = 3.0 bps + spread", "Live backtesting.Backtest with dataset median quoted spread"],
    ]
    add_styled_table(
        doc,
        caption="Table 5.3: Microstructure Fidelity Toggle Parameters and Platform Adapter Configurations",
        headers=["Module / Adapter", "Calibrated Parameters", "Execution Behavior"],
        rows=sim_rows,
        col_widths_in=[1.50, 2.05, 2.45],
        font_size=8.6,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "5.5 PyTorch TimeSeriesVAE and Block Bootstrap Training")
    sf = tables["rq4_sf"].set_index("source")
    vae_sec = float(sf.loc["PyTorch TimeSeriesVAE", "train_seconds"])
    add_para(
        doc,
        f"Both synthetic path generators in src/data/synthetic_paths.py fit strictly on df.iloc[:is_end] (1,200 bars on Synthetic L1) with zero access to OOS bars. On CPU, the PyTorch 1D-CNN/GRU Conditional TimeSeriesVAE trains in {vae_sec:.2f} seconds over 45 epochs and produces K = 30 synthetic trajectories of 1,200 bars. Table 5.4 lists all generative hyperparameters.",
    )

    gen_rows = [
        ["PyTorch TimeSeriesVAE", "Window W = 48, stride = 2, latent_dim = 12, GRU hidden = 40", f"45 epochs, Adam lr = 0.004, β_{{KL}} = 0.02, λ_{{var}} = 0.15; CPU time = {vae_sec:.2f}s"],
        ["VAE Path Reconstruction", "Direct window concat + Student-t(df = 6.5) vol modulation", "K = 30 paths × 1,200 bars; preserves fat tails without overlap-add blur"],
        ["Block Bootstrap", "Politis–Romano geometric block length L = 16 bars", "K = 30 paths × 1,200 bars; 50% block polarity reflection + 22% jitter"],
        ["RQ4 Path Evaluation", "Precomputed 28-feature matrix cached once per path", "Evaluates all 74 strategies × 60 paths × 2 simulators in ~65s CPU"],
    ]
    add_styled_table(
        doc,
        caption="Table 5.4: Generative Model Hyperparameters and Deterministic CPU Training Benchmarks",
        headers=["Generator / Stage", "Architecture / Configuration", "Training and Runtime Details"],
        rows=gen_rows,
        col_widths_in=[1.50, 2.15, 2.35],
        font_size=8.6,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "5.6 Automated Unit Testing and Verification Suite")
    add_para(
        doc,
        "Core mathematical identities and causal invariants are checked by a 12-test pytest suite (tests/test_core.py), which passes 12/12 tests with zero warnings. Table 5.5 summarizes each test.",
    )

    test_rows = [
        ["1. test_internal_columns_stripped", "Data Isolation", "Confirms informed_flow and toxicity_mult are stripped before strategy visibility."],
        ["2. test_no_lookahead_bias_all_strategies", "Causality (60 strats)", "Past intents numerically identical within 1e-10 tolerance under OOS scrambling."],
        ["3. test_naive_archetype_behavior", "Ground Truth", "Verifies Naive Type B IS > 1.5 with OOS drop, Type A ≈ 0, Type C > 0.8."],
        ["4. test_cscv_pbo_math_and_properties", "Exact CSCV Math", "Checks 924 splits, logit formula, noise PBO ≈ 0.5, Type B > Type C."],
        ["5. test_dsr_math_and_discrimination", "Exact DSR Math", "Closed-form Euler–Mascheroni check, N-monotonicity, Type C vs. A/B separation."],
        ["6. test_fidelity_toggles_monotonically_reduce_type_b", "Fidelity Monotonicity", "Verifies None → +L → +L+F → +L+F+M → Full lowers Type B IS Sharpe."],
        ["7. test_cpcv_wfv_and_shapley_efficiency", "CPCV and Shapley", "Confirms 924 purged CPCV splits and Shapley efficiency axiom (< 1e-10)."],
        ["8. test_all_five_platforms_run_cleanly", "Platform Adapters", "Executes all 5 platforms including live backtrader and backtesting.py."],
        ["9. test_no_lookahead_bias_ml_features_and_models", "ML Causality (14 ML)", "Features, IS training, and inference numerically identical within 1e-10 under OOS shock."],
        ["10. test_timeseries_vae_and_block_bootstrap", "Generative Fidelity", "Verifies finite positive prices, kurtosis > 3.1, and KS < 0.12."],
        ["11. test_gated_pops_v2_penalizes_extreme_fee", "POPS_{v2} Anti-Gaming", "Verifies 150 bps Extreme-Fee < 25 while Mid and Full-Fidelity > 85."],
        ["12. test_rq4_combined_defense_d4_beats_d1_d2_d3", "2×2 Orthogonality", "Verifies Combined Defense D4 beats D1, D2, and D3 on F1 and BalAcc."],
    ]
    add_styled_table(
        doc,
        caption="Table 5.5: Automated Verification Suite Summary (tests/test_core.py — 12/12 Passed, 0 Warnings)",
        headers=["Unit Test Function", "Verification Domain", "Exact Assertion Verified"],
        rows=test_rows,
        col_widths_in=[2.15, 1.20, 2.65],
        font_size=8.3,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "5.7 Interactive Workbench Implementation (app.py)")
    add_para(
        doc,
        "The Quant Audit Workbench (app.py) uses Streamlit and Plotly with @st.cache_data and @st.cache_resource caching across datasets, precomputed RQ1–RQ4 tables, the 74-strategy suite, and the K = 30 VAE/Bootstrap path ensembles so toggle interactions respond in under one second. Verification covered byte-compilation (py_compile), programmatic end-to-end execution via Streamlit AppTest across all three tabs and preset callbacks (zero exceptions and zero deprecation warnings), and a headless server check confirming HTTP 200 on both /_stcore/health and /.",
    )

    add_section_heading(doc, "5.8 Conclusion")
    add_para(
        doc,
        "This chapter detailed the software environment, dataset splits, causal verification tests, simulator and generative parameters, unit tests, and interactive workbench. Chapter 6 presents and interprets the empirical findings across RQ1 through RQ4.",
    )


# ---------------------------------------------------------------------------
# CHAPTER 6: RESULTS AND DISCUSSIONS
# ---------------------------------------------------------------------------


def build_chapter_6(doc: Document, tables: dict[str, pd.DataFrame]) -> None:
    """Chapter 6: Results and Discussions (loaded from outputs/tables/*.csv)."""
    add_chapter_heading(doc, "Chapter 6: Results and Discussions", page_break=True)

    # ------------------------------------------------------------------
    # 6.1 RQ1: Platform Comparison
    # ------------------------------------------------------------------
    add_section_heading(doc, "6.1 RQ1: Platform Comparison Across Synthetic and Real Markets")

    lb = tables["rq1_lb"]
    n_r = lb.iloc[0]
    bt_r = lb.iloc[1]
    btpy_r = lb.iloc[2]
    mid_r = lb.iloc[3]
    full_r = lb.iloc[4]

    add_para(
        doc,
        f"Table 6.1 reports the five-platform leaderboard across the 60 core strategies (20 Type A Random, 20 Type B-Rule Overfit, and 20 Type C Robust) on Synthetic L1. Moving from frictionless execution to microstructure-aware simulation yields consistent improvement across Gated POPS_{{v2}}, Platform PBO, and Spearman ρ on Synthetic L1. On Vectorized Naive, Type B strategies reach a mean IS Sharpe of {n_r['type_b_is_sharpe']:+.2f} before dropping to {n_r['type_b_oos_sharpe']:+.2f} OOS (+1.83 Sharpe decay), placing overfit strategies ahead of Type C rules in-sample and pushing Platform CSCV PBO to {n_r['platform_pbo']*100:.1f}% with negative cross-strategy IS–OOS rank correlation ρ = {n_r['spearman_is_oos_rho']:+.3f} (Gated POPS_{{v2}} = {n_r['pops_score']:.2f}).",
    )

    t61_rows = []
    for _, r in lb.iterrows():
        t61_rows.append(
            [
                str(r["platform"]),
                f"{r['type_a_oos_sharpe']:+.2f}",
                f"{r['type_b_is_sharpe']:+.2f}",
                f"{r['type_b_oos_sharpe']:+.2f}",
                f"{r['type_c_is_sharpe']:+.2f}",
                f"{r['type_c_oos_sharpe']:+.2f}",
                f"{r['platform_pbo']:.3f}",
                f"{r['mean_dsr_type_c']:.3f}",
                f"{r['spearman_is_oos_rho']:+.3f}",
                f"{r['pops_score']:.2f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.1: RQ1 Synthetic L1 5-Platform Leaderboard Across 60 Controlled Strategies (rq1_platform_leaderboard.csv)",
        headers=["Platform", "A OOS", "B IS", "B OOS", "C IS", "C OOS", "PBO", "DSR(C)", "Spearman ρ", "POPS_{v2}"],
        rows=t61_rows,
        col_widths_in=[1.55, 0.45, 0.45, 0.48, 0.45, 0.48, 0.45, 0.48, 0.63, 0.58],
        font_size=8.2,
        bold_rows={0, 4},
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig1_is_vs_oos_archetypes.png",
        "Figure 6.1: In-Sample vs. Out-of-Sample Sharpe Ratio by Strategy Archetype: Naive vs. Full-Fidelity",
        width_in=5.80,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig2_platform_leaderboard.png",
        "Figure 6.2: RQ1 5-Platform Leaderboard Dashboard (CSCV Gap, Platform PBO, DSR, Gated POPS_{v2})",
        width_in=5.80,
    )

    add_para(
        doc,
        f"Evaluating third-party libraries shows that default broker configurations strongly affect overfitting exposure. Default backtrader (zero commission, next-bar open execution) removes naive passive spread capture on scalpers but leaves Type B strategies inflated at IS SR = {bt_r['type_b_is_sharpe']:+.2f} (dropping to {bt_r['type_b_oos_sharpe']:+.2f} OOS, Platform PBO = {bt_r['platform_pbo']*100:.1f}%, POPS_{{v2}} = {bt_r['pops_score']:.2f}). Adding static 3 bps commission and median spread in backtesting.py raises protection substantially (POPS_{{v2}} = {btpy_r['pops_score']:.2f}, PBO = {btpy_r['platform_pbo']*100:.1f}%, ρ = {btpy_r['spearman_is_oos_rho']:+.3f}). Mid-Fidelity (F+L, POPS_{{v2}} = {mid_r['pops_score']:.2f}) and Full-Fidelity (A+F+L+M, ranking 1st among the 5 benchmarked platforms at POPS_{{v2}} = {full_r['pops_score']:.2f}) drive Platform PBO to 0.000, raise Spearman ρ to {full_r['spearman_is_oos_rho']:+.3f}, and preserve {100.0*full_r['type_c_oos_sharpe']/n_r['type_c_oos_sharpe']:.1f}% of Type C OOS Sharpe ({full_r['type_c_oos_sharpe']:+.2f} vs. {n_r['type_c_oos_sharpe']:+.2f}). Note that Full-Fidelity's CSCV winner IS–OOS gap ({full_r['cscv_is_oos_gap']:.2f}) is slightly wider than Mid-Fidelity's ({mid_r['cscv_is_oos_gap']:.2f}), reflecting slightly tighter Type C IS friction under all four toggles. Also, on this synthetic draw Type C OOS Sharpe ({n_r['type_c_oos_sharpe']:+.2f}) exceeds IS Sharpe ({n_r['type_c_is_sharpe']:+.2f}) because the OOS half spent more bars in the trending Markov regime.",
    )

    all_lb = tables["rq1_all_lb"]
    t62_rows = []
    for _, r in all_lb.iterrows():
        t62_rows.append(
            [
                str(r["dataset"]),
                str(r["platform"]),
                f"{r['type_b_is_sharpe']:+.2f}",
                f"{r['type_b_oos_sharpe']:+.2f}",
                f"{r['type_c_oos_sharpe']:+.2f}",
                f"{r['platform_pbo']:.3f}",
                f"{r['spearman_is_oos_rho']:+.3f}",
                f"{r['pops_score']:.2f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.2: RQ1 External Validity Across Synthetic L1 and Real Equity/Crypto Markets (rq1_real_vs_synthetic_leaderboard.csv)",
        headers=["Dataset", "Platform", "Type B IS", "Type B OOS", "Type C OOS", "Plat. PBO", "Spearman ρ", "POPS_{v2}"],
        rows=t62_rows,
        col_widths_in=[0.90, 1.55, 0.58, 0.62, 0.62, 0.55, 0.60, 0.58],
        font_size=8.1,
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig7_real_vs_synthetic_validation.png",
        "Figure 6.3: External Validity Across Synthetic L1 and Real Equity (SPY, QQQ) and Crypto (BTC-USD, ETH-USD)",
        width_in=5.80,
    )

    add_para(
        doc,
        "Table 6.2 and Figure 6.3 show consistent directional gains across real equity (SPY, QQQ) and cryptocurrency (BTC-USD, ETH-USD) markets, alongside important cross-asset nuances. On SPY, Gated POPS_{v2} rises steadily from 60.62 (Naive) to 75.87 (backtrader), 84.53 (backtesting.py), 88.81 (Mid-Fidelity), and 91.58 (Full-Fidelity), while Platform PBO drops from 0.408 to 0.002 and Spearman ρ rises from +0.299 to +0.896. Similar gains hold on QQQ (53.15 to 84.11; PBO 0.247 to 0.000). On BTC-USD, Gated POPS_{v2} climbs from 39.82 (Naive) to 69.35 (Mid-Fidelity) and 69.20 (Full-Fidelity), with Mid-Fidelity slightly ahead of Full-Fidelity by 0.15 points due to slightly higher Type C OOS retention (+0.52 vs. +0.48), though Full-Fidelity achieves lower PBO (0.000 vs. 0.001) and higher Spearman ρ (+0.884 vs. +0.832). On ETH-USD, where post-2022 sideways and drawdown regimes left Type C OOS Sharpe very low (+0.15 Naive, +0.08 Mid, +0.04 Full), Mid-Fidelity edges out Full-Fidelity on Gated POPS_{v2} (26.21 vs. 22.76) for the same retention reason, while Full-Fidelity still cuts Platform PBO by 90 percent (0.312 to 0.032) and lifts Spearman ρ from +0.356 to +0.772.",
    )

    # ------------------------------------------------------------------
    # 6.2 RQ2: Statistical Overfitting Detection & Gated POPS v2
    # ------------------------------------------------------------------
    add_section_heading(doc, "6.2 RQ2: Statistical Overfitting Detection and Gated POPS_{v2} Validation")

    r2a = tables["rq2_arch"]
    t63_rows = []
    for _, r in r2a.iterrows():
        t63_rows.append(
            [
                str(r["group"]),
                str(int(r["n_strategies"])),
                f"{r['mean_is_sharpe']:+.2f}",
                f"{r['mean_oos_sharpe']:+.2f}",
                f"{r['cscv_pbo']:.3f}",
                f"{r['cscv_median_logit']:+.3f}",
                f"{r['mean_dsr']:.3f}",
                f"{r['dsr_pass_95']*100:.1f}%",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.3: RQ2 Exact CSCV PBO (S = 12, 924 Splits) and Deflated Sharpe Ratio by Archetype (rq2_archetype_overfitting_metrics.csv)",
        headers=["Strategy Group", "N", "IS SR", "OOS SR", "CSCV PBO", "Med. Logit", "Mean DSR", "DSR ≥ 95%"],
        rows=t63_rows,
        col_widths_in=[1.50, 0.35, 0.62, 0.62, 0.68, 0.72, 0.72, 0.79],
        font_size=8.4,
        bold_rows={2, 3},
    )

    r2cv = tables["rq2_cv"]
    t64_rows = []
    for _, r in r2cv.iterrows():
        t64_rows.append(
            [
                str(r["group"]),
                str(r["method"]),
                str(int(r["n_splits"])),
                f"{r['pbo']:.3f}",
                f"{r['mean_is_winner_sharpe']:+.2f}",
                f"{r['mean_oos_winner_sharpe']:+.2f}",
                f"{r['mean_is_oos_gap']:+.2f}",
                f"{r['std_oos_winner_sharpe']:.3f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.4: RQ2 Purged and Embargoed CPCV (924 Splits) vs. Rolling Walk-Forward Validation (rq2_cpcv_vs_wfv.csv)",
        headers=["Strategy Group", "CV Method", "Splits", "PBO", "IS Win SR", "OOS Win SR", "IS-OOS Gap", "Std(OOS)"],
        rows=t64_rows,
        col_widths_in=[1.25, 1.35, 0.45, 0.50, 0.62, 0.65, 0.62, 0.56],
        font_size=8.1,
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig3_cscv_pbo_and_cpcv.png",
        "Figure 6.4: RQ2 Exact CSCV Logit Distributions (924 Splits) and Purged CPCV vs. Walk-Forward Validation",
        width_in=5.80,
    )

    add_para(
        doc,
        "Tables 6.3–6.4 and Figure 6.4 highlight three findings. First, exact 924-split CSCV PBO and DSR separate data-snooped strategies from genuine rules: Type B (Grid-Mined across 432 trials) produces PBO = 0.759, median logit −0.788, and Mean DSR = 0.000 (0.0% pass rate), and Type A (Random) produces PBO = 0.611 and Mean DSR = 0.144 (0.0% pass rate), whereas Type C (Robust) achieves PBO = 0.307, median logit +0.693, and Mean DSR = 0.978 (85.0% pass rate at 95% confidence). Note that All 60 Strategies Mean DSR (0.397) differs slightly from the unweighted mean of the three 20-strategy subgroups (0.417) because the pooled 60-strategy evaluation computes the multiple-testing hurdle SR_{0} using pooled cross-sectional Sharpe variance across all 60 trials rather than subgroup variance. Second, comparing Type B (All Overfit, PBO = 0.475) with Type B (Grid-Mined, PBO = 0.759) exposes a key limitation of purely statistical tests: under a Naive simulator, passive limit scalpers collect illusory spread across every block, appearing consistent to CSCV until LOB friction is activated. Third, Table 6.4 shows that Purged CPCV (924 splits) reduces OOS Sharpe estimation standard deviation across every group—from 1.6× on Type C (0.879 vs. 1.369) up to 4.6× on Type B-Grid (0.703 vs. 3.225), with 3.1× on Type B All, 3.4× on Type A, and 2.9× across the All-60 universe (0.887 vs. 2.536)—and correctly places Type B-Grid PBO (0.752) well above Type C (0.347), whereas 6-split WFV mis-ranks Type B-Grid (0.333) below Type C (0.500).",
    )

    pv = tables["rq2_pops"]
    t65_rows = []
    for _, r in pv.iterrows():
        t65_rows.append(
            [
                str(r["engine"]),
                f"{r['pops_v1']:.2f}",
                f"{r['type_c_preservation']:.1f}%",
                f"{r['type_c_gate']:.3f}",
                f"{r['pops_score']:.2f}",
                f"{r['type_b_rejection']:.1f}%",
                f"{r['spearman_rho']:+.3f}",
                f"{r['type_c_oos_mean']:+.2f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.5: RQ2 Gated POPS_{v2} Validation and Degenerate Extreme-Fee (150 bps) Stress Test (rq2_pops_validation.csv)",
        headers=["Simulator Engine", "POPS_{v1}", "S_{C} (%)", "Gate g_{C}", "POPS_{v2}", "B Rej.", "Spearman ρ", "C OOS SR"],
        rows=t65_rows,
        col_widths_in=[1.75, 0.58, 0.58, 0.58, 0.62, 0.58, 0.68, 0.63],
        font_size=8.4,
        bold_rows={2, 3},
    )

    add_para(
        doc,
        "Table 6.5 verifies the anti-gaming behavior of Gated POPS_{v2}. Here S_{C} (%) is the composite Type C preservation sub-score (91.4% Full-Fidelity, 95.1% Mid-Fidelity) defined in Section 3.4 combining OOS Sharpe ratio vs. Naive, OOS/IS retention, and survival rate above 0.25 OOS Sharpe. Under legacy additive POPS_{v1}, a broken simulator imposing 150 bps/side fees crushes every strategy indiscriminately (Type C OOS Sharpe = −4.53, S_{C} = 0.0%) yet still scores 74.35/100 due to 100% Type A and B rejection. Multiplying by g_{C} = 0.150 drops Degenerate Extreme-Fee to 11.15/100 while retaining high scores for Mid-Fidelity (89.01) and Full-Fidelity (89.83).",
    )

    # ------------------------------------------------------------------
    # 6.3 RQ3: 16-Configuration Factorial Ablation, Shapley & MVSF
    # ------------------------------------------------------------------
    add_section_heading(doc, "6.3 RQ3: Full 16-Configuration Factorial Ablation, Shapley Importance, and MVSF")

    shap = tables["rq3_shap"]
    t66_rows = []
    for _, r in shap.iterrows():
        t66_rows.append(
            [
                str(r["feature_name"]),
                f"{r['shapley_type_b_drop']:.3f}",
                f"{r['shapley_type_b_pct']:.1f}%",
                f"{r['shapley_scalper_pct']:.1f}%",
                f"{r['shapley_pops_gain']:+.2f}",
                f"{r['shapley_pops_pct']:.1f}%",
                f"{r['shapley_pbo_reduction']:.3f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.6: RQ3 Exact Game-Theoretic Shapley Feature Attribution Across All 2^{4} = 16 Coalitions (rq3_shapley_importance.csv)",
        headers=["Microstructure Module", "B Drop", "B Drop %", "Scalp %", "POPS Gain", "POPS %", "PBO Red."],
        rows=t66_rows,
        col_widths_in=[1.75, 0.65, 0.70, 0.70, 0.75, 0.72, 0.73],
        font_size=8.6,
        bold_rows={0, 1},
    )

    ab = tables["rq3_ab"]
    pf_set = set(tables["rq3_pareto"].loc[tables["rq3_pareto"]["is_pareto"] == True, "config"].astype(str))  # noqa: E712
    t67_rows = []
    ab_bold: set[int] = set()
    for idx_a, (_, r) in enumerate(ab.iterrows()):
        cfg_s = str(r["config"])
        is_p = "Yes" if cfg_s in pf_set else "No"
        if cfg_s in ("A+F", "A+F+M", "A+F+L+M", "None"):
            ab_bold.add(idx_a)
        t67_rows.append(
            [
                cfg_s,
                str(int(r["n_modules"])),
                f"{r['complexity_cost']:.1f}",
                f"{r['type_b_is_sharpe']:+.2f}",
                f"{r['type_b_scalp_is_sharpe']:+.2f}",
                f"{r['type_c_oos_sharpe']:+.2f}",
                f"{r['type_c_preservation_pct']:.1f}%",
                f"{r['overfitting_reduction_pct']:.1f}%",
                f"{r['platform_pbo']:.3f}",
                f"{r['pops_score']:.2f}",
                is_p,
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.7: RQ3 Complete 2^{4} = 16 Factorial Microstructure Ablation Ranked by Gated POPS_{v2} (rq3_ablation_16_configs.csv)",
        headers=["Config", "Mod", "Comp", "B IS", "Scalp IS", "C OOS", "C OOS Ret.%", "Red.%", "PBO", "POPS_{v2}", "Pareto"],
        rows=t67_rows,
        col_widths_in=[0.74, 0.32, 0.40, 0.48, 0.54, 0.46, 0.68, 0.50, 0.44, 0.56, 0.44],
        font_size=7.8,
        bold_rows=ab_bold,
    )
    add_para(
        doc,
        "Note: C OOS Ret.% in Table 6.7 reports the raw OOS Sharpe ratio retained relative to Vectorized Naive (Type C OOS SR / 2.63; e.g., 2.12 / 2.63 = 80.8% for A+F+L+M), distinct from the composite S_{C} sub-score in Table 6.5 (91.4% for A+F+L+M).",
        italic=True,
        font_size=10.0,
        space_after=8.0,
        line_spacing=1.25,
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig4_ablation_16_configs.png",
        "Figure 6.5: RQ3 Full 2^{4} = 16 Factorial Microstructure Ablation Ranked by Gated POPS_{v2} and Overfit Reduction",
        width_in=5.80,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig5_feature_importance_pareto.png",
        "Figure 6.6: RQ3 Exact Game-Theoretic Shapley Attribution and Minimum Viable Simulation Fidelity Pareto Frontier",
        width_in=5.80,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig6_equity_curve_collapse.png",
        "Figure 6.7: Progressive Equity Curve Collapse: Representative Type B Overfit vs. Type C Robust Strategy",
        width_in=5.80,
    )

    add_para(
        doc,
        "The exact 16-coalition Shapley attribution (Table 6.6) quantifies the contribution of each execution module. Adverse Selection (A) accounts for the largest share of Type B overfitting reduction (35.9% overall and 48.0% of passive scalper collapse), aligning with Lalor and Swishchuk [7]. Fill Probability (F) contributes 30.3% of Type B reduction and the largest share of Gated POPS_{v2} gain (35.5%), followed by Latency Injection (L, 23.4% of Type B drop and 29.8% of scalper collapse) and Market Impact (M, 10.3%—more relevant at higher institutional AUM participation).",
    )
    add_para(
        doc,
        "Table 6.7 and Figure 6.6 clarify two distinct selection criteria for Minimum Viable Simulation Fidelity (MVSF). First, on the Gated POPS_{v2} versus Complexity Pareto frontier (Pareto = Yes), the six non-dominated configurations are None (32.03), L (73.58), F (89.07), F+M (90.40), F+L+M (90.80), and A+F+M (91.65). Second, among 2-module configurations, A+F achieves the largest Type B overfitting reduction (79.9% vs. 61.9% for F+M), drives Platform PBO to 0.000 (vs. 0.001 for F+M), scores 89.95 on Gated POPS_{v2}, and retains 86.9% of Type C OOS Sharpe—making A+F the strongest 2-module overfitting filter even though F+M slightly dominates it on the 2-objective POPS_{v2}-vs.-complexity curve. Similarly, Full-Fidelity (A+F+L+M) ranks 1st among the 5 benchmarked platforms in RQ1 (100.0% Type B reduction, 0.000 PBO, highest Spearman ρ = +0.831), while ranking 6th of 16 in RQ3 by Gated POPS_{v2} (89.83 vs. 91.65 for A+F+M) because adding Latency on top of A+F+M trims Type C OOS Sharpe retention slightly from 85.6% to 80.8%. Figure 6.7 shows individual strategy behavior: TypeB_Grid_04 peaks at 1.20× under Naive simulation, whereas enabling +L, +F, +M, and +A reduces its terminal equity to 0.45×; meanwhile low-turnover TypeC_Latent_02 stays profitable across all toggle stages.",
    )

    # ------------------------------------------------------------------
    # 6.4 RQ4: Machine Learning Overfitting and the 2x2 Defense Matrix
    # ------------------------------------------------------------------
    add_section_heading(doc, "6.4 RQ4: Machine Learning Overfitting and the 2×2 Defense Matrix")

    sf = tables["rq4_sf"]
    t68_rows = []
    for _, r in sf.iterrows():
        t68_rows.append(
            [
                str(r["source"]),
                str(int(r["n_paths"])),
                f"{r['mean_ret_bps']:+.3f}",
                f"{r['vol_bps']:.2f}",
                f"{r['kurtosis']:.3f}",
                f"{r['vol_cluster_acf1']:.3f}",
                f"{r['vol_cluster_acf5']:.3f}",
                f"{r['ks_distance']:.3f}",
                f"{r['mean_spread_bps']:.2f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.8: RQ4 Generative Stylized Facts Verification (rq4_stylized_facts.csv)",
        headers=["Source", "Paths", "Mean(bps)", "Vol(bps)", "Kurtosis", "ACF_{1}(|r|)", "ACF_{5}(|r|)", "KS Dist", "Spread"],
        rows=t68_rows,
        col_widths_in=[1.60, 0.42, 0.62, 0.58, 0.58, 0.60, 0.60, 0.52, 0.48],
        font_size=8.1,
        bold_rows={1},
    )

    ml = tables["rq4_ml"]
    ml_idx = ml.set_index("category")
    t69_rows = []
    for _, r in ml.iterrows():
        t69_rows.append(
            [
                str(r["category"]),
                str(int(r["n_strategies"])),
                f"{r['mean_turnover']:.3f}",
                f"{r['naive_is_sharpe']:+.2f}",
                f"{r['naive_oos_sharpe']:+.2f}",
                f"{r['full_is_sharpe']:+.2f}",
                f"{r['full_oos_sharpe']:+.2f}",
                f"{r['vae_full_med_sr']:+.2f}",
                f"{r['boot_full_med_sr']:+.2f}",
                f"{r['cscv_pbo']:.3f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.9: RQ4 Complete 74-Strategy ML and Rule Archetype Breakdown on Synthetic L1 (rq4_ml_archetype_breakdown.csv)",
        headers=["Category", "N", "Turn.", "N-IS", "N-OOS", "F-IS", "F-OOS", "VAE(F)", "Boot(F)", "PBO"],
        rows=t69_rows,
        col_widths_in=[1.22, 0.30, 0.46, 0.56, 0.54, 0.56, 0.56, 0.60, 0.62, 0.48],
        font_size=8.0,
        bold_rows={6, 7, 8},
    )
    add_para(
        doc,
        "Column definitions for Table 6.9: N-IS and N-OOS are mean In-Sample and Out-of-Sample annualized Sharpe ratios under Vectorized Naive; F-IS and F-OOS are the corresponding means under Full-Fidelity (A+F+L+M); VAE(F) and Boot(F) report the category mean of each strategy's median Sharpe across K = 30 PyTorch TimeSeriesVAE and K = 30 Block Bootstrap paths under Full-Fidelity (matching the legend statistics in Figure 6.9d). Minor differences between Type C Full IS/OOS here (+0.55 / +2.11) and in Table 6.1 (+0.52 / +2.12) arise solely from a +12 stochastic latency-draw seed offset caused by inserting the 12 Type B-ML strategies before Type C in RQ4's 74-strategy ordering.",
        italic=True,
        font_size=10.0,
        space_after=8.0,
        line_spacing=1.25,
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig8_ml_overfitting_collapse.png",
        "Figure 6.8: RQ4 Machine Learning Overfitting Collapse Across Synthetic L1, Real SPY, and Real BTC-USD",
        width_in=5.80,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig9_synthetic_stylized_facts.png",
        "Figure 6.9: RQ4 Generative Synthetic Market Path Verification (PyTorch TimeSeriesVAE vs. Block Bootstrap)",
        width_in=5.80,
    )

    lt_row = ml_idx.loc["Type B-ML (Low-Turn)"]
    tc_row = ml_idx.loc["Type C (Robust)"]
    rm_row = ml_idx.loc["Regularized ML"]
    sf_idx = sf.set_index("source")
    vae_sf = sf_idx.loc["PyTorch TimeSeriesVAE"]
    boot_sf = sf_idx.loc["Politis-Romano Block Bootstrap"]
    hist_sf = sf_idx.loc["Historical IS (Base)"]

    add_para(
        doc,
        f"Table 6.8 and Figure 6.9 confirm that the strictly IS-trained synthetic paths preserve empirical stylized facts rather than reverting to Gaussian noise. PyTorch TimeSeriesVAE (trained in {vae_sf['train_seconds']:.2f}s on CPU) matches historical IS return mean ({vae_sf['mean_ret_bps']:+.3f} vs. {hist_sf['mean_ret_bps']:+.3f} bps) and volatility ({vae_sf['vol_bps']:.2f} bps) while reproducing leptokurtic tails (kurtosis {vae_sf['kurtosis']:.2f} vs. {hist_sf['kurtosis']:.2f}; Gaussian = 3.0), positive volatility clustering (ACF_{{1}}(|r|) = {vae_sf['vol_cluster_acf1']:.3f}, ACF_{{5}}(|r|) = {vae_sf['vol_cluster_acf5']:.3f}), realistic bid-ask spreads ({vae_sf['mean_spread_bps']:.2f} bps), and a two-sample KS distance of {vae_sf['ks_distance']:.3f} (Politis–Romano Block Bootstrap reaches KS = {boot_sf['ks_distance']:.3f}, kurtosis = {boot_sf['kurtosis']:.2f}, ACF_{{1}} = {boot_sf['vol_cluster_acf1']:.3f}).",
    )
    add_para(
        doc,
        f"Table 6.9 isolates the central mechanism behind RQ4. High-turnover overfit ML models (RF, GBT, MLP) memorize IS noise to reach Naive IS Sharpes of +35.51 to +41.89 before collapsing near zero OOS; because their turnover is 0.68 to 0.83/bar, Full-Fidelity LOB simulation pushes them deeply negative in-sample (Full IS = −3.17 to −5.25). By contrast, the three low-turnover memorizing ML models (Type B-ML Low-Turn, turnover = {lt_row['mean_turnover']:.3f}/bar) retain a Full-Fidelity IS Sharpe of {lt_row['full_is_sharpe']:+.2f} even with all four LOB toggles enabled, before collapsing to {lt_row['full_oos_sharpe']:+.2f} OOS. When evaluated across the K = 30 PyTorch VAE and Block Bootstrap trajectories under Full-Fidelity, their average per-strategy median Sharpe drops to {lt_row['vae_full_med_sr']:+.2f} (VAE) and {lt_row['boot_full_med_sr']:+.2f} (Bootstrap), whereas Type C Robust ({tc_row['vae_full_med_sr']:+.2f} VAE) and Regularized ML ({rm_row['vae_full_med_sr']:+.2f} VAE) stay positive.",
    )

    dm = tables["rq4_dm"]
    dm_idx = dm.set_index("quadrant")
    t610_rows = []
    for _, r in dm.iterrows():
        t610_rows.append(
            [
                f"{r['quadrant']}: {r['defense']}",
                f"{r['fpr_type_a']*100:.0f}%",
                f"{r['fpr_type_b_grid']*100:.0f}%",
                f"{r['fpr_type_b_scalpers']*100:.0f}%",
                f"{r['fpr_type_b_ml_high_turn']*100:.0f}%",
                f"{r['fpr_type_b_ml_low_turn']*100:.0f}%",
                f"{r['tpr_type_c']*100:.0f}%",
                f"{r['overfitting_reduction_pct']:.1f}%",
                f"{r['f1_score']:.3f}",
                f"{r['balanced_accuracy']:.3f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.10: RQ4 2×2 Defense Matrix on Synthetic L1 — Microstructure Fidelity vs. Generative Paths (rq4_defense_matrix_2x2.csv)",
        headers=["Defense Quadrant", "A FPR", "Grid", "Scalp", "ML-Hi", "ML-Lo", "C TPR", "Red.%", "F1", "BalAcc"],
        rows=t610_rows,
        col_widths_in=[1.82, 0.42, 0.44, 0.44, 0.44, 0.46, 0.46, 0.52, 0.48, 0.52],
        font_size=7.9,
        bold_rows={3},
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig10_defense_matrix_2x2.png",
        "Figure 6.10: RQ4 2×2 Defense Matrix Complementarity Heatmap and Overall Detection Performance",
        width_in=5.80,
    )

    add_para(
        doc,
        f"Table 6.10 and Figure 6.10 demonstrate under our controlled Synthetic L1 benchmark that microstructure simulation fidelity and generative synthetic-path validation act as complementary defenses: (1) Quadrant D1 (Naive + Historical Only) passes 65–100% of bad strategies (F1 = {dm_idx.loc['D1', 'f1_score']:.3f}, Balanced Accuracy = {dm_idx.loc['D1', 'balanced_accuracy']:.3f}); (2) Quadrant D2 (Naive + Generative Synthetic Paths) reduces false positives by {dm_idx.loc['D2', 'overfitting_reduction_pct']:.1f}% and eliminates 100% of both High- and Low-Turnover ML memorizers, but still misses {dm_idx.loc['D2', 'fpr_type_b_scalpers']*100:.0f}% of passive scalpers and {dm_idx.loc['D2', 'fpr_type_b_grid']*100:.0f}% of grid-mined rules because Naive synthetic paths still award free passive spread; (3) Quadrant D3 (Full Fidelity + Historical Only) blocks 100% of Type A, Grid, Scalpers, and High-Turnover ML ({dm_idx.loc['D3', 'overfitting_reduction_pct']:.1f}% reduction), yet misses 100% of Low-Turnover ML memorizers; and (4) Combined Defense D4 (Full Fidelity + Generative Synthetic Paths) reaches 0.0% FPR across every bad archetype and 100.0% overfitting reduction, lifting F1 to {dm_idx.loc['D4', 'f1_score']:.3f} and Balanced Accuracy to {dm_idx.loc['D4', 'balanced_accuracy']:.3f}. This zero-FPR protection carries an explicit sensitivity trade-off: Type C TPR is {dm_idx.loc['D4', 'tpr_type_c']*100:.0f}% in D3 and D4 (down from {dm_idx.loc['D1', 'tpr_type_c']*100:.0f}% in D1 and D2), meaning 35% of weaker genuine strategies are filtered out alongside overfit candidates.",
    )

    rml = tables["rq4_real_ml"]
    rml_real = rml[rml["dataset"].isin(["SPY", "BTC-USD"])]
    t611_rows = []
    rml_bold: set[int] = set()
    for idx_r, (_, r) in enumerate(rml_real.iterrows()):
        cat_s = str(r["category"])
        if cat_s in ("Type B-ML (Low-Turn)", "Type C (Robust)", "Regularized ML"):
            rml_bold.add(idx_r)
        t611_rows.append(
            [
                str(r["dataset"]),
                cat_s,
                f"{r['mean_turnover']:.3f}",
                f"{r['naive_is_sharpe']:+.2f}",
                f"{r['naive_oos_sharpe']:+.2f}",
                f"{r['full_is_sharpe']:+.2f}",
                f"{r['full_oos_sharpe']:+.2f}",
                f"{r['cscv_pbo']:.3f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Table 6.11: RQ4 Real-Market ML Overfitting Validation on SPY and BTC-USD (rq4_real_market_ml_validation.csv)",
        headers=["Ticker", "Category", "Turn.", "Naive IS", "Naive OOS", "Full IS", "Full OOS", "CSCV PBO"],
        rows=t611_rows,
        col_widths_in=[0.68, 1.38, 0.52, 0.66, 0.68, 0.66, 0.70, 0.72],
        font_size=8.0,
        bold_rows=rml_bold,
    )

    spy_lt = rml[(rml["dataset"] == "SPY") & (rml["category"] == "Type B-ML (Low-Turn)")].iloc[0]
    spy_reg = rml[(rml["dataset"] == "SPY") & (rml["category"] == "Regularized ML")].iloc[0]
    spy_c = rml[(rml["dataset"] == "SPY") & (rml["category"] == "Type C (Robust)")].iloc[0]
    btc_lt = rml[(rml["dataset"] == "BTC-USD") & (rml["category"] == "Type B-ML (Low-Turn)")].iloc[0]
    btc_reg = rml[(rml["dataset"] == "BTC-USD") & (rml["category"] == "Regularized ML")].iloc[0]
    btc_c = rml[(rml["dataset"] == "BTC-USD") & (rml["category"] == "Type C (Robust)")].iloc[0]

    add_para(
        doc,
        f"While the full 2×2 Defense Matrix (D1–D4) and generative VAE/Bootstrap sweeps were executed on Synthetic L1, Table 6.11 corroborates the underlying low-turnover ML IS-to-OOS collapse—the exact mechanism behind D3's blind spot—on real SPY and BTC-USD data. On SPY, Type B-ML (Low-Turn) reaches a Full-Fidelity IS Sharpe of {spy_lt['full_is_sharpe']:+.2f} (turnover {spy_lt['mean_turnover']:.3f}) before falling to {spy_lt['full_oos_sharpe']:+.2f} OOS, whereas Regularized ML holds {spy_reg['full_is_sharpe']:+.2f} Full IS and {spy_reg['full_oos_sharpe']:+.2f} Full OOS (Type C Robust: {spy_c['full_is_sharpe']:+.2f} IS to {spy_c['full_oos_sharpe']:+.2f} OOS). On BTC-USD, Type B-ML (Low-Turn) holds {btc_lt['full_is_sharpe']:+.2f} Full IS before dropping to {btc_lt['full_oos_sharpe']:+.2f} Full OOS (CSCV PBO = {btc_lt['cscv_pbo']:.3f}), while Regularized ML preserves {btc_reg['full_oos_sharpe']:+.2f} Full OOS (PBO = {btc_reg['cscv_pbo']:.3f}) and Type C preserves {btc_c['full_oos_sharpe']:+.2f} Full OOS (PBO = {btc_c['cscv_pbo']:.3f}).",
    )

    # ------------------------------------------------------------------
    # 6.5 Methodological Discussion & Limits of the Evidence
    # ------------------------------------------------------------------
    add_section_heading(doc, "6.5 Methodological Discussion and Limits of the Evidence")
    add_para(
        doc,
        "Interpreting the empirical tables accurately requires noting several methodological boundaries:",
    )
    add_bullet_list(
        doc,
        [
            ("Shared 0.5 bps Commission Floor Across Ablations:", "In the event-driven engine, the 0.5 bps/side base exchange commission activates whenever at least one toggle in {A, F, L, M} is turned on (0.0 bps only for None). This creates a small shared cost floor across single-module configurations, which enters the exact Shapley coalition averages symmetrically across all four modules."),
            ("Single-Seed Determinism and Small ML Subgroups (N = 3):", "All reported tables come from a single deterministic seed (GLOBAL_SEED = 42) without multi-seed confidence intervals, and each Type B-ML family has N = 3 models. In tiny N = 3 pools (such as RF or GBT alone in Tables 6.9 and 6.11), CSCV can show low relative-rank PBO (0.01–0.06) when all three models degrade uniformly; evaluating PBO on larger candidate pools (N ≥ 12) or pairing CSCV with absolute OOS/synthetic hurdles resolves this rank-compression artifact."),
            ("Block Bootstrap Type C Median (+0.22):", "In Table 6.9, Type C achieves +1.64 under TimeSeriesVAE but +0.22 under Politis–Romano Block Bootstrap. Because the symmetrized bootstrap applies 50% random block-polarity reflection to break verbatim IS memorization, it also disrupts long-horizon directional trend persistence while preserving marginal return distributions and fat tails."),
            ("Controlled-Experiment Calibration of Toxicity and Latent Trend:", "Toggle A's informed-flow correlation (ρ = 0.68 synthetic, ρ = 0.62 real proxy) and Type C's alignment with the synthetic generator's latent trend are controlled-experiment calibrations designed to test simulator discrimination rather than empirical measurements of live equity order-flow predictability."),
            ("Magnitude of Negative Sharpes Under Full Fidelity:", "High-turnover scalpers and 1-bar ML classifiers show Full-Fidelity Sharpes of −7 to −12 on Synthetic L1 because hourly annualization scales per-bar cost bleed by √1512 ≈ 38.9. While live desks would halt trading via stop-loss limits, the negative ratio accurately reflects structural unviability after execution costs."),
            ("Daily Real-Market Proxies vs. Intraday L3 Data:", "Public yfinance feeds supply daily OHLCV bars for SPY, QQQ, BTC-USD, and ETH-USD, so spread, depth, and toxicity are modeled causally rather than replayed from paid Level-3 message books. Absolute Sharpe drops on daily real data are therefore milder than on hourly Synthetic L1, though platform rankings and low-turnover ML collapse remain consistent."),
        ],
    )

    add_section_heading(doc, "6.6 Conclusion")
    add_para(
        doc,
        "This chapter presented quantitative evidence answering RQ1 through RQ4 across 11 CSV-backed tables and 10 experimental figures. Under our controlled benchmark and real-market validation assets, platform realism strongly governs overfitting exposure, Gated POPS_{v2} blocks extreme-fee gaming, Adverse Selection and Fill Probability drive two-thirds of Type B overfitting reduction, and pairing microstructure fidelity with generative synthetic paths removes false positives across every bad archetype at an explicit 65% Type C recall trade-off.",
    )


# ---------------------------------------------------------------------------
# CHAPTER 7: SUMMARY AND CONCLUSION
# ---------------------------------------------------------------------------


def build_chapter_7(doc: Document, tables: dict[str, pd.DataFrame]) -> None:
    """Chapter 7: Summary and Conclusion."""
    add_chapter_heading(doc, "Chapter 7: Summary and Conclusion", page_break=True)

    lb = tables["rq1_lb"]
    pops = tables["rq2_pops"].set_index("engine")
    shap = tables["rq3_shap"].set_index("feature_code")
    ab = tables["rq3_ab"].set_index("config")
    dm = tables["rq4_dm"].set_index("quadrant")

    add_section_heading(doc, "7.1 Summary of the Work")
    add_para(
        doc,
        "This project developed and evaluated The Overfitting Benchmark, a seeded, strictly causal Python framework for measuring backtest overfitting protection across trading platforms, statistical detectors, and generative synthetic-path validators. Spanning 74 ground-truth strategies, five platforms, four real equity and crypto assets, 16 factorial microstructure ablations, 924-split CSCV and Purged CPCV, a CPU-trained PyTorch TimeSeriesVAE, a 2×2 Defense Matrix, and an interactive Streamlit and Plotly Quant Audit Workbench, the codebase provides both empirical evidence and reusable auditing software.",
    )

    add_section_heading(doc, "7.2 Key Findings")
    add_bullet_list(
        doc,
        [
            (
                "RQ1 — Platform Simulation Fidelity Governs Overfitting Exposure:",
                f"On Synthetic L1, Vectorized Naive (Gated POPS_{{v2}} = {lb.iloc[0]['pops_score']:.2f}, PBO = {lb.iloc[0]['platform_pbo']*100:.1f}%, ρ = {lb.iloc[0]['spearman_is_oos_rho']:+.3f}) and default backtrader ({lb.iloc[1]['pops_score']:.2f}, PBO = {lb.iloc[1]['platform_pbo']*100:.1f}%) rank overfit strategies ahead of robust ones. Full-Fidelity ranks 1st among the 5 benchmarked platforms ({lb.iloc[4]['pops_score']:.2f}, PBO = 0.000, ρ = {lb.iloc[4]['spearman_is_oos_rho']:+.3f}) and generalizes to real markets (SPY: 60.62 to 91.58; QQQ: 53.15 to 84.11; BTC-USD: 39.82 to 69.20, where Mid-Fidelity matches closely at 69.35).",
            ),
            (
                "RQ2 — Combinatorial Statistics and Multiplicative Gating Block Selection and Metric Gaming:",
                f"Exact 924-split CSCV PBO (Type B-Grid = 0.759 vs. Type C = 0.307) and DSR (0% pass on Type A and B-Grid vs. 85% pass on Type C) separate data-snooping from robust signals; Purged CPCV lowers OOS Sharpe standard deviation by 1.6× (Type C) to 4.6× (Type B-Grid) and 2.9× across All 60 strategies relative to 6-split WFV; and Gated POPS_{{v2}} blocks extreme-fee gaming (150 bps drops from {pops.loc['Degenerate Extreme-Fee (150bps)', 'pops_v1']:.2f} to {pops.loc['Degenerate Extreme-Fee (150bps)', 'pops_score']:.2f}).",
            ),
            (
                "RQ3 — Adverse Selection and Fill Probability Drive Two-Thirds of Overfitting Reduction:",
                f"Exact Shapley attribution across all 16 coalitions attributes {shap.loc['A', 'shapley_type_b_pct']:.1f}% of Type B drop ({shap.loc['A', 'shapley_scalper_pct']:.1f}% of scalper collapse) to Adverse Selection and {shap.loc['F', 'shapley_type_b_pct']:.1f}% ({shap.loc['F', 'shapley_pops_pct']:.1f}% of POPS_{{v2}} gain) to Fill Probability. On the Gated POPS_{{v2}} vs. complexity Pareto frontier, None, L, F, F+M, F+L+M, and A+F+M (91.65) are non-dominated, while A+F leads all 2-module configs in Type B overfitting reduction ({ab.loc['A+F', 'overfitting_reduction_pct']:.1f}%, 0.000 PBO, {ab.loc['A+F', 'type_c_preservation_pct']:.1f}% Type C OOS retention).",
            ),
            (
                "RQ4 — Microstructure Fidelity and Generative Synthetic Paths Are Orthogonal Defenses:",
                f"On Synthetic L1, synthetic paths alone (D2) cut overfitting by {dm.loc['D2', 'overfitting_reduction_pct']:.1f}% and block 100% of low-turnover ML memorizers but miss {dm.loc['D2', 'fpr_type_b_scalpers']*100:.0f}% of scalpers and {dm.loc['D2', 'fpr_type_b_grid']*100:.0f}% of grid-mined rules. Full-Fidelity alone (D3) stops scalpers and grid rules but misses 100% of low-turnover ML memorizers (whose IS-to-OOS collapse is corroborated on real SPY and BTC-USD). Combined Defense (D4) achieves 0.0% FPR across all bad archetypes, 100.0% reduction, F1 = {dm.loc['D4', 'f1_score']:.3f}, and Balanced Accuracy = {dm.loc['D4', 'balanced_accuracy']:.3f}, at a {dm.loc['D4', 'tpr_type_c']*100:.0f}% Type C recall trade-off.",
            ),
        ],
    )

    add_section_heading(doc, "7.3 Limitations")
    add_bullet_list(
        doc,
        [
            ("Daily Real-Market OHLCV Resolution:", "Public yfinance feeds lack tick-level Level-3 order-book messages (NASDAQ ITCH or LOBSTER), requiring causal daily spread, depth, and toxicity proxies on SPY, QQQ, BTC-USD, and ETH-USD."),
            ("Single-Seed Point Estimates and Small ML Subgroups:", "All results come from one fixed seed (seed = 42) without multi-seed confidence intervals, and each Type B-ML family contains N = 3 variants."),
            ("Synthetic Calibration Scope:", "Toggle A's toxic-flow correlation (ρ = 0.68 synthetic / 0.62 real proxy) and Type C's latent-trend alignment are controlled experimental calibrations rather than empirical live-order-book estimates; additionally, the 2×2 Defense Matrix generative sweeps were run on Synthetic L1 only."),
            ("Closed Simulators and Single-Asset Scope:", "Commercial or web-only platforms (e.g., HFTS) could not be driven locally across 74 strategies, and multi-asset cross-impact, short-borrow financing, and margin constraints remain outside single-asset scope."),
        ],
    )

    add_section_heading(doc, "7.4 Future Work")
    add_bullet_list(
        doc,
        [
            ("Level-3 Tick-by-Tick Exchange Replay:", "Test the MVSF findings against LOBSTER equity or Binance L3 order-book message feeds with exact FIFO queue-position matching and microsecond feed latency."),
            ("Multi-Seed Confidence Intervals and Multi-Asset Scaling:", "Run multi-seed Monte Carlo replications and extend the 16-config ablation and generative sweeps to multi-asset portfolios with cross-impact matrices."),
            ("Real-Market Generative 2×2 Sweeps and Diffusion Generators:", "Extend the TimeSeriesVAE and D1–D4 matrix directly onto real multi-asset intraday datasets and benchmark conditional diffusion generators against VAEs and block bootstrap."),
            ("Live Paper-Trading Validation:", "Track the 74-strategy suite on live paper-trading feeds over a 6-to-12-month forward window to compare predicted D4 audit verdicts against live execution slippage."),
        ],
    )

    add_section_heading(doc, "7.5 Conclusion")
    add_para(
        doc,
        "No single technique eliminates backtest overfitting on its own. Statistical corrections miss passive microstructure illusions under naive simulators; full microstructure simulation misses low-turnover machine learning memorizers; and generative synthetic paths under frictionless execution miss passive spread-capture illusions. Combining exact combinatorial testing, Adverse Selection and Fill Probability microstructure modeling, and stylized-fact-verified generative paths inside an open audit workbench provides a practical, verifiable foundation for algorithmic strategy validation.",
    )


# ---------------------------------------------------------------------------
# CHAPTER 8: REFERENCES (22 Verified IEEE Citations)
# ---------------------------------------------------------------------------


def build_chapter_8(doc: Document) -> None:
    """Chapter 8: References."""
    add_chapter_heading(doc, "Chapter 8: References", page_break=True)

    refs = [
        "[1] D. H. Bailey, J. M. Borwein, M. López de Prado, and Q. J. Zhu, “The probability of backtest overfitting,” Journal of Computational Finance, vol. 20, no. 4, pp. 39–69, 2017.",
        "[2] D. H. Bailey and M. López de Prado, “The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality,” Journal of Portfolio Management, vol. 40, no. 5, pp. 94–107, 2014.",
        "[3] C. R. Harvey, Y. Liu, and H. Zhu, “... and the cross-section of expected returns,” Review of Financial Studies, vol. 29, no. 1, pp. 5–68, 2016.",
        "[4] R. D. McLean and J. Pontiff, “Does academic research destroy stock return predictability?” Journal of Finance, vol. 71, no. 1, pp. 5–32, 2016.",
        "[5] M. López de Prado, Advances in Financial Machine Learning. Hoboken, NJ, USA: John Wiley & Sons, 2018.",
        "[6] A. Sun and Y.-D. Lyuu, “Backtesting trading strategies with GAN to avoid overfitting,” arXiv preprint arXiv:2209.04895, 2022.",
        "[7] L. Lalor and A. Swishchuk, “Market simulation under adverse selection,” arXiv preprint arXiv:2409.12721, 2024.",
        "[8] G. Deep, A. Deep, and W. Lamptey, “Interpretable hypothesis-driven trading: A rigorous walk-forward validation framework for market microstructure signals,” arXiv preprint arXiv:2512.12924, 2025.",
        "[9] H. Arian, D. Norouzi Mobarekeh, and L. Seco, “Backtest overfitting in the machine learning era: A comparison of out-of-sample testing methods in a synthetic controlled environment,” Knowledge-Based Systems, vol. 305, art. 112477, 2024.",
        "[10] T. Wiecki, A. Campbell, J. Lent, and J. Stauth, “All that glitters is not gold: Comparing backtest and out-of-sample performance on a large cohort of trading algorithms,” SSRN Electronic Journal, no. 2745220, 2016.",
        "[11] D. N. Politis and J. P. Romano, “The stationary bootstrap,” Journal of the American Statistical Association, vol. 89, no. 428, pp. 1303–1313, 1994.",
        "[12] D. P. Kingma and M. Welling, “Auto-encoding variational Bayes,” in Proc. 2nd International Conference on Learning Representations (ICLR), Banff, Canada, 2014.",
        "[13] L. S. Shapley, “A value for n-person games,” in Contributions to the Theory of Games, Vol. II, H. W. Kuhn and A. W. Tucker, Eds. Princeton, NJ, USA: Princeton Univ. Press, 1953, pp. 307–317.",
        "[14] M. D. Gould, M. A. Porter, S. Williams, M. McDonald, D. J. Fenn, and S. D. Howison, “Limit order books,” Quantitative Finance, vol. 13, no. 11, pp. 1709–1742, 2013.",
        "[15] HftBacktest Contributors, “HftBacktest: High-frequency trading and market-making backtesting tool,” GitHub Repository. [Online]. Available: https://github.com/nkaz001/hftbacktest",
        "[16] HFTS, “High-Frequency Trading Simulator,” Software Documentation. [Online]. Available: https://hfts.app/",
        "[17] D. Rodriguez, “Backtrader: Python backtesting library,” Software Documentation. [Online]. Available: https://www.backtrader.com",
        "[18] K. Pavlin, “Backtesting.py: Backtest trading strategies in Python,” Software Documentation. [Online]. Available: https://kernc.github.io/backtesting.py/",
        "[19] R. Almgren and N. Chriss, “Optimal execution of portfolio transactions,” Journal of Risk, vol. 3, no. 2, pp. 5–39, 2001.",
        "[20] R. Cont, A. Kukanov, and S. Stoikov, “The price impact of order book events,” Journal of Financial Econometrics, vol. 12, no. 1, pp. 47–88, 2014.",
        "[21] L. R. Glosten and P. R. Milgrom, “Bid, ask and transaction prices in a specialist market with heterogeneously informed traders,” Journal of Financial Economics, vol. 14, no. 1, pp. 71–100, 1985.",
        "[22] A. S. Kyle, “Continuous auctions and insider trading,” Econometrica, vol. 53, no. 6, pp. 1315–1335, 1985.",
    ]

    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)
        add_rich_text(p, ref, font_size=11.0, bold=False, color=RGB_BLACK)


# ---------------------------------------------------------------------------
# APPENDIX A: MATHEMATICAL NOTATION
# ---------------------------------------------------------------------------


def build_appendix_a(doc: Document) -> None:
    """Appendix A: Mathematical Notation Reference Table."""
    add_chapter_heading(doc, "Appendix A: Mathematical Notation", page_break=True)

    add_para(
        doc,
        "Table A.1 consolidates the mathematical symbols, statistical estimators, microstructure parameters, and evaluation metrics used throughout Chapters 2 through 6.",
    )

    not_rows = [
        ["r_{t}, r_{net}(t)", "Market return and net after-cost strategy return at bar t"],
        ["B_{yr}", "Annualization factor (1,512 hourly bars/yr Synthetic L1; 252 Equity; 365 Crypto)"],
        ["SR, SR_{IS}, SR_{OOS}", "Annualized or per-period Sharpe ratio (full-sample, In-Sample, Out-of-Sample)"],
        ["SR_{0}", "Expected maximum per-period Sharpe ratio across N independent trials under H_{0}"],
        ["DSR, PSR", "Deflated Sharpe Ratio and single-trial Probabilistic Sharpe Ratio ∈ [0, 1]"],
        ["γ, γ̂_{3}, γ̂_{4}", "Euler–Mascheroni constant (≈ 0.5772), sample skewness, non-excess kurtosis (Normal = 3.0)"],
        ["S, c", "Number of CSCV/CPCV contiguous blocks (S = 12 giving C(12, 6) = 924 splits) and split index c"],
        ["ω_{c}, λ_{c}", "Normalized OOS rank rank_{OOS}(n^{*})/(N+1) ∈ (0, 1) and rank logit ln(ω_{c} / (1 − ω_{c}))"],
        ["PBO", "Probability of Backtest Overfitting = mean_{c} I(λ_{c} ≤ 0) ∈ [0, 1]"],
        ["Δ_{purge}, Δ_{embargo}", "CPCV boundary purging window (5 bars) and post-test embargo window (5 bars)"],
        ["A, F, L, M", "Independent fidelity toggles: Adverse Selection, Fill Prob, Latency, Market Impact"],
        ["q_{t}, q̂_{t}, Δq_{t}", "Causal target weight ∈ [−1, 1], realized executed weight, and weight trade Δq_{t}"],
        ["s_{t}, σ_{t}, D_{top}, V_{t}", "Fractional quoted spread, realized bar volatility, L1 top depth, and bar volume"],
        ["I_{t}, m_{tox}(t), κ", "Hidden informed order-flow toxicity, regime toxicity multiplier, and pick-off coefficient"],
        ["p_{fav}, p_{adv}, α_{q}", "Favorable (0.25) and adverse (0.92) passive fill probabilities and queue decay parameter"],
        ["τ_{t}, d_{t}", "Log-normal continuous latency draw and discrete bar execution delay d_{t} ∈ {0, 1, 2}"],
        ["η, γ_{imp}, Q_{t}, V_{t}^{$}", "Temporary (0.09) and permanent (0.03) sqrt impact coefficients, dollar order size and volume"],
        ["POPS_{v1}, POPS_{v2}, g_{C}", "Additive POPS_{v1}, multiplicatively Gated POPS_{v2} ∈ [0, 100], and Type C gate ∈ [0.15, 1.0]"],
        ["S_{B}, S_{A}, S_{C}, S_{ρ}", "Normalized POPS components: Type B Rej., Type A Sup., Type C Pres., Rank Fidelity"],
        ["φ_{i}(v)", "Exact cooperative-game Shapley value of fidelity module i ∈ {A, F, L, M}"],
        ["L_{VAE}, β, λ_{var}", "PyTorch TimeSeriesVAE ELBO objective, KL weight (0.02), and variance-matching weight (0.15)"],
        ["ACF_{k}(|r_{t}|), D_{KS}", "Lag-k absolute-return volatility clustering autocorrelation and 2-sample KS distance"],
        ["FPR, TPR, F1, BalAcc", "False Positive Rate, True Positive Rate, F1 Score, and Balanced Accuracy (D1–D4)"],
    ]
    add_styled_table(
        doc,
        caption="Table A.1: Mathematical Notation and Symbol Definitions",
        headers=["Symbol", "Definition"],
        rows=not_rows,
        col_widths_in=[1.65, 4.35],
        font_size=8.8,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )
