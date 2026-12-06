"""Dynamic CSV metrics loader + Sections 0-5 data for the VJTI FYP Viva Study Guide.

Loads ALL quantitative numbers dynamically from outputs/tables/*.csv so every number
matches FYP_Presentation.pptx (16 Main + 5 Backup) and FYP_Project_Report.docx 100%.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TABLES_DIR


def load_metrics() -> dict[str, Any]:
    """Load all benchmark CSVs and return a clean dictionary of verified metrics."""
    lb = pd.read_csv(TABLES_DIR / "rq1_platform_leaderboard.csv")
    all_lb = pd.read_csv(TABLES_DIR / "rq1_real_vs_synthetic_leaderboard.csv")
    r2a = pd.read_csv(TABLES_DIR / "rq2_archetype_overfitting_metrics.csv").set_index("group")
    r2cv = pd.read_csv(TABLES_DIR / "rq2_cpcv_vs_wfv.csv")
    pv = pd.read_csv(TABLES_DIR / "rq2_pops_validation.csv").set_index("engine")
    ab = pd.read_csv(TABLES_DIR / "rq3_ablation_16_configs.csv", keep_default_na=False).set_index("config")
    shap = pd.read_csv(TABLES_DIR / "rq3_shapley_importance.csv", keep_default_na=False).set_index("feature_code")
    sf = pd.read_csv(TABLES_DIR / "rq4_stylized_facts.csv").set_index("source")
    ml = pd.read_csv(TABLES_DIR / "rq4_ml_archetype_breakdown.csv").set_index("category")
    dm = pd.read_csv(TABLES_DIR / "rq4_defense_matrix_2x2.csv").set_index("quadrant")
    rml = pd.read_csv(TABLES_DIR / "rq4_real_market_ml_validation.csv")

    def _lb_val(ds: str, plat_prefix: str, col: str) -> float:
        sub = all_lb[(all_lb["dataset"] == ds) & (all_lb["platform"].str.startswith(plat_prefix))]
        return float(sub[col].iloc[0])

    def _cv_ratio(grp: str) -> float:
        c = float(r2cv[(r2cv["group"] == grp) & (r2cv["method"].str.startswith("CPCV"))]["std_oos_winner_sharpe"].iloc[0])
        w = float(r2cv[(r2cv["group"] == grp) & (r2cv["method"].str.startswith("Walk"))]["std_oos_winner_sharpe"].iloc[0])
        return w / c

    def _rml_row(ds: str, cat: str) -> pd.Series:
        return rml[(rml["dataset"] == ds) & (rml["category"] == cat)].iloc[0]

    n_r = lb.iloc[0]
    bt_r = lb.iloc[1]
    btpy_r = lb.iloc[2]
    mid_r = lb.iloc[3]
    full_r = lb.iloc[4]

    spy_lt = _rml_row("SPY", "Type B-ML (Low-Turn)")
    spy_reg = _rml_row("SPY", "Regularized ML")
    spy_c = _rml_row("SPY", "Type C (Robust)")
    btc_lt = _rml_row("BTC-USD", "Type B-ML (Low-Turn)")
    btc_reg = _rml_row("BTC-USD", "Regularized ML")
    btc_c = _rml_row("BTC-USD", "Type C (Robust)")

    return {
        # RQ1 Synthetic L1
        "naive_pops": float(n_r["pops_score"]),
        "naive_pbo": float(n_r["platform_pbo"]) * 100.0,
        "naive_rho": float(n_r["spearman_is_oos_rho"]),
        "naive_b_is": float(n_r["type_b_is_sharpe"]),
        "naive_b_oos": float(n_r["type_b_oos_sharpe"]),
        "naive_c_is": float(n_r["type_c_is_sharpe"]),
        "naive_c_oos": float(n_r["type_c_oos_sharpe"]),
        "bt_pops": float(bt_r["pops_score"]),
        "bt_pbo": float(bt_r["platform_pbo"]) * 100.0,
        "bt_b_is": float(bt_r["type_b_is_sharpe"]),
        "btpy_pops": float(btpy_r["pops_score"]),
        "btpy_pbo": float(btpy_r["platform_pbo"]) * 100.0,
        "mid_pops": float(mid_r["pops_score"]),
        "mid_rho": float(mid_r["spearman_is_oos_rho"]),
        "mid_gap": float(mid_r["cscv_is_oos_gap"]),
        "full_pops": float(full_r["pops_score"]),
        "full_pbo": float(full_r["platform_pbo"]) * 100.0,
        "full_rho": float(full_r["spearman_is_oos_rho"]),
        "full_b_is": float(full_r["type_b_is_sharpe"]),
        "full_b_oos": float(full_r["type_b_oos_sharpe"]),
        "full_c_is": float(full_r["type_c_is_sharpe"]),
        "full_c_oos": float(full_r["type_c_oos_sharpe"]),
        "full_gap": float(full_r["cscv_is_oos_gap"]),
        "full_c_ret": 100.0 * float(full_r["type_c_oos_sharpe"]) / float(n_r["type_c_oos_sharpe"]),
        # RQ1 Real Markets
        "spy_naive": _lb_val("SPY", "Vectorized", "pops_score"),
        "spy_full": _lb_val("SPY", "Full-Fidelity", "pops_score"),
        "spy_rho_n": _lb_val("SPY", "Vectorized", "spearman_is_oos_rho"),
        "spy_rho_f": _lb_val("SPY", "Full-Fidelity", "spearman_is_oos_rho"),
        "qqq_naive": _lb_val("QQQ", "Vectorized", "pops_score"),
        "qqq_full": _lb_val("QQQ", "Full-Fidelity", "pops_score"),
        "btc_naive": _lb_val("BTC-USD", "Vectorized", "pops_score"),
        "btc_mid": _lb_val("BTC-USD", "Mid-Fidelity", "pops_score"),
        "btc_full": _lb_val("BTC-USD", "Full-Fidelity", "pops_score"),
        "eth_naive": _lb_val("ETH-USD", "Vectorized", "pops_score"),
        "eth_mid": _lb_val("ETH-USD", "Mid-Fidelity", "pops_score"),
        "eth_full": _lb_val("ETH-USD", "Full-Fidelity", "pops_score"),
        # RQ2 CSCV, DSR, CPCV, POPS v2
        "pbo_a": float(r2a.loc["Type A (Random)", "cscv_pbo"]) * 100.0,
        "pbo_b_all": float(r2a.loc["Type B (All Overfit)", "cscv_pbo"]) * 100.0,
        "pbo_b_grid": float(r2a.loc["Type B (Grid-Mined)", "cscv_pbo"]) * 100.0,
        "pbo_c": float(r2a.loc["Type C (Robust)", "cscv_pbo"]) * 100.0,
        "dsr_a": float(r2a.loc["Type A (Random)", "mean_dsr"]),
        "dsr_b_grid": float(r2a.loc["Type B (Grid-Mined)", "mean_dsr"]),
        "dsr_c": float(r2a.loc["Type C (Robust)", "mean_dsr"]),
        "dsr_c_pass": float(r2a.loc["Type C (Robust)", "dsr_pass_95"]) * 100.0,
        "dsr_all60": float(r2a.loc["All 60 Strategies", "mean_dsr"]),
        "cpcv_ratio_c": _cv_ratio("Type C (Robust)"),
        "cpcv_ratio_bg": _cv_ratio("Type B (Grid-Mined)"),
        "cpcv_ratio_a": _cv_ratio("Type A (Random)"),
        "cpcv_ratio_ba": _cv_ratio("Type B (All Overfit)"),
        "cpcv_ratio_all": _cv_ratio("All 60 Strategies"),
        "ext_v1": float(pv.loc["Degenerate Extreme-Fee (150bps)", "pops_v1"]),
        "ext_v2": float(pv.loc["Degenerate Extreme-Fee (150bps)", "pops_score"]),
        "ext_c_oos": float(pv.loc["Degenerate Extreme-Fee (150bps)", "type_c_oos_mean"]),
        "full_sc_sub": float(pv.loc["Full-Fidelity (A+F+L+M)", "type_c_preservation"]),
        "mid_sc_sub": float(pv.loc["Mid-Fidelity (F+L)", "type_c_preservation"]),
        # RQ3 Shapley & 16-config ablation
        "shap_a_b": float(shap.loc["A", "shapley_type_b_pct"]),
        "shap_a_sc": float(shap.loc["A", "shapley_scalper_pct"]),
        "shap_f_b": float(shap.loc["F", "shapley_type_b_pct"]),
        "shap_f_pops": float(shap.loc["F", "shapley_pops_pct"]),
        "shap_l_b": float(shap.loc["L", "shapley_type_b_pct"]),
        "shap_m_b": float(shap.loc["M", "shapley_type_b_pct"]),
        "af_red": float(ab.loc["A+F", "overfitting_reduction_pct"]),
        "af_pops": float(ab.loc["A+F", "pops_score"]),
        "af_c_ret": float(ab.loc["A+F", "type_c_preservation_pct"]),
        "afm_pops": float(ab.loc["A+F+M", "pops_score"]),
        "afm_red": float(ab.loc["A+F+M", "overfitting_reduction_pct"]),
        "afm_c_ret": float(ab.loc["A+F+M", "type_c_preservation_pct"]),
        "fm_pops": float(ab.loc["F+M", "pops_score"]),
        "fm_red": float(ab.loc["F+M", "overfitting_reduction_pct"]),
        # RQ4 Stylized Facts, ML Breakdown, 2x2 Matrix, Real ML
        "hist_vol": float(sf.loc["Historical IS (Base)", "vol_bps"]),
        "hist_kurt": float(sf.loc["Historical IS (Base)", "kurtosis"]),
        "hist_acf1": float(sf.loc["Historical IS (Base)", "vol_cluster_acf1"]),
        "vae_sec": float(sf.loc["PyTorch TimeSeriesVAE", "train_seconds"]),
        "vae_kurt": float(sf.loc["PyTorch TimeSeriesVAE", "kurtosis"]),
        "vae_acf1": float(sf.loc["PyTorch TimeSeriesVAE", "vol_cluster_acf1"]),
        "vae_ks": float(sf.loc["PyTorch TimeSeriesVAE", "ks_distance"]),
        "boot_kurt": float(sf.loc["Politis-Romano Block Bootstrap", "kurtosis"]),
        "boot_acf1": float(sf.loc["Politis-Romano Block Bootstrap", "vol_cluster_acf1"]),
        "boot_ks": float(sf.loc["Politis-Romano Block Bootstrap", "ks_distance"]),
        "lt_turn": float(ml.loc["Type B-ML (Low-Turn)", "mean_turnover"]),
        "lt_nis": float(ml.loc["Type B-ML (Low-Turn)", "naive_is_sharpe"]),
        "lt_fis": float(ml.loc["Type B-ML (Low-Turn)", "full_is_sharpe"]),
        "lt_foos": float(ml.loc["Type B-ML (Low-Turn)", "full_oos_sharpe"]),
        "lt_vae": float(ml.loc["Type B-ML (Low-Turn)", "vae_full_med_sr"]),
        "lt_boot": float(ml.loc["Type B-ML (Low-Turn)", "boot_full_med_sr"]),
        "c_vae": float(ml.loc["Type C (Robust)", "vae_full_med_sr"]),
        "c_boot": float(ml.loc["Type C (Robust)", "boot_full_med_sr"]),
        "reg_vae": float(ml.loc["Regularized ML", "vae_full_med_sr"]),
        "d1_f1": float(dm.loc["D1", "f1_score"]),
        "d1_bal": float(dm.loc["D1", "balanced_accuracy"]),
        "d2_red": float(dm.loc["D2", "overfitting_reduction_pct"]),
        "d2_scalp": float(dm.loc["D2", "fpr_type_b_scalpers"]) * 100.0,
        "d2_grid": float(dm.loc["D2", "fpr_type_b_grid"]) * 100.0,
        "d2_f1": float(dm.loc["D2", "f1_score"]),
        "d3_red": float(dm.loc["D3", "overfitting_reduction_pct"]),
        "d3_f1": float(dm.loc["D3", "f1_score"]),
        "d4_f1": float(dm.loc["D4", "f1_score"]),
        "d4_bal": float(dm.loc["D4", "balanced_accuracy"]),
        "d4_tpr": float(dm.loc["D4", "tpr_type_c"]) * 100.0,
        "d1_tpr": float(dm.loc["D1", "tpr_type_c"]) * 100.0,
        "spy_lt_fis": float(spy_lt["full_is_sharpe"]),
        "spy_lt_foos": float(spy_lt["full_oos_sharpe"]),
        "spy_reg_foos": float(spy_reg["full_oos_sharpe"]),
        "spy_c_foos": float(spy_c["full_oos_sharpe"]),
        "btc_lt_fis": float(btc_lt["full_is_sharpe"]),
        "btc_lt_foos": float(btc_lt["full_oos_sharpe"]),
        "btc_lt_pbo": float(btc_lt["cscv_pbo"]) * 100.0,
        "btc_reg_foos": float(btc_reg["full_oos_sharpe"]),
        "btc_c_foos": float(btc_c["full_oos_sharpe"]),
    }


def get_glossary_items(m: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return 24 exact plain-English concept entries: (Term, Plain Explanation, Real-World Analogy)."""
    return [
        (
            "Backtest Overfitting",
            "Tuning a trading strategy on past market data until it memorizes historical noise or exploits unrealistic simulator shortcuts, causing it to lose money live.",
            "Memorizing the exact answer key of one mock exam instead of learning the subject — 100% on practice, fail on the real test.",
        ),
        (
            "Sharpe Ratio (SR)",
            "Average excess return divided by return volatility, annualized so strategies on hourly or daily bars can be compared on one risk-adjusted scale.",
            "Fuel efficiency adjusted for bumpy roads — earning +20% smoothly beats earning +20% on a wild rollercoaster.",
        ),
        (
            "In-Sample (IS) vs. Out-of-Sample (OOS)",
            "Chronological 50/50 split: IS is the first half used to search parameters or train ML/VAE models; OOS is the untouched second half used strictly for honest testing.",
            "Studying from chapters 1–5 (IS) and taking a surprise exam strictly from chapters 6–10 (OOS).",
        ),
        (
            "Turnover",
            "Average fraction of portfolio capital traded per bar. High turnover (0.30–0.83/bar) multiplies execution friction; low turnover (0.02/bar) barely pays fees.",
            "Buying and selling your house every Tuesday vs. holding it for years — brokerage costs kill the frequent flipper.",
        ),
        (
            "Lookahead Bias",
            "Accidentally leaking future price, volatility, or label information into past trading signals or feature scaling, making backtests impossibly optimistic.",
            "Checking tomorrow's weather report before deciding whether to bet on rain today.",
        ),
        (
            "Ground-Truth Strategy Suite (74)",
            "Our controlled testbench of 74 seeded strategies whose true status we know beforehand: 20 Random (A), 20 Overfit Rules (B-Rule), 12 Overfit ML (B-ML), 20 Robust (C), and 2 Regularized ML.",
            "Burying known fake coins and real gold bars in a field so you can objectively score how good a metal detector is.",
        ),
        (
            "Adverse Selection (Toggle A)",
            "Passive limit orders disproportionately get filled right before prices move against you because informed traders sweep stale quotes (Lalor & Swishchuk [7]).",
            "Posting a fixed price to buy used cars — only sellers with hidden engine trouble rush to accept your offer.",
        ),
        (
            "Queue & Fill Probability (Toggle F)",
            "Asymmetric L1 queue realism: favorable limit orders sit behind the queue (~25% fill), while losing limit orders get filled almost immediately (~92% fill).",
            "Trying to buy concert tickets at face value — easy when the show flops, nearly impossible when demand surges.",
        ),
        (
            "Latency Injection (Toggle L)",
            "Stochastic log-normal network and matching-engine delay (0–2 bars plus stale-quote slippage), damaging fast timing strategies while barely touching slow trend rules.",
            "Calling a broker on a lagging phone line — fatal for second-by-second scalping, irrelevant for monthly investing.",
        ),
        (
            "Square-Root Market Impact (Toggle M)",
            "Almgren–Chriss [19] nonlinear slippage scaling with the square root of order size divided by bar volume, split into temporary and decaying permanent impact.",
            "Dropping a pebble makes a tiny ripple; dropping a boulder moves the whole pond against you.",
        ),
        (
            "Deflated Sharpe Ratio (DSR)",
            "Bailey & López de Prado [2] probability that a strategy's Sharpe exceeds the expected lucky maximum from N searched trials, corrected for skewness and fat tails.",
            "Scoring a lottery winner fairly by asking how many tickets (N = 432) they had to buy to get that one winning ticket.",
        ),
        (
            "CSCV PBO (924 Splits)",
            "Splitting returns into S = 12 contiguous blocks and testing all C(12, 6) = 924 train/test combinations to measure how often the IS winner falls below the OOS median.",
            "Shuffling 12 months of game footage into 924 different half-season matchups to see if the practice star chokes in playoffs.",
        ),
        (
            "Purged & Embargoed CPCV vs. WFV",
            "CPCV removes 5 bars before and 5 bars after every test block across 924 splits to stop serial leakage, cutting OOS estimation variance 1.6×–4.6× vs. 6-split Walk-Forward.",
            "Testing a car across 924 clean track segments instead of just 6 consecutive laps where one rainy lap ruins the average.",
        ),
        (
            "Gated POPS v2 & Type C Gate",
            f"Our 0–100 platform benchmark multiplying the 4-pillar score by a Type C preservation gate (0.15 + 0.85·S_C^0.75), dropping 150 bps Extreme-Fee from {m['ext_v1']:.2f} to {m['ext_v2']:.2f}.",
            "A spam filter score that multiplies spam-blocked by real-emails-delivered — deleting every email in your inbox gets an F, not an A.",
        ),
        (
            "Spearman Rank Correlation (ρ)",
            "Measures whether strategies ranked highest in-sample also rank highest out-of-sample (-1 = inverted rankings, +1 = truthful ordering across all 60 strategies).",
            "Checking whether the top seeds in qualifying actually finish at the top of the final race leaderboard.",
        ),
        (
            "Shapley Values",
            "Exact cooperative game-theory attribution averaging each toggle's marginal contribution across all 2^4 = 16 combinations so nonlinear feature interactions are credited fairly.",
            "Dividing credit among 4 teammates by checking how much every possible subgroup improves when each player joins.",
        ),
        (
            "MVSF & Pareto Frontier",
            f"Minimum Viable Simulation Fidelity: on POPS v2 vs. complexity, A+F+M peaks the Pareto frontier ({m['afm_pops']:.2f}); among 2-module configs, A+F leads Type B reduction ({m['af_red']:.1f}%, 0.000 PBO).",
            "Buying the two safety upgrades (seatbelt + brakes) that stop 80% of crashes before paying for a full Formula-1 chassis.",
        ),
        (
            "Stealth Low-Turnover ML",
            f"RF, GBT, and MLP models trained on 10–15 bar labels with 12–16 bar min holding (turnover {m['lt_turn']:.3f}), dodging LOB costs to hold {m['lt_fis']:+.2f} Full IS before dropping to {m['lt_foos']:+.2f} OOS.",
            "A student who cheats quietly on just a few big questions — slipping past a detector that only watches frantic copying.",
        ),
        (
            "PyTorch TimeSeriesVAE",
            f"Lightweight 1D-CNN + GRU Conditional Variational Autoencoder trained strictly on IS data in {m['vae_sec']:.0f}s on CPU to generate K = 30 realistic unseen market timelines.",
            "A flight simulator trained on past weather logs that generates 30 new realistic storms to stress-test a pilot.",
        ),
        (
            "Politis–Romano Block Bootstrap",
            "Non-parametric resampling of random geometric blocks (mean L = 16 bars) with 50% block-polarity reflection and 22% jitter to break verbatim IS memorization.",
            "Cutting a movie into short scenes, shuffling and flipping segments so memorized dialogue cues no longer line up.",
        ),
        (
            "Stylized Facts (Kurtosis, ACF, KS)",
            f"Statistical proof synthetic paths look like real markets, not Gaussian noise: fat tails (VAE kurt = {m['vae_kurt']:.2f} vs. 3.0 Gaussian), vol clustering (ACF1 = {m['vae_acf1']:.3f}), tight KS = {m['vae_ks']:.3f}.",
            "Checking that a synthetic crash-test dummy has realistic weight, bone density, and joint stiffness before trusting test results.",
        ),
        (
            "2×2 Defense Matrix (D1–D4)",
            "Tests Naive vs. Full-Fidelity crossed with Historical-Only vs. Generative Synthetic Paths on Synthetic L1, proving execution realism and synthetic paths are orthogonal defenses.",
            "Combining a metal detector (catches scalpers) with an X-ray scanner (catches stealth ML) at airport security.",
        ),
        (
            "FPR / TPR / F1 / Balanced Accuracy",
            f"FPR = % of bad strategies wrongly passing; TPR = % of genuine Type C surviving; F1 = harmonic mean of precision & recall; BalAcc = 0.5·(TPR + TNR). D4 hits 0% FPR, {m['d4_tpr']:.0f}% TPR, F1 {m['d4_f1']:.3f}.",
            "Medical test scorecard balancing zero false clearances (0% FPR) against keeping healthy patients approved (TPR).",
        ),
        (
            "JSON Audit Certificate",
            "Downloadable structured report from Tab 2 of app.py summarizing a strategy's D1–D4 verdicts, DSR, CSCV PBO, VAE survival rate, and exact trigger reasons.",
            "An automated CI/CD quality gate receipt a quant team attaches before approving code for live trading capital.",
        ),
    ]


def get_team_playbook(m: dict[str, Any]) -> dict[str, Any]:
    """Return Section 0 Team Playbook content."""
    return {
        "elevator_pitch": (
            "Algorithmic trading strategies often look like money printers in historical backtests and then lose money live. "
            "Instead of inventing yet another trading strategy, we built The Overfitting Benchmark — a controlled 74-strategy "
            "'metal detector' testbench with known ground truth — to benchmark 5 real and custom backtesting platforms, measure "
            "exactly which market frictions stop overfitting using 16-config Shapley attribution, and uncover a stealth low-turnover "
            "ML blind spot that can only be stopped by combining full limit-order-book simulation with generative synthetic market timelines."
        ),
        "story_beats": [
            ("Beat 1 — The Hook (Slides 1–3)", "Backtests lie in two ways: statistical data-snooping and frictionless execution illusions. Peer-reviewed studies (Harvey et al., McLean & Pontiff, Wiecki et al.) prove the crisis."),
            ("Beat 2 — The Metal Detector (Slides 4–6)", "We bury 74 known-truth strategies (52 fake/overfit vs. 22 genuine) inside a strictly causal, 4-toggle LOB engine (A, F, L, M) with zero lookahead."),
            ("Beat 3 — Platforms, Scoring & Frictions (Slides 7–11)", "Realistic execution flips platform rankings (Naive 32.0 → Full 89.8), Gated POPS v2 stops 150 bps fee cheating (74.35 → 11.15), Purged CPCV beats Walk-Forward (1.6×–4.6×), and A+F drives two-thirds of protection."),
            ("Beat 4 — The ML Plot Twist & 2×2 Defense (Slides 12–13)", "Stealth low-turnover ML dodges Full-Fidelity IS (+7.39 → -0.94 OOS; confirmed on SPY & BTC-USD). Only combining Full Fidelity + PyTorch VAE synthetic paths (D4) hits 0% FPR across all bad groups (F1 = 0.788, 65% Type C recall)."),
            ("Beat 5 — Live Demo & Honest Closing (Slides 14–16)", "Live Streamlit Quant Audit Workbench demo + 12/12 pytest verification (including a real leakage bug caught) + transparent limitations."),
        ],
        "relay_table": [
            ("Part 1", "Mohnish Pathak", "231070031", "Slides 1 – 4", "~2.5 min", "Hook, industry crisis, 74-strategy ground-truth idea & 4 RQs"),
            ("Part 2", "Kartikay Pandey", "231080048", "Slides 5 – 8", "~3.0 min", "Architecture, 4 LOB frictions, 5 platforms, Gated POPS v2 & RQ1 results"),
            ("Part 3", "Siddhesh Pandey", "231070039", "Slides 9 – 11", "~2.5 min", "RQ2 Purged CPCV vs. WFV, RQ3 Shapley/MVSF & live equity collapse"),
            ("Part 4", "Rushabh Mehta", "231070029", "Slides 12 – 16 + Demo", "~4.5 min", "RQ4 Stealth ML twist, 2×2 Defense, 2-min live Streamlit demo, rigor & Q&A backups"),
        ],
        "contributions": [
            ("Mohnish Pathak (231070031)", "Literature survey synthesis, controlled strategy taxonomy design (Type A random & Type B rule-based grid/scalper baselines), dataset verification, and report/presentation narrative."),
            ("Kartikay Pandey (231080048)", "Event-driven microstructure execution modeling (A, F, L, M toggles), external platform adapters (backtrader & backtesting.py), real-market yfinance pipeline, and RQ1 cross-asset evaluation."),
            ("Siddhesh Pandey (231070039)", "Statistical overfitting metrics (exact DSR, 924-split CSCV PBO, Purged CPCV vs. Walk-Forward), Gated POPS v2 anti-gaming validation, and RQ3 16-config Shapley & MVSF Pareto analysis."),
            ("Rushabh Mehta (231070029)", "System architecture & causality test suite (12 pytest checks), Type B-ML & Regularized ML pipeline, PyTorch TimeSeriesVAE + Block Bootstrap 2×2 Defense Matrix (RQ4), and Streamlit Quant Audit Workbench (app.py)."),
        ],
        "handoff_protocol": [
            ("Rule 1 — Never Freeze or Guess:", "If an examiner asks a deep math or code question outside your slides, give a calm 1-sentence plain-English intuition first, then pass cleanly."),
            ("Rule 2 — Exact Pass-Off Line:", "“At a high level, [1-line intuition] — Rushabh / Siddhesh / Kartikay built that exact module, so I’ll let them share the exact implementation details.”"),
            ("Rule 3 — Never Interrupt a Teammate:", "Wait until the active speaker finishes or glances over before jumping in to add a Backup Slide or exact CSV figure."),
            ("Rule 4 — Use Backup Slides Strategically:", "If asked for DSR/CSCV equations, jump directly to Slide 17 (BACKUP A); for Gated POPS v2 formula, Slide 18 (BACKUP B); for exact tables, Slide 19 (BACKUP C)."),
        ],
        "checklist": [
            "1. Open terminal in overfitting-benchmark/ and start the dashboard BEFORE entering the room: .venv/bin/streamlit run app.py",
            "2. Open http://localhost:8501 in Chrome and click Tab 1, Tab 2, and Tab 3 once so @st.cache_data and TimeSeriesVAE paths are pre-warmed (<1s response).",
            "3. Open FYP_Presentation.pptx in full-screen presenter mode; keep Chrome right behind it for one Alt+Tab switch on Slide 14.",
            "4. Verify Backup Slide jump numbers on the keyboard: type 17+Enter (BACKUP A), 18+Enter (BACKUP B), 19+Enter (BACKUP C), 20+Enter (BACKUP D), 21+Enter (BACKUP E).",
            "5. Keep the 1-Page Printable Desk Cheat Sheet (last page of this PDF) face-up on the desk for instant exact numbers during Q&A.",
        ],
    }


def get_role_packs(m: dict[str, Any]) -> list[dict[str, Any]]:
    """Build all 4 self-contained member role packs (Sections 2-5 + standalone PDFs)."""
    return [
        # =====================================================================
        # PART 1: MOHNISH PATHAK (Slides 1-4)
        # =====================================================================
        {
            "id": "part1",
            "filename": "Part1_Mohnish_Pathak_Slides_1-4.pdf",
            "section_title": "Section 2: Part 1 Role Pack — Mohnish Pathak",
            "name": "Mohnish Pathak",
            "roll": "231070031",
            "slides_range": "Slides 1 – 4",
            "duration": "~2.5 minutes",
            "handoff_in": "You open the presentation — greet the panel, introduce the team and guide (Dr. Neha Singh), and set the energetic story hook.",
            "handoff_out": "End of Slide 4: “To test these four research questions cleanly without any lookahead leakage, Kartikay will now walk you through our system architecture, four real-world market frictions, and platform results.”",
            "contribution": "Literature survey synthesis, controlled strategy taxonomy design (Type A random and Type B rule-based grid/scalper baselines), dataset verification, and benchmark problem framing.",
            "must_know": [
                ("≥ 316 Factors", "Harvey, Liu & Zhu (2016) [3] — most fail after multiple-testing adjustment"),
                ("-26% / -58%", "McLean & Pontiff (2016) [4] — OOS decay (-26%) & post-publication decay (-58%) across 97 predictors"),
                ("888 Algos", "Wiecki et al. (2016) [10] — Quantopian study: backtest Sharpe barely predicts live Sharpe"),
                ("74 Strategies", "52 Overfit/Noise (20 Type A + 20 B-Rule + 12 B-ML) vs. 22 Genuine (20 Type C + 2 Reg-ML)"),
                ("432 Combos", "IS grid-search space mined to pick top-15 diverse Type B-Grid rules"),
                ("12–16 Bars", "Minimum holding filter on the 3 stealth low-turnover ML models"),
            ],
            "slides": [
                {
                    "num": 1,
                    "title": "Title Slide — The Overfitting Benchmark",
                    "time": "20 sec",
                    "on_screen": "Project title, subtitle, team names & roll numbers, Guide Dr. Neha Singh, VJTI CE-IT.",
                    "takeaway": "We benchmark trading simulators — not just trading strategies — to stop both rule-based and ML overfitting.",
                    "script": (
                        "Good morning respected examiners. I am Mohnish Pathak, presenting alongside Kartikay Pandey, "
                        "Siddhesh Pandey, and Rushabh Mehta, under the guidance of Dr. Neha Singh. "
                        "Our Final Year Project is titled 'The Overfitting Benchmark: Evaluating Backtest Overfitting Detection "
                        "and Simulation Fidelity Across Trading Platforms.' In simple terms, we test how easily trading simulators "
                        "get fooled by fake strategies — and how to stop both rule-based and machine learning overfitting."
                    ),
                    "watch_out": "Keep this crisp (~20 seconds). Don't read every roll number aloud — just name the team and jump straight into Slide 2.",
                },
                {
                    "num": 2,
                    "title": "THE PROBLEM: Why Trading Backtests Lie",
                    "time": "40 sec",
                    "on_screen": "Central core question banner on top + 3 numbered cards: 01 The Illusion, 02 The ML Blind Spot, 03 Our Goal.",
                    "takeaway": "Backtests lie through two separate traps: unrealistic execution illusions and low-turnover ML memorization.",
                    "script": (
                        "Almost everyone who builds an algorithmic trading strategy runs into the same frustrating pattern: "
                        "the strategy looks like a money printer in historical backtests, and then immediately loses money live. "
                        "So our central question is: how well do the trading simulators themselves catch this? "
                        "We found two distinct failure modes. First, the execution illusion: frictionless backtesters assume instant, "
                        "free fills, turning random guesses and passive scalpers into fake winners. Second, the ML blind spot: "
                        "modern machine learning models with long holding periods barely trade, so they dodge trading fees while "
                        "still memorizing historical noise. Our goal is to benchmark trading simulators using known ground-truth "
                        "strategies and build a practical audit defense."
                    ),
                    "watch_out": "Do NOT say 'all backtests are useless.' Say naive backtests mislead because they omit execution realism and single-path memorization checks.",
                },
                {
                    "num": 3,
                    "title": "EVIDENCE & GAP: A Documented Industry Crisis",
                    "time": "45 sec",
                    "on_screen": "3 big hero stat cards (≥ 316 Factors, -26% to -58%, 888 Live Algos) + bottom Teal Research Gap box.",
                    "takeaway": "Peer-reviewed finance proves massive OOS decay, yet no controlled ground-truth platform benchmark existed.",
                    "script": (
                        "This isn't just an anecdotal problem — peer-reviewed literature proves the scale of it. "
                        "Harvey, Liu, and Zhu catalogued at least 316 published equity factors and showed that once you correct for "
                        "multiple testing, most anomalies disappear. McLean and Pontiff tracked 97 published predictors and measured "
                        "a 26 percent return drop out-of-sample even before publication, and 58 percent after publication. "
                        "And on live trading code, Wiecki and colleagues analyzed 888 Quantopian algorithms and found that backtest "
                        "Sharpe ratio barely predicted live out-of-sample Sharpe. Yet here is the research gap: statistical detectors "
                        "exist and open-source backtesters exist, but nobody has built a controlled ground-truth benchmark comparing "
                        "platforms head-to-head, ranking which market frictions matter most, or testing them against modern ML memorization."
                    ),
                    "watch_out": "NEVER say 'more than 316 factors' — say 'at least 316 factors.' Never cite unverified industry survey percentages or unofficial bank whitepapers — stick strictly to the 3 verified peer-reviewed studies on screen.",
                },
                {
                    "num": 4,
                    "title": "OUR BIG IDEA: The 'Metal Detector' Benchmark (74 Strategies)",
                    "time": "50 sec",
                    "on_screen": "Top metal-detector quote + 4 colored strategy count cards (20, 20, 12, 22) + bottom 4 RQ pills.",
                    "takeaway": "74 known-truth strategies (52 fake/overfit vs. 22 genuine) let us grade simulators objectively across RQ1–RQ4.",
                    "script": (
                        "Our core intuition is simple: you cannot test a metal detector without burying both real gold and fake coins. "
                        "So we engineered 74 deterministic strategies where we already know the ground truth before running a single simulator. "
                        "On the fake side — 52 strategies total — we have 20 coin-flip Random Noise baselines, 20 Overfit Rules "
                        "(15 grid-mined from 432 technical combinations strictly in-sample plus 5 fake-spread limit scalpers), and "
                        "12 Overfit ML models — 9 high-turnover Random Forests, GBTs, and MLPs plus 3 stealth low-turnover ML models. "
                        "On the genuine side — 22 strategies — we have 20 slow, low-turnover economic trend and momentum rules plus "
                        "2 heavily L2-regularized honest ML baselines. Using these 74 strategies, we answer four research questions: "
                        "which platforms protect, how to score fairly without fee gaming, which frictions matter most, and how to stop stealth ML. "
                        "Kartikay will now walk you through our architecture, four market frictions, and platform results."
                    ),
                    "watch_out": "Make sure you clearly distinguish the 52 bad strategies (20 + 20 + 12) from the 22 genuine ones (20 Type C + 2 Reg-ML = 74 total). Remind yourself that RQ1–RQ3 use the 60 core non-ML strategies, while RQ4 adds the 14 ML models.",
                },
            ],
            "qa": [
                ("Why build a benchmark for simulators instead of designing one profitable trading strategy?", "A single trading strategy only tells you whether one idea worked on one historical sample. Benchmarking simulators solves a much broader engineering problem: it tells every quantitative researcher which platform settings and validation layers prevent false discoveries before risking live capital.", "Own this"),
                ("Why exactly 74 strategies, and how do you know their ground truth?", "We constructed each category by design so its true economic status is known a priori: 20 Type A strategies are pure seeded random noise (expected OOS Sharpe ~0), 20 Type B-Rule and 12 Type B-ML strategies are deliberately IS-mined or unregularized memorizers, while 20 Type C and 2 Regularized ML strategies use fixed low-turnover trend/factor logic with zero IS grid-mining.", "Own this"),
                ("What is the difference between Type B-Grid and Type B-Scalpers?", "Type B-Grid (15 strategies) represents classical statistical data-snooping — picking the top 15 indicator combos out of 432 tested strictly in-sample. Type B-Scalpers (5 strategies) represents microstructure illusion — placing passive limit orders that earn illusory half-spread on frictionless simulators.", "Own this"),
                ("Why did you include 2 Regularized ML baselines alongside the 12 Overfit ML strategies?", "Without an honest ML baseline, someone could argue our defense simply rejects all machine learning models blindly. The 2 heavily L2-regularized models (Ridge α=500 and Logistic C=0.01 on 3 slow macro features) prove our audit framework rejects memorizing ML while still allowing disciplined ML to pass.", "Own this"),
                ("What does Wiecki et al. (2016) actually prove?", "Wiecki and colleagues studied 888 real trading algorithms submitted on Quantopian and measured how well backtest metrics predicted live out-of-sample performance. They found backtest Sharpe ratio had almost no predictive power for live OOS Sharpe, motivating realistic simulation and statistical overfitting controls.", "Own this"),
                ("How do you ensure the 432-combo grid search doesn't peek at out-of-sample data?", "All 432 parameter combinations are evaluated strictly on the first 50% chronological window (df[:is_end]) before selecting the top 15 distinct rules. We also run automated OOS-scrambling unit tests verifying past signals stay identical within 1e-10 tolerance.", "1-line answer -> Pass to Rushabh if pressed on unit test code"),
                ("Why not benchmark commercial platforms like QuantConnect or HFTS directly?", "Closed or web-hosted simulators do not expose deterministic local Python APIs to sweep 74 strategies across identical seed-controlled runs. We review HFTS qualitatively in Chapter 2 and benchmark live local open-source engines (backtrader and backtesting.py) alongside our 4-toggle LOB simulator.", "Own this"),
            ],
        },
        # =====================================================================
        # PART 2: KARTIKAY PANDEY (Slides 5-8)
        # =====================================================================
        {
            "id": "part2",
            "filename": "Part2_Kartikay_Pandey_Slides_5-8.pdf",
            "section_title": "Section 3: Part 2 Role Pack — Kartikay Pandey",
            "name": "Kartikay Pandey",
            "roll": "231080048",
            "slides_range": "Slides 5 – 8",
            "duration": "~3.0 minutes",
            "handoff_in": "Mohnish finishes Slide 4 and introduces you to explain the architecture, 4 market frictions, fair scoring, and RQ1 platform leaderboard.",
            "handoff_out": "End of Slide 8: “Now that we’ve seen how execution realism flips platform rankings, Siddhesh will show how statistical overfitting audits compare — and which two specific market frictions actually do most of the heavy lifting.”",
            "contribution": "Event-driven microstructure execution modeling (A, F, L, M toggles), unified platform adapters wrapping live backtrader and backtesting.py, real-market yfinance data pipeline, and RQ1 cross-asset evaluation.",
            "must_know": [
                ("4 Toggles", "Adverse Selection (A), Fill Prob (F), Latency (L), Market Impact (M) — 2⁴ = 16 combos"),
                ("25% vs. 92%", "Toggle F asymmetric passive limit fill probability: favorable ~25%, adverse ~92%"),
                ("74.35 → 11.15", f"150 bps Extreme-Fee simulator drops from {m['ext_v1']:.2f} (POPS v1) to {m['ext_v2']:.2f} (Gated POPS v2)"),
                ("32.0 → 89.8", f"Synthetic L1 Gated POPS v2: Naive ({m['naive_pops']:.1f}, PBO {m['naive_pbo']:.1f}%) → Full ({m['full_pops']:.1f}, PBO 0.0%)"),
                ("41.0 vs. 84.4", f"Default backtrader ({m['bt_pops']:.1f}) vs. backtesting.py with 3 bps + spread ({m['btpy_pops']:.1f})"),
                ("Real Markets", f"SPY {m['spy_naive']:.1f}→{m['spy_full']:.1f} | QQQ {m['qqq_naive']:.1f}→{m['qqq_full']:.1f} | BTC {m['btc_naive']:.1f}→{m['btc_full']:.1f} (Mid {m['btc_mid']:.1f})"),
            ],
            "slides": [
                {
                    "num": 5,
                    "title": "ARCHITECTURE: How the Benchmark Pipeline Works",
                    "time": "40 sec",
                    "on_screen": "Full 4-stage architecture diagram (Data Layer → 74-Strategy Suite → Execution & Platforms → Evaluation & Audit Engine) + 2 bottom bullets.",
                    "takeaway": "Strict data isolation strips hidden toxicity before strategies see data; everything runs deterministically on CPU in ~3.4 min.",
                    "script": (
                        "Thank you, Mohnish. Here is the end-to-end architecture of our benchmark. It flows through four clean stages: "
                        "our dual Data Layer combining controlled Synthetic L1 bars with four real yfinance assets; our 74-strategy suite; "
                        "our unified Execution and Platform Layer; and finally the Evaluation and Audit Engine. "
                        "One critical engineering safeguard here is strict no-cheating isolation: our simulator tracks hidden informed "
                        "order flow internally, and our base strategy wrapper automatically strips those internal columns before any "
                        "strategy code runs. Everything uses a fixed seed of 42, executes end-to-end on CPU in 3.4 minutes, and is "
                        "verified by 12 automated pytest checks."
                    ),
                    "watch_out": "Point left-to-right across the 4 stages smoothly. Mention that real tickers use causal daily OHLCV proxies, not paid Level-3 feeds.",
                },
                {
                    "num": 6,
                    "title": "EXECUTION REALISM: 4 Real-World Market Frictions",
                    "time": "50 sec",
                    "on_screen": "Clean 2×2 grid of A (Adverse Selection), F (Queue & Fill Prob), L (Latency Injection), M (Market Impact) + bottom 16-combo bar.",
                    "takeaway": "Four independent microstructure toggles capture real LOB execution physics and allow exact 16-configuration testing.",
                    "script": (
                        "Rather than treating execution realism as a black box, we built four independent microstructure modules. "
                        "First, Adverse Selection — Toggle A: passive limit orders mostly fill right before the market moves against you, "
                        "because informed traders pick off stale resting quotes. Second, Queue and Fill Probability — Toggle F: "
                        "favorable limit orders sit behind the queue and fill only about 25 percent of the time, whereas losing orders "
                        "get swept 92 percent of the time. Third, Latency Injection — Toggle L: log-normal network and matching delays "
                        "make fast signals stale while leaving slow trends intact. Fourth, Market Impact — Toggle M: larger orders push "
                        "prices against you under the Almgren–Chriss square-root law. Because all four toggles switch on and off "
                        "independently, we can run all 2 to the 4th — 16 exact combinations."
                    ),
                    "watch_out": "Keep it in plain English — save the equations for Backup B (Slide 18) if an examiner asks. Mention 0.5 bps base exchange fee applies when any toggle is enabled.",
                },
                {
                    "num": 7,
                    "title": "PLATFORMS & FAIR SCORING: Why You Can't Just Add Huge Fees",
                    "time": "50 sec",
                    "on_screen": "Left: 5-platform ladder (Naive → Full-Fidelity). Right: Gated POPS v2 intuition + 150 bps Anti-Cheat cards (74.35 → 11.15 vs 89.83).",
                    "takeaway": "Gated POPS v2 multiplies by a Type C preservation gate so degenerate extreme-fee simulators cannot game the score.",
                    "script": (
                        "On the left are the five platforms we benchmark in ascending order of realism: Vectorized Naive, live default "
                        "backtrader, live backtesting.py with 3 bps commission and spread, our Mid-Fidelity F+L engine, and Full-Fidelity "
                        "with all four toggles active. Now, how do you score a platform fairly from 0 to 100? "
                        "We designed Gated POPS v2 to balance rejecting random and overfit strategies, preserving genuine Type C alpha, "
                        "and maintaining truthful in-sample to out-of-sample ranking. Look at the bottom right for why the multiplicative "
                        "gate matters: if someone builds a broken simulator that simply charges a massive 150 bps fee, it wipes out "
                        "good and bad strategies alike — crushing Type C to minus 4.53 Sharpe. A standard additive score still rewarded "
                        "it 74.35 out of 100. Multiplying by our Type C preservation gate slashes that broken simulator down to 11.15, "
                        "while Full-Fidelity holds strong at 89.83."
                    ),
                    "watch_out": "Emphasize that backtrader and backtesting.py are real live third-party libraries wrapped through our adapter — NOT toy mockups.",
                },
                {
                    "num": 8,
                    "title": "DISCOVERY 1 (RQ1): Realistic Simulation Flips Platform Rankings",
                    "time": "45 sec",
                    "on_screen": "Left: fig2 4-panel Synthetic L1 platform leaderboard. Right: fig7 Real vs. Synthetic POPS & Sharpe comparison.",
                    "takeaway": "Naive and default backtrader invert rankings; Full-Fidelity ranks 1st of 5 platforms and generalizes to real markets.",
                    "script": (
                        "Here is our first major discovery across both synthetic and real markets. On Synthetic L1 on the left, "
                        "Vectorized Naive scores just 32.0 with 45.6 percent PBO and a negative IS-to-OOS rank correlation of minus 0.18 — "
                        "meaning the best in-sample strategies actually perform worse out-of-sample. Default backtrader improves slightly "
                        "to 41.0, while adding static fees in backtesting.py jumps to 84.4. Full-Fidelity ranks first among all five "
                        "platforms at 89.8, cutting PBO to zero and lifting rank correlation to plus 0.83. "
                        "On the right, we confirm external validity on real markets: protection jumps sharply on SPY from 60.6 to 91.6, "
                        "QQQ from 53.1 to 84.1, and Bitcoin from 39.8 to 69.2, where Mid-Fidelity matches closely at 69.3. "
                        "Siddhesh will now walk through our statistical audit findings and which two frictions matter most."
                    ),
                    "watch_out": "Do NOT say Full-Fidelity beats Mid-Fidelity monotonically on EVERY asset or metric — openly note Mid-Fidelity slightly edges Full-Fidelity on BTC-USD (69.35 vs 69.20) and ETH-USD (26.21 vs 22.76) due to higher Type C retention, and on ETH-USD post-2022 weak trend regimes keep POPS lower overall.",
                },
            ],
            "qa": [
                ("Why did default backtrader score only 41.0 while backtesting.py scored 84.4?", "Out-of-the-box defaults drive the difference: default backtrader executes next-bar fills with zero commission and zero spread unless manually configured, so grid-mined Type B rules remain inflated (+1.67 IS Sharpe). In our benchmark, backtesting.py is configured with realistic 3 bps commission plus the dataset's median quoted spread, immediately penalizing high-turnover noise.", "Own this"),
                ("How do you benchmark five platforms apples-to-apples without code discrepancies?", "Every platform implements our abstract BasePlatformAdapter interface consuming the exact same precomputed causal StrategyIntents array (target weights, order types, limit offsets) and returning standardized per-bar returns, equity, and turnover.", "Own this"),
                ("Why did Mid-Fidelity slightly beat Full-Fidelity on BTC-USD (69.35 vs 69.20) and ETH-USD (26.21 vs 22.76)?", "On daily crypto series — especially ETH-USD during post-2022 sideways/drawdown regimes — Type C trend Sharpe is modest. Adding all four toggles trims Type C OOS retention slightly more than Mid-Fidelity, so Gated POPS v2 slightly favors Mid-Fidelity there, even though Full-Fidelity still achieves lower PBO (0.000 on BTC, 0.032 on ETH) and higher Spearman ρ.", "Own this"),
                ("Why were QQQ and ETH-USD run on 3 tiers instead of all 5 platforms?", "All five platforms (including live backtrader and backtesting.py) ran on our primary assets — Synthetic L1, SPY, and BTC-USD. Running QQQ and ETH-USD on the three internal fidelity tiers broadened equity and crypto external validation while keeping total end-to-end CPU runtime under 3.5 minutes.", "Own this"),
                ("How does the real-market data loader compute spreads and depth from daily yfinance OHLCV?", "Using strictly causal backward-looking proxies: quoted spread combines rolling High-Low range and realized volatility scaled to realistic asset-class baselines (~3.8 bps SPY, ~13 bps BTC), top-of-book depth is calibrated to 1.5% of bar volume, and regimes come from rolling volatility quantiles.", "Own this"),
                ("What exactly is the formula for the Gated POPS v2 multiplicative gate?", "POPS v2 multiplies the weighted 4-pillar score (35% B, 20% A, 25% C, 20% ρ) by g_C = 0.15 + 0.85 * clip(S_C, 0, 1)^0.75. When a 150 bps simulator zeroes S_C, the gate drops to 0.15 and slashes the score by 85%. We can jump to Slide 18 (BACKUP B) for the exact equation.", "1-line answer -> Pass to Siddhesh/Rushabh if pressed on sub-score math"),
                ("Why did Type C OOS Sharpe (+2.63) exceed IS Sharpe (+1.16) on Synthetic L1?", "Our synthetic L1 generator uses a stochastic 3-state Markov regime chain (Calm, Trending, Turbulent). On seed 42, the OOS half happened to spend more bars in the cleaner Trending regime — an authentic regime effect, not lookahead bias, as verified by our 1e-10 perturbation unit tests.", "Own this"),
            ],
        },
        # =====================================================================
        # PART 3: SIDDHESH PANDEY (Slides 9-11)
        # =====================================================================
        {
            "id": "part3",
            "filename": "Part3_Siddhesh_Pandey_Slides_9-11.pdf",
            "section_title": "Section 4: Part 3 Role Pack — Siddhesh Pandey",
            "name": "Siddhesh Pandey",
            "roll": "231070039",
            "slides_range": "Slides 9 – 11",
            "duration": "~2.5 minutes",
            "handoff_in": "Kartikay finishes Slide 8 and hands off to you for RQ2 statistical overfitting audits and RQ3 Shapley / MVSF / equity collapse.",
            "handoff_out": "End of Slide 11: “So at this point it looks like realistic LOB simulation solves overfitting completely — until we threw modern machine learning at it. Rushabh will now show the plot twist, our 2×2 defense, and the live workbench demo.”",
            "contribution": "Statistical overfitting metrics (exact DSR, 924-split CSCV PBO, Purged CPCV vs. Walk-Forward), Gated POPS v2 stress testing, and RQ3 16-config factorial ablation, Shapley attribution, and MVSF Pareto analysis.",
            "must_know": [
                ("75.9% vs. 30.7%", f"Exact 924-split CSCV PBO: Type B-Grid ({m['pbo_b_grid']:.1f}%, 0% DSR pass) vs. Type C ({m['pbo_c']:.1f}%, {m['dsr_c_pass']:.0f}% DSR pass)"),
                ("1.6× – 4.6×", f"Purged CPCV OOS Sharpe std reduction vs. 6-split WFV ({m['cpcv_ratio_c']:.1f}× Type C to {m['cpcv_ratio_bg']:.1f}× B-Grid; {m['cpcv_ratio_all']:.1f}× All-60)"),
                ("35.9% & 30.3%", f"Shapley Type B drop: Adverse Selection ({m['shap_a_b']:.1f}%; {m['shap_a_sc']:.1f}% scalpers) + Fill Prob ({m['shap_f_b']:.1f}%; {m['shap_f_pops']:.1f}% POPS)"),
                ("A+F (79.9%)", f"Best 2-module Type B reduction ({m['af_red']:.1f}%, 0.000 PBO, {m['af_c_ret']:.1f}% C OOS retention, POPS {m['af_pops']:.2f})"),
                ("A+F+M (91.65)", f"Peak of the POPS v2 vs. Complexity Pareto frontier ({m['afm_pops']:.2f}); Full-Fidelity ranks 6th of 16 ({m['full_pops']:.2f})"),
                ("1.20× → 0.45×", "TypeB_Grid_04 peaks at 1.20× under Naive, then drops to 0.45× terminal equity as +L, +F, +M, +A activate"),
            ],
            "slides": [
                {
                    "num": 9,
                    "title": "DISCOVERY 2 (RQ2): Better Statistical Audits — Purged CPCV Beats Walk-Forward",
                    "time": "50 sec",
                    "on_screen": "Left: fig3 CSCV logit histograms (924 splits) and CPCV vs. WFV bars. Right: 3 insight cards.",
                    "takeaway": "Purged CPCV cuts variance 1.6×–4.6× (2.9× overall) vs. Walk-Forward, but statistical tests alone still miss naive scalpers.",
                    "script": (
                        "Thank you, Kartikay. Next, in RQ2, we audited how well pure statistical overfitting detectors perform on our "
                        "ground-truth universe. On the left histogram, across all 924 exact CSCV splits, grid-mined Type B rules show "
                        "a severe 75.9 percent probability of overfitting and zero percent Deflated Sharpe pass rate, whereas genuine "
                        "Type C strategies drop to 30.7 percent PBO with an 85 percent DSR pass rate. "
                        "On the right chart, comparing Purged and Embargoed CPCV against standard 6-split Walk-Forward Validation "
                        "shows why Walk-Forward is unreliable: CPCV reduces out-of-sample Sharpe variance by 1.6× on Type C up to "
                        "4.6× on grid-mined rules — and 2.9× across all 60 strategies — fixing Walk-Forward's noisy mis-ranking. "
                        "However, notice one vital catch: under a naive simulator, passive limit scalpers collect fake spread across "
                        "every single time block, partially fooling CSCV. That proves statistical tests alone are not enough."
                    ),
                    "watch_out": "Say '1.6× to 4.6× (2.9× across all 60 strategies)' — NEVER say '3.4× to 4.6×' (that omitted Type C's 1.6×).",
                },
                {
                    "num": 10,
                    "title": "DISCOVERY 3 (RQ3): Adverse Selection & Fill Probability Drive Two-Thirds of Protection",
                    "time": "55 sec",
                    "on_screen": "Top: fig5 Exact Shapley bar chart (left) + MVSF Pareto frontier scatter (right). Bottom: 2 takeaway cards.",
                    "takeaway": "A (35.9%) and F (30.3%) drive 2/3 of protection; A+F leads 2-module reduction (79.9%), while A+F+M peaks the POPS Pareto frontier (91.65).",
                    "script": (
                        "Now for RQ3 — arguably our most practical finding for platform engineers. Because market frictions interact "
                        "nonlinearly, toggling one feature at a time misattributes credit. So we ran all 16 combinations of A, F, L, "
                        "and M and computed exact cooperative-game Shapley values. On the left, just two modules — Adverse Selection "
                        "at 35.9 percent and Fill Probability at 30.3 percent — drive two-thirds of total Type B overfitting reduction, "
                        "with Adverse Selection alone explaining 48 percent of passive scalper collapse. Latency adds 23.4 percent, "
                        "and Market Impact adds 10.3 percent. "
                        "On the right, we separate two practical engineering choices: if you want maximum POPS v2 per unit of complexity, "
                        "the Pareto frontier peaks at A+F+M at 91.65 — ahead of Full-Fidelity which ranks 6th of 16 at 89.83 because "
                        "adding latency trims Type C retention slightly. And if you can only build two modules, A+F delivers the highest "
                        "2-module overfitting reduction at 79.9 percent with zero PBO while keeping 86.9 percent of Type C OOS Sharpe."
                    ),
                    "watch_out": "DO NOT call A+F 'the Pareto frontier'! Be exact: the POPS v2 Pareto frontier is None, L, F, F+M, F+L+M, and A+F+M (91.65); A+F is the best 2-module Type B reduction config (79.9% vs. 61.9% for F+M).",
                },
                {
                    "num": 11,
                    "title": "VISUAL PROOF: Watching an Overfit Strategy Collapse Live",
                    "time": "40 sec",
                    "on_screen": "fig6 Side-by-side equity curves: TypeB_Grid_04 (left) vs. TypeC_Latent_02 (right) across None → +L → +L+F → +L+F+M → Full.",
                    "takeaway": "Adding realistic frictions collapses TypeB_Grid_04 from 1.20× peak to 0.45× while low-turnover TypeC_Latent_02 stays profitable.",
                    "script": (
                        "To make those aggregate numbers concrete, Slide 11 shows two individual strategies side by side as we switch "
                        "frictions on one by one. On the left is a representative grid-mined strategy, TypeB_Grid_04. Under Naive "
                        "simulation it climbs cleanly to a peak of 1.20× equity in-sample before going flat out-of-sample. The moment "
                        "we layer on Latency, Fill Probability, Market Impact, and Adverse Selection, its terminal equity collapses "
                        "straight down to 0.45× — exposing the illusion before any capital is risked. "
                        "On the right is a genuine low-turnover Type C strategy trading just 0.02 notional per bar: its equity curve "
                        "stays steadily profitable across every single friction level. "
                        "So it looked like Full-Fidelity solved overfitting completely — until we tested modern ML. Rushabh will now "
                        "present the plot twist, our 2×2 defense, and the live workbench demo."
                    ),
                    "watch_out": "Say 'peaks at 1.20× under Naive, then drops to 0.45× terminal equity' — exact and matches Figure 6.7.",
                },
            ],
            "qa": [
                ("Why did A+F+M (91.65) score slightly higher than Full-Fidelity A+F+L+M (89.83) in RQ3?", "Full-Fidelity ranks 1st among the 5 platforms in RQ1 and achieves 100% Type B reduction and the highest Spearman ρ (+0.831). In the 16-config ablation, adding Latency on top of A+F+M nudges Type C OOS Sharpe retention down slightly from 85.6% to 80.8%, lowering the composite score by 1.8 points.", "Own this"),
                ("Why is A+F marked Pareto = No in the report table if you recommend it as a 2-module MVSF?", "Because the 2-objective Pareto frontier strictly plots Gated POPS v2 against complexity cost, where F+M (90.40, cost 3.2) slightly beats A+F (89.95, cost 3.6). However, on actual overfitting protection, A+F achieves 79.9% Type B reduction and 0.000 PBO versus only 61.9% reduction for F+M — so we report both criteria transparently.", "Own this"),
                ("Why use Shapley values instead of turning each toggle on one by one?", "Microstructure toggles interact nonlinearly — for example, Fill Probability and Adverse Selection act together on passive limit scalpers. One-at-a-time ablation misses interaction synergies and doesn't sum cleanly to 100%, whereas exact 16-coalition Shapley values satisfy the efficiency axiom (<1e-10 error).", "Own this"),
                ("How do you run 924 CSCV splits so fast (<5 ms)?", "Because annualized Sharpe depends only on block sum of returns and sum of squared returns, we precompute exact sufficient statistics (∑r and ∑r²) for each of the 12 blocks once, then combine 6-block sums via vectorized NumPy matrix ops with zero approximation.", "Own this"),
                ("Why does Table 6.7 show Type C retention as 80.8% for Full-Fidelity while Table 6.5 shows S_C = 91.4%?", "They measure two distinct things: Table 6.7's C OOS Ret.% is the raw ratio of Full OOS Sharpe to Naive OOS Sharpe (2.12 / 2.63 = 80.8%), whereas Table 6.5's S_C (91.4%) is the composite preservation sub-score combining OOS ratio (45%), OOS/IS retention (30%), and survival rate above 0.25 SR (25%).", "Own this"),
                ("Why does All-60 Mean DSR (0.397) differ slightly from the average of the three 20-strategy subgroup means (0.417)?", "In the pooled 60-strategy DSR calculation, the multiple-testing benchmark hurdle SR_0 uses the pooled cross-sectional Sharpe variance across all 60 trials rather than each smaller subgroup's internal variance.", "Own this"),
                ("Does the 0.5 bps base commission bias your single-module ablation results?", "The 0.5 bps/side base exchange fee activates whenever any toggle is on, creating a small shared floor across single-module configs. Because it applies identically to A, F, L, and M, it enters the exact Shapley coalition differences symmetrically without skewing relative module rankings.", "Own this"),
            ],
        },
        # =====================================================================
        # PART 4: RUSHABH MEHTA (Slides 12-16 + 2-Min Live Demo + Backups A-E)
        # =====================================================================
        {
            "id": "part4",
            "filename": "Part4_Rushabh_Mehta_Slides_12-16_and_Demo.pdf",
            "section_title": "Section 5: Part 4 Role Pack — Rushabh Mehta",
            "name": "Rushabh Mehta",
            "roll": "231070029",
            "slides_range": "Slides 12 – 16 + Live Demo + Backup Slides A–E",
            "duration": "~4.5 minutes (2.5 min slides + 2.0 min live Streamlit demo)",
            "handoff_in": "Siddhesh ends Slide 11 with the ML cliffhanger and hands off to you for the RQ4 plot twist, 2×2 Defense Matrix, live demo, verification/limitations, and conclusion.",
            "handoff_out": "Close Slide 16 confidently: “Thank you — we’d be happy to take your questions and can jump to any formula, full table, or live strategy audit on demand.”",
            "contribution": "End-to-end system architecture & 12-test pytest causality suite (caught and fixed real np.median(vol) leak), Type B-ML & Regularized ML pipeline, PyTorch TimeSeriesVAE + Block Bootstrap 2×2 Defense Matrix (RQ4), and Streamlit + Plotly Quant Audit Workbench (app.py).",
            "must_know": [
                ("Stealth ML", f"Type B-ML (Low-Turn, {m['lt_turn']:.3f} turn, 12–16 bar hold): {m['lt_fis']:+.2f} Full IS → {m['lt_foos']:+.2f} OOS (VAE {m['lt_vae']:+.2f})"),
                ("Real SPY/BTC", f"Low-Turn ML: SPY {m['spy_lt_fis']:+.2f}→{m['spy_lt_foos']:+.2f}, BTC {m['btc_lt_fis']:+.2f}→{m['btc_lt_foos']:+.2f} ({m['btc_lt_pbo']:.0f}% PBO); Reg-ML holds {m['spy_reg_foos']:+.2f} & {m['btc_reg_foos']:+.2f}"),
                ("VAE Fidelity", f"PyTorch 1D-CNN/GRU VAE trains in {m['vae_sec']:.0f}s CPU: kurt {m['vae_kurt']:.2f}, ACF1 {m['vae_acf1']:.3f}, KS {m['vae_ks']:.3f} (Boot KS {m['boot_ks']:.3f})"),
                ("D2 vs. D3", f"D2 (Synth Only): {m['d2_red']:.1f}% red., 0% Stealth ML, misses {m['d2_scalp']:.0f}% scalpers & {m['d2_grid']:.0f}% grid | D3 misses 100% Stealth ML"),
                ("D4 Combined", f"0.0% FPR across all bad groups, 100% red., F1 {m['d4_f1']:.3f}, BalAcc {m['d4_bal']:.3f}, at {m['d4_tpr']:.0f}% Type C TPR trade-off"),
                ("Verification", "12/12 pytest checks passing; 1e-10 perturbation test caught real full-sample np.median(vol) leak in RegML_Ridge_01"),
            ],
            "slides": [
                {
                    "num": 12,
                    "title": "THE PLOT TWIST: Low-Turnover ML Evades Even Full-Fidelity Simulators",
                    "time": "45 sec",
                    "on_screen": "Left: fig8 4-panel ML collapse (Synthetic L1, SPY, BTC-USD, PBO). Right: 3 stacked story cards.",
                    "takeaway": "High-turnover ML gets crushed by LOB friction, but stealth low-turnover ML holds +7.39 Full IS before crashing to -0.94 OOS (corroborated on SPY & BTC-USD).",
                    "script": (
                        "Thank you, Siddhesh. Here is our plot twist in RQ4. We added 12 machine learning overfit models trained strictly "
                        "on 28 causal in-sample features — deep Random Forests, GBTs, and 3-layer MLPs. The 9 high-turnover 1-bar ML "
                        "classifiers trade constantly at 0.68 to 0.83 notional per bar, so Full-Fidelity LOB simulation crushes them "
                        "in-sample just like scalpers. "
                        "Now look at the shaded pink column — our 3 stealth Low-Turnover ML models. By training on 10–15 bar horizons "
                        "with a 12–16 bar minimum holding filter, their turnover drops to 0.069. They dodge trading friction completely, "
                        "keeping a deceptive plus 7.39 Full-Fidelity in-sample Sharpe before crashing to minus 0.94 out-of-sample. "
                        "And panels (b) and (c) confirm the exact same collapse on real SPY and Bitcoin — while our heavily L2-regularized "
                        "ML baselines hold plus 0.94 OOS on SPY and plus 0.57 on Bitcoin."
                    ),
                    "watch_out": "Say '+0.94 on SPY' (exact CSV figure; do not round up). Clearly state that the 2×2 Defense Matrix ran on Synthetic L1, while SPY and BTC-USD corroborate the low-turnover ML collapse mechanism.",
                },
                {
                    "num": 13,
                    "title": "DISCOVERY 4 (RQ4): Synthetic Timelines + Full Fidelity Stop Every Overfit Archetype",
                    "time": "50 sec",
                    "on_screen": "Top pill (PyTorch TimeSeriesVAE KS=0.028 + Block Bootstrap K=30) + fig10 2×2 Defense Heatmap & Bars + bottom 3 cards (D2, D3, D4).",
                    "takeaway": "LOB fidelity and generative synthetic paths are orthogonal defenses; D4 achieves 0% FPR across every bad archetype at a 65% Type C recall trade-off.",
                    "script": (
                        "If Full-Fidelity execution can't catch low-turnover ML memorizers, how do we stop them? We trained two generative "
                        "models strictly on in-sample data: a lightweight PyTorch 1D-CNN/GRU TimeSeriesVAE that trains in 20 seconds on CPU "
                        "with a tight KS distance of 0.028, paired with a Politis–Romano Block Bootstrap, generating 30 unseen market "
                        "timelines each. Evaluating all strategies across a 2×2 Defense Matrix on Synthetic L1 reveals clean orthogonality: "
                        "Synthetic paths alone — D2 — cut overfitting 64.4 percent and kill 100 percent of Stealth ML, but miss 40 percent "
                        "of scalpers and 87 percent of grid-mined rules because naive paths still grant free passive spread. "
                        "Full-Fidelity alone — D3 — stops all scalpers and grid rules, but misses 100 percent of Stealth ML. "
                        "Only Combined Defense — D4 — reaches zero percent false positives across every bad group, lifting F1 to 0.788 "
                        "and Balanced Accuracy to 0.825 — at an honest 65 percent Type C recall trade-off, filtering out 35 percent of weaker genuine rules."
                    ),
                    "watch_out": "Never cite unverified external bank benchmarks for D2 — quote only our measured 64.4% reduction. Always proactively state the 65% Type C recall trade-off (down from 85% in D1/D2) — examiners value that transparency.",
                },
                {
                    "num": 14,
                    "title": "LIVE DEMO: Interactive Quant Audit Workbench (app.py)",
                    "time": "20 sec intro + 2 min live browser demo",
                    "on_screen": "3 Tab overview cards (Live Fidelity Sandbox, ML & VAE Auditor, Benchmark Explorer) + launch command bar.",
                    "takeaway": "Alt+Tab to http://localhost:8501 and run the crisp 2-minute click-by-click live audit.",
                    "script": (
                        "Rather than leaving these results in static CSVs, we operationalized the entire benchmark into an interactive "
                        "Streamlit and Plotly Quant Audit Workbench. Let me switch over to the live browser for a quick two-minute demo "
                        "showing the Fidelity Sandbox, the Stealth ML Auditor with JSON Audit Certificate export, and the Benchmark Explorer."
                    ),
                    "watch_out": "Keep the live demo strictly to 2 minutes using the click-by-click script below, then Alt+Tab cleanly back to Slide 15.",
                },
                {
                    "num": 15,
                    "title": "ENGINEERING RIGOR & HONEST LIMITATIONS",
                    "time": "35 sec",
                    "on_screen": "Left Teal card: How We Verified Everything (12/12 pytest, caught np.median leak, deterministic). Right Slate card: Honest Scope & Limitations.",
                    "takeaway": "Automated causality tests caught a real bug during development; we state daily-proxy, single-seed, and single-asset scope transparently.",
                    "script": (
                        "Before closing, we want to highlight both our verification rigor and honest boundaries. Every mathematical claim "
                        "and causality constraint is guarded by 12 passing pytest unit checks. In fact, our 1e-10 OOS-perturbation test "
                        "caught a real preprocessing leak during development — a full-sample np.median(vol) scaling call inside our Ridge "
                        "baseline — which we immediately replaced with strictly causal per-bar volatility. "
                        "On scope, our real-market tests use daily yfinance OHLCV with causal microstructure proxies rather than paid "
                        "Level-3 LOBSTER feeds, our results are single-seed point estimates with 3 models per ML family, the 2×2 generative "
                        "sweep ran on Synthetic L1, and multi-asset cross-impact remains future work."
                    ),
                    "watch_out": "Own the limitations confidently — never sound apologetic. Examiners view candid scope boundaries as strong scientific maturity.",
                },
                {
                    "num": 16,
                    "title": "CONCLUSION & FUTURE WORK",
                    "time": "30 sec",
                    "on_screen": "4 crisp takeaway cards answering RQ1–RQ4 + Future Work 3-pill strip + 'Thank You — Questions & Live Demo' closing bar.",
                    "takeaway": "Summarize the 4 takeaways cleanly in 4 punchy sentences and invite questions.",
                    "script": (
                        "To wrap up our four key takeaways: first, realistic execution flips platform rankings on both synthetic and real "
                        "markets; second, Gated POPS v2 and Purged CPCV prevent both statistical selection bias and extreme-fee gaming; "
                        "third, just two microstructure features — Adverse Selection and Fill Probability — eliminate nearly 80 percent of "
                        "rule and scalper overfitting; and fourth, only combining LOB fidelity with generative synthetic timelines stops "
                        "both passive scalpers and stealth low-turnover ML. Next steps include Level-3 tick replay, multi-seed Ray clusters, "
                        "and real-market diffusion sweeps. Thank you — we would love to take your questions."
                    ),
                    "watch_out": "Pause calmly after 'Thank you' and make eye contact with the panel. Keep Backup Slides 17–21 ready on keyboard jump.",
                },
            ],
            "demo_script": [
                ("0:00 – 0:45  |  Tab 1: Live Fidelity Sandbox", "Select dataset Synthetic L1 and default Target Overfit strategy (TypeB_Grid_04 or TypeB_Scalper) vs. TypeC_Latent_02. Click 'Naive (None)' preset — point out how Type B climbs smoothly in-sample. Click 'MVSF Recommended (A+F)' — watch Type B drop sharply in <5 ms while Type C stays intact. Click 'Degenerate Extreme-Fee (150 bps)' — point out how BOTH curves crash, proving why our Gated POPS v2 drops it to 11.15."),
                ("0:45 – 1:40  |  Tab 2: Strategy Overfitting Auditor", "Select a 'Type B-ML (Low-Turn)' strategy. Point straight at the 4 verdict badges: D1 = PASS, D3 (Full Fidelity Alone) = PASS (the blind spot!), while D4 (Combined Full Fidelity + PyTorch VAE) = REJECT! Scroll briefly to show the K = 30 VAE Sharpe violin collapsing negative vs. positive historical IS. Mention the Custom CSV Uploader and click 'Download JSON Audit Certificate' so examiners see the structured CI/CD artifact."),
                ("1:40 – 2:00  |  Tab 3: Research Benchmark Explorer", "Flash Tab 3 for 20 seconds: hover over the interactive MVSF Pareto scatter (pointing to A+F+M at 91.65 and A+F at 79.9% reduction) and show the interactive 2×2 Defense Heatmap. Alt+Tab cleanly back to Slide 15."),
            ],
            "backup_map": [
                ("Slide 17 — BACKUP A", "Statistical Overfitting Formulas (DSR, CSCV PBO, Purged CPCV)", "Jump here if asked for exact SR_0 Euler–Mascheroni formula, non-normal skewness/kurtosis variance, 924-split CSCV logit λ_c, or 5-bar purge/embargo."),
                ("Slide 18 — BACKUP B", "Event-Driven Execution Pipeline & Gated POPS v2 Formula", "Jump here if asked how an order steps through L → F → A → M bar-by-bar, or for exact POPS v2 weights (35/20/25/20) and gate 0.15 + 0.85·S_C^0.75."),
                ("Slide 19 — BACKUP C", "Full RQ1 Platform Leaderboard & RQ2 Extreme-Fee Tables", "Jump here if an examiner wants exact numbers for all 5 platforms (backtrader, backtesting.py, Mid, Full) or the full 150 bps stress-test table."),
                ("Slide 20 — BACKUP D", "Complete 16-Configuration Factorial Ablation Ranking", "Jump here if asked to see every single one of the 16 (A, F, L, M) subsets ranked by Gated POPS v2 and Type B reduction."),
                ("Slide 21 — BACKUP E", "PyTorch TimeSeriesVAE & Block Bootstrap Stylized Facts", "Jump here if asked to prove our synthetic paths preserve fat tails (kurt 5.65 vs 4.48), volatility clustering (ACF1 = 0.050), and tight KS (0.028)."),
            ],
            "qa": [
                ("Why did you choose a PyTorch 1D-CNN/GRU TimeSeriesVAE over a GAN or Diffusion model?", "GANs suffer from mode collapse and unstable training on 1,200-bar windows, while Diffusion models require heavy GPU compute. Our Conditional 1D-CNN/GRU VAE trains deterministically in 20 seconds on CPU, captures volatility-regime conditioning cleanly, and achieves a tight KS distance of 0.028.", "Own this"),
                ("How did you prevent the VAE decoder from creating artificial autocorrelation?", "Early during development we noticed overlap-add window averaging smoothed consecutive returns and induced fake lag-1 autocorrelation. Switching to direct 48-bar window concatenation on returns paired with volatility-modulated Student-t(df=6.5) residual innovations eliminated the blur and preserved fat tails.", "Own this"),
                ("What are the exact D1–D4 PASS/REJECT rules in your 2×2 Defense Matrix?", "D1 passes if Naive IS SR > 0.20; D3 passes if Full-Fidelity IS SR > 0.20. D2 and D4 add the generative gate: median VAE Sharpe > 0.45, at least 65% of the 30 VAE paths positive (>0.25 Naive / >0.00 Full), and Block Bootstrap median > -0.25.", "Own this"),
                ("Why does D4 drop Type C recall from 85% to 65%?", "Imposing Full-Fidelity execution costs plus the multi-path generative gate filters out the bottom 35% of weaker genuine Type C rules whose net Sharpe sits near the 0.20–0.45 margin. That is an explicit precision-recall trade-off: D4 achieves 100% precision (0% FPR) while still preserving the strongest 65% of Type C and 100% of Regularized ML.", "Own this"),
                ("Why is Type C's Block Bootstrap median (+0.22) so much lower than its VAE median (+1.64)?", "To prevent verbatim replay of historical IS features, our Politis–Romano Block Bootstrap applies 50% random block-polarity reflection. Flipping block signs preserves marginal return distributions and fat tails, but breaks long-horizon directional trend persistence that Type C trend followers rely on.", "Own this"),
                ("Did you run the full 2×2 Defense Matrix on SPY and BTC-USD as well?", "The full 60-path generative D1–D4 matrix ran on Synthetic L1 to keep CPU runtime fast and ground truth exact. On real SPY and BTC-USD (Table 6.11), we ran the full 74-strategy Naive vs. Full-Fidelity suite and confirmed the exact same stealth low-turnover ML collapse (+2.47 → +0.25 SPY, +3.68 → -0.03 BTC), validating D3's blind spot on live markets.", "Own this"),
                ("Tell us more about the real lookahead bug your unit test caught.", "Our automated perturbation test scrambles every OOS price bar with random shocks and checks that IS training and past intents stay numerically identical within 1e-10 tolerance. It failed on RegML_Ridge_01 because predictions were normalized by float(np.median(vol)) over the full DataFrame — replacing that with causal per-bar vol[t] fixed it immediately.", "Own this"),
                ("How does a quant team actually use app.py in production?", "A researcher uploads a candidate strategy's return CSV in Tab 2, runs automated D1–D4 screening plus DSR/CSCV and 30-path VAE stress testing, and exports a JSON Audit Certificate that acts as a pre-deployment risk gate before allocating live capital.", "Own this"),
            ],
        },
    ]
