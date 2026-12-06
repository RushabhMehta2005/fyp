"""Chapters 1 to 4 builders for the VJTI Final Year Project Report.

Covers:
  - Chapter 1: Introduction (1.1 - 1.6)
  - Chapter 2: Literature Review (2.1 - 2.3, Table 2.1)
  - Chapter 3: Proposed System (3.1 - 3.7, Table 3.1, Equations 3.1 - 3.13)
  - Chapter 4: System Design and Analysis (4.1 - 4.7, Figures 4.1 - 4.2, Tables 4.1 - 4.2)
"""

from __future__ import annotations

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

from config import FIGURES_DIR
from scripts.report_helpers import (
    add_bullet_list,
    add_chapter_heading,
    add_figure,
    add_numbered_equation,
    add_para,
    add_section_heading,
    add_styled_table,
    add_subsection_heading,
)


def build_chapter_1(doc: Document) -> None:
    """Chapter 1: Introduction."""
    add_chapter_heading(doc, "Chapter 1: Introduction", page_break=False)

    add_section_heading(doc, "1.1 Background")
    add_para(
        doc,
        "Algorithmic and quantitative trading accounts for a large share of daily transaction volume across equity, futures, and digital asset exchanges. Before allocating live capital, trading teams rely on historical simulation, known as backtesting, to evaluate candidate trading rules, size risk budgets, and compare statistical or machine learning models. Unlike laboratory experiments in physical sciences, financial markets supply only one historical path marked by low signal-to-noise ratios, shifting volatility regimes, fat-tailed returns, and adaptive counterparties. Repeatedly testing candidate rules on the same historical sample therefore produces strategies that look strong in-sample (IS) by fitting sample noise or exploiting simplified simulator assumptions [1], [2].",
    )

    add_subsection_heading(doc, "1.1.1 The Backtest Overfitting Crisis in Quantitative Finance")
    add_para(
        doc,
        "Empirical finance studies document widespread out-of-sample (OOS) degradation from multiple testing and backtest overfitting. Harvey, Liu, and Zhu [3] catalogued at least 316 published cross-sectional return factors and showed that once multiple-testing adjustments are applied, most reported factors fail to meet standard statistical significance thresholds. McLean and Pontiff [4] studied 97 academic return predictors and measured an average 26 percent return decline out-of-sample before publication and a 58 percent decline after publication as investors traded the signals. On live algorithmic trading data, Wiecki, Campbell, Lent, and Stauth [10] analyzed a cohort of 888 Quantopian trading algorithms and found that backtest Sharpe ratios exhibited very weak predictive power for live out-of-sample Sharpe ratios.",
    )
    add_para(
        doc,
        "Bailey, Borwein, López de Prado, and Zhu [1] defined backtest overfitting formally as selecting a strategy configuration that maximizes in-sample risk-adjusted performance when its expected out-of-sample performance falls below the median of the tested universe. In live trading, overfitting leads to capital losses and wasted research effort. Simplified close-to-close backtesters worsen this problem by assuming orders execute immediately at mid-price or closing prices with zero bid-ask spread, zero queue uncertainty, zero latency, zero market impact, and zero adverse selection.",
    )

    add_subsection_heading(doc, "1.1.2 Market Microstructure Fidelity and Machine Learning Overfitting")
    add_para(
        doc,
        "Backtest overfitting in practice stems from two distinct mechanisms that interact during strategy evaluation. The first mechanism is microstructure simulation illusion. High-turnover technical rules and passive limit-order scalpers often show Sharpe ratios between 2.0 and 4.0 on frictionless close-to-close or optimistic limit-fill backtesters because the engine assumes 100 percent fill rates at favorable bid or ask quotes while ignoring informed counterparties. As Lalor and Swishchuk [7] show, passive fills in real limit order books (LOBs) are conditioned on directional order flow: resting buy orders fill disproportionately right before price drops, turning apparent spread capture into systematic adverse-selection losses.",
    )
    add_para(
        doc,
        "The second mechanism is high-capacity machine learning (ML) memorization. Non-parametric models such as unregularized Random Forests, deep Gradient Boosted Trees, and over-parameterized Multilayer Perceptrons have enough capacity to fit dozens of lagged technical and microstructure features to a single historical IS path with near-zero training error. High-turnover ML classifiers can be exposed by realistic trading costs, but a quieter failure mode arises when an ML model trains on multi-bar forward horizons with a minimum holding period of 12–16 bars. These low-turnover memorizing ML strategies trade infrequently enough to pass even full-fidelity LOB execution friction in-sample while failing out-of-sample. Detecting this failure mode requires a second validation layer that evaluates candidate strategies across ensembles of synthetic market trajectories preserving empirical stylized facts while breaking single-path memorization [6], [9].",
    )

    add_section_heading(doc, "1.2 Motivation")
    add_para(
        doc,
        "Quantitative researchers and students currently work with disconnected tools. Financial econometrics offers formal statistical tests such as the Deflated Sharpe Ratio (DSR) [2], Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting (CSCV PBO) [1], and Purged and Embargoed Combinatorial Cross-Validation (CPCV) [5]. Meanwhile, open-source Python libraries such as backtrader [17], backtesting.py [18], and LOB simulators such as HftBacktest [15] expose very different default execution rules. A practical engineering question remains open: how much overfitting protection does each platform deliver against strategies with known ground truth, and which specific microstructure simulation modules contribute most relative to their complexity?",
    )
    add_para(
        doc,
        "Without a controlled ground-truth benchmark, it is hard to tell whether a simulator rejects bad strategies because it models market microstructure accurately or simply because it applies punitive flat fees that also wipe out genuine economic signals. Platform builders also need clear guidance on Minimum Viable Simulation Fidelity (MVSF), the smallest set of execution modules needed to curb overfitting without full tick-by-tick Level-3 exchange replay. Finally, as ML-based trading grows, audit teams need empirical evidence on whether microstructure simulation alone is enough or must be paired with generative synthetic-path testing.",
    )

    add_section_heading(doc, "1.3 Problem Statement")
    add_para(
        doc,
        "Current backtesting studies lack a reproducible, zero-lookahead, ground-truth benchmark that compares trading platforms head-to-head, quantifies individual microstructure fidelity modules, and tests both rule-based and machine learning strategies against generative synthetic market paths. This project addresses that gap by answering four research questions:",
    )

    add_bullet_list(
        doc,
        [
            (
                "RQ1 (Platform Comparison):",
                "How effectively do five representative platforms—Vectorized Naive, backtrader (default broker), backtesting.py (commission and spread), Mid-Fidelity (Fill Probability + Latency), and Full-Fidelity (Adverse Selection + Fill Probability + Latency + Market Impact)—separate random noise, overfit strategies, and low-turnover robust strategies on synthetic L1 microstructure data and real equity and cryptocurrency markets?",
            ),
            (
                "RQ2 (Statistical Overfitting Metrics and Anti-Gaming Scoring):",
                "How accurately do exact CSCV PBO (S = 12 blocks, 924 splits), Deflated Sharpe Ratio (DSR), and Purged CPCV versus rolling Walk-Forward Validation (WFV) distinguish overfit from robust strategies, and how can a composite Platform Overfitting Protection Score (Gated POPS_{v2}) rank platforms without rewarding degenerate extreme-fee simulators?",
            ),
            (
                "RQ3 (Microstructure Feature Attribution and MVSF):",
                "Across the 2^{4} = 16 factorial ablation of Adverse Selection (A), Fill Probability (F), Latency Injection (L), and Market Impact (M), what is each module's exact Shapley contribution to overfitting reduction, and which configurations lie on the Gated POPS_{v2} Pareto frontier or achieve the strongest 2-module protection?",
            ),
            (
                "RQ4 (Microstructure Fidelity vs. Generative Synthetic Validation):",
                "Can full microstructure simulation fidelity alone block low-turnover ML overfitting, or is an orthogonal 2×2 combination of microstructure fidelity and generative synthetic paths (PyTorch TimeSeriesVAE and Politis–Romano Block Bootstrap) required to eliminate false positives across all overfit archetypes?",
            ),
        ],
    )

    add_para(doc, "To answer RQ1–RQ4, this project delivers four engineering components:")
    add_bullet_list(
        doc,
        [
            ("Controlled 74-Strategy Ground-Truth Suite:", "74 seeded, strictly causal strategies spanning 20 Type A random baselines, 20 Type B-Rule overfit strategies (15 IS grid-mined across 432 technical combinations plus 5 passive limit scalpers), 12 Type B-ML overfit strategies (Random Forests, Gradient Boosted Trees, MLPs, and 3 low-turnover ML models), 20 Type C robust strategies, and 2 L_{2}-regularized honest ML baselines."),
            ("Configurable 4-Toggle LOB Engine and 5-Platform Adapter Suite:", "An event-driven simulator with four independent microstructure modules (A, F, L, M) alongside unified execution adapters wrapping live backtrader and backtesting.py frameworks."),
            ("Exact Overfitting Detectors and Gated POPS_{v2}:", "Exact Bailey and López de Prado DSR, exact 924-split CSCV PBO, Purged CPCV vs. WFV, exact 16-coalition Shapley attribution, and the multiplicatively gated POPS_{v2} benchmark metric."),
            ("Generative Validation Engine and Interactive Audit Workbench:", "A CPU-efficient PyTorch 1D-CNN/GRU TimeSeriesVAE and Politis–Romano Block Bootstrap trained strictly on IS data, stylized-fact checks, 2×2 Defense Matrix evaluation (D1–D4), and an interactive Streamlit and Plotly Quant Audit Workbench (app.py) with JSON Audit Certificate export."),
        ],
    )

    add_section_heading(doc, "1.4 Scope")
    add_para(
        doc,
        "The benchmark operates within defined experimental boundaries. First, controlled microstructure tests use a parametric L1 synthetic LOB bar generator (mid-price, bid-ask spread, top-of-book depth, three-state Markov volatility and liquidity regimes, weak causal trend and latent alpha, and internal correlated order-flow toxicity) alongside real daily OHLCV series for SPY, QQQ, BTC-USD, and ETH-USD fetched via yfinance and augmented with strictly causal spread and depth proxies. Paid Level-3 message-level exchange feeds (such as NASDAQ ITCH or LOBSTER) fall outside the project budget.",
    )
    add_para(
        doc,
        "Second, platform benchmarking covers open-source Python frameworks with local programmatic APIs (Vectorized Naive, backtrader, backtesting.py, and our Mid- and Full-Fidelity event-driven engines). Commercial or web-hosted simulators such as HFTS [16] are reviewed qualitatively in Chapter 2 rather than swept locally. Third, simulations evaluate single-asset capital allocation without multi-asset cross-impact, short-borrow financing fees, or live exchange routing. Within these boundaries, the entire RQ1–RQ4 pipeline runs deterministically on standard CPU hardware in under four minutes.",
    )

    add_section_heading(doc, "1.5 Report Organization")
    add_para(
        doc,
        "Chapter 2 reviews the literature on backtest overfitting, statistical detectors, market microstructure simulation, trading platforms, and generative financial models, concluding with four research gaps. Chapter 3 specifies the proposed benchmark system, mathematical models for all four fidelity toggles, exact overfitting statistics, Gated POPS_{v2}, Shapley attribution, and the 2×2 Defense Matrix rules. Chapter 4 describes the software architecture, causal feature pipeline, PyTorch TimeSeriesVAE topology, and interactive workbench. Chapter 5 documents the Python implementation, dataset splits, automated lookahead testing, and unit tests. Chapter 6 presents and discusses empirical results for RQ1 through RQ4 along with methodological caveats. Chapter 7 summarizes key findings, limitations, and future work. Chapter 8 lists all 22 verified IEEE references, and Appendix A consolidates mathematical notation.",
    )

    add_section_heading(doc, "1.6 Conclusion")
    add_para(
        doc,
        "This chapter framed backtest overfitting as a combined statistical and execution-modeling problem extended in modern practice by low-turnover ML memorization. It defined four research questions (RQ1–RQ4), outlined four engineering deliverables, and stated the experimental scope. Chapter 2 surveys the foundational literature and identifies the specific gaps addressed by this benchmark.",
    )


def build_chapter_2(doc: Document) -> None:
    """Chapter 2: Literature Review."""
    add_chapter_heading(doc, "Chapter 2: Literature Review", page_break=True)

    add_section_heading(doc, "2.1 Technical Background")

    add_subsection_heading(doc, "2.1.1 Backtesting and Risk-Adjusted Performance Metrics")
    add_para(
        doc,
        "Backtesting replays trading decisions over historical price series to estimate expected return, volatility, drawdown, and turnover. The standard performance statistic is the annualized Sharpe ratio (SR), defined as mean excess strategy return divided by return standard deviation and scaled by the square root of annual sampling frequency. Complementary diagnostics—Sortino ratio, maximum drawdown, win rate, and average bar turnover—summarize downside risk and trading intensity. Because financial returns display skewness, excess kurtosis (fat tails), and volatility clustering, raw Sharpe estimates carry wide sampling variance and upward selection bias when many configurations are tested on one finite sample [2], [5].",
    )

    add_subsection_heading(doc, "2.1.2 Statistical Overfitting Detection: DSR, CSCV PBO, and Purged CPCV")
    add_para(
        doc,
        "Financial econometrics relies on three main statistical tools to detect selection bias. First, the Probabilistic Sharpe Ratio (PSR) and its multiple-testing extension, the Deflated Sharpe Ratio (DSR) of Bailey and López de Prado [2], compute the probability that a strategy's true Sharpe ratio exceeds the expected maximum benchmark SR_{0} from N independent zero-skill trials while adjusting standard error for sample skewness and non-excess kurtosis. Second, Combinatorially Symmetric Cross-Validation (CSCV) [1] splits a T × N return matrix into S equal contiguous blocks (typically S = 12, giving C(12, 6) = 924 symmetric splits) and computes the Probability of Backtest Overfitting (PBO): the fraction of splits where the in-sample winner ranks below the out-of-sample median. Third, Combinatorial Purged Cross-Validation (CPCV) [5] adds boundary purging and post-test embargoes to block serial-correlation leakage while lowering estimation variance compared with sequential Walk-Forward Validation (WFV) [9].",
    )

    add_subsection_heading(doc, "2.1.3 Order-Book Microstructure Simulation")
    add_para(
        doc,
        "Modern exchanges match orders through continuous double-auction Limit Order Books (LOBs) governed by price-time priority [14]. Live execution introduces four frictions absent from vectorized close-to-close backtests: (i) network and matching-engine latency delays that make resting quotes stale during fast price moves; (ii) queue-position competition and asymmetric fill probabilities, where passive limit orders rarely fill ahead of favorable moves but fill reliably when opposing flow sweeps the quote [20]; (iii) adverse selection from informed order flow, formalized in the sequential-trade models of Glosten and Milgrom [21] and Kyle [22] and studied directly for execution simulators by Lalor and Swishchuk [7]; and (iv) nonlinear market impact, modeled by Almgren and Chriss [19] as a square-root function of order participation separating temporary slippage from permanent price displacement.",
    )

    add_subsection_heading(doc, "2.1.4 Generative Modeling for Financial Time Series")
    add_para(
        doc,
        "Testing a trading rule on a single historical realization cannot easily separate genuine economic edge from memorization of sample noise. Non-parametric resampling via the Stationary Geometric Block Bootstrap of Politis and Romano [11] preserves serial dependence, fat tails, and volatility clustering by drawing contiguous blocks of random geometric length. Deep generative models—including Generative Adversarial Networks (GANs) [6] and Variational Autoencoders (VAEs) [12]—learn multivariate trajectory distributions conditioned on volatility regimes. A usable financial path generator must reproduce empirical stylized facts—leptokurtic return tails (kurtosis > 3), positive autocorrelation of absolute returns (volatility clustering), and small two-sample Kolmogorov–Smirnov (KS) distance—rather than producing independent Gaussian random walks.",
    )

    add_section_heading(doc, "2.2 Related Work")

    add_subsection_heading(doc, "2.2.1 The Empirical Overfitting Crisis")
    add_para(
        doc,
        "Empirical research establishes the magnitude of false discoveries in quantitative strategy design. Bailey et al. [1] showed that moderate parameter sweeps over finite return series routinely produce PBO above 50 percent, causing top in-sample strategies to trail median alternatives out-of-sample. Harvey, Liu, and Zhu [3] reviewed at least 316 published equity return factors and argued that conventional t-statistic hurdles of 2.0 are far too permissive under repeated testing, recommending hurdles above 3.0. McLean and Pontiff [4] corroborated this empirically across 97 anomalies, finding a 26 percent return decay out-of-sample and a 58 percent decay after publication. Evaluating live algorithmic trading directly, Wiecki et al. [10] tracked 888 Quantopian algorithms and showed that backtest Sharpe ratios barely predicted live out-of-sample Sharpe ratios. Similarly, Deep, Deep, and Lamptey [8] evaluated microstructure signals under strict walk-forward validation and reported modest, statistically insignificant performance (Sharpe 0.33, p = 0.34) once honest validation discipline was enforced.",
    )

    add_subsection_heading(doc, "2.2.2 Statistical Corrections and Cross-Validation")
    add_para(
        doc,
        "Bailey and López de Prado [2] derived the closed-form Deflated Sharpe Ratio by combining Extreme Value Theory (using the Euler–Mascheroni approximation for the expected maximum of N standard normals) with Mertens' non-normal Sharpe variance adjustment. López de Prado [5] formalized Purged and Embargoed CPCV, noting that single-path Walk-Forward Validation carries high variance and path-selection noise. In a controlled synthetic environment, Arian, Norouzi Mobarekeh, and Seco [9] compared CPCV, K-fold cross-validation, and Walk-Forward methods for machine learning trading strategies, confirming that CPCV achieves lower estimation variance and more reliable overfitting detection than WFV.",
    )

    add_subsection_heading(doc, "2.2.3 Market Simulation Fidelity and Adverse Selection")
    add_para(
        doc,
        "Microstructure studies show that execution realism strongly affects backtest outcomes at short and medium horizons. Gould et al. [14] surveyed the statistical mechanics of limit order books and order-flow dynamics. Almgren and Chriss [19] formulated the square-root temporary and permanent impact model used widely in optimal execution. Cont, Kukanov, and Stoikov [20] linked short-horizon price changes and passive fill outcomes directly to L1 order-book imbalance and queue depth. Building on the adverse-selection theory of Glosten and Milgrom [21] and Kyle [22], Lalor and Swishchuk [7] analyzed market simulation under adverse selection and showed that omitting toxic order-flow correlation induces large upward bias in simulated limit-order strategies. However, prior work has not placed Adverse Selection, Fill Probability, Latency, and Market Impact inside a unified 2^{4} factorial ablation to measure their exact Shapley attributions [13].",
    )

    add_subsection_heading(doc, "2.2.4 Existing Trading Platforms and Simulators")
    add_para(
        doc,
        "Backtesting software covers a broad spectrum of execution assumptions. General-purpose Python frameworks such as backtrader [17] and backtesting.py [18] support fast prototyping on OHLCV bars; default backtrader executes next-bar open orders with zero commission unless reconfigured, while backtesting.py provides static commission and spread arguments without queue dynamics, latency distributions, or toxic-flow modeling. Specialized high-frequency tools such as HftBacktest [15] and HFTS [16] model tick-level order queues and feed/order latency for market-making research. Despite widespread adoption, these execution tiers have not been evaluated head-to-head on an identical ground-truth strategy suite.",
    )

    add_subsection_heading(doc, "2.2.5 Synthetic Data and Generative Validation")
    add_para(
        doc,
        "Generative path testing offers an additional safeguard against single-path historical overfitting. Sun and Lyuu [6] trained GANs on historical price series to generate synthetic market scenarios for backtesting trading strategies, showing improved rejection of curve-fitted rules relative to single-history testing. Non-parametric stationary block resampling [11] and Variational Autoencoders [12] provide complementary mechanisms for sampling alternative market realizations. Still, prior generative backtesting work generally evaluates synthetic paths under frictionless or flat-cost assumptions, leaving unexamined whether generative paths alone stop passive limit-order illusions or how generative testing interacts with full-fidelity LOB execution.",
    )

    # Table 2.1: Structured Literature Review Summary covering all 22 verified references
    lit_rows = [
        ["[1] Bailey et al. (2017)", "CSCV and PBO", "Defines exact S-block combinatorial PBO and rank logits λ_{c} used in RQ2."],
        ["[2] Bailey & López de Prado (2014)", "Deflated Sharpe Ratio (DSR)", "Provides multiple-testing SR_{0} hurdle and non-normal variance formula."],
        ["[3] Harvey, Liu & Zhu (2016)", "Factor Zoo (at least 316 factors)", "Documents multiple-testing false discovery risk in empirical finance."],
        ["[4] McLean & Pontiff (2016)", "Anomaly Decay (-26% / -58%)", "Quantifies empirical OOS and post-publication return degradation."],
        ["[5] López de Prado (2018)", "Financial ML and Purged CPCV", "Introduces Purged and Embargoed CPCV and causal backtesting discipline."],
        ["[6] Sun & Lyuu (2022)", "GAN Backtesting Paths", "Motivates generative synthetic-path stress testing in RQ4."],
        ["[7] Lalor & Swishchuk (2024)", "Adverse Selection Simulation", "Basis for the Adverse Selection (A) toxic-flow toggle in RQ1–RQ4."],
        ["[8] Deep, Deep & Lamptey (2025)", "Walk-Forward Microstructure Audit", "Shows honest WFV yields modest results (Sharpe 0.33, p = 0.34)."],
        ["[9] Arian et al. (2024)", "ML OOS Testing Comparison", "Compares CPCV and WFV in a synthetic controlled environment."],
        ["[10] Wiecki et al. (2016)", "Quantopian 888-Algo Study", "Shows backtest Sharpe barely predicts live OOS Sharpe in practice."],
        ["[11] Politis & Romano (1994)", "Stationary Block Bootstrap", "Non-parametric path generator preserving fat tails and vol clustering."],
        ["[12] Kingma & Welling (2014)", "Variational Autoencoders", "Probabilistic ELBO foundation for our PyTorch TimeSeriesVAE."],
        ["[13] Shapley (1953)", "Cooperative Game Attribution", "Axiomatic framework for decomposing (A, F, L, M) importance in RQ3."],
        ["[14] Gould et al. (2013)", "Limit Order Books Survey", "Microstructure background for LOB spread, depth, and queue mechanics."],
        ["[15] HftBacktest Contributors", "Open-Source HFT Backtester", "Reference design for queue-position and feed/order latency modeling."],
        ["[16] HFTS", "HFT Simulator Documentation", "Reference architecture for high-fidelity order-book simulation."],
        ["[17] Rodriguez (Backtrader)", "Python Event Backtesting", "Benchmarked directly in RQ1 under default broker execution."],
        ["[18] Pavlin (Backtesting.py)", "Fast Bar Backtesting", "Benchmarked directly in RQ1 with static commission and spread."],
        ["[19] Almgren & Chriss (2001)", "Optimal Execution Impact", "Square-root temporary and permanent impact equations for Toggle M."],
        ["[20] Cont et al. (2014)", "Order Book Event Impact", "L1 queue depth and order-flow imbalance basis for Toggle F."],
        ["[21] Glosten & Milgrom (1985)", "Informed Trading Spreads", "Sequential-trade adverse selection foundation for Toggle A."],
        ["[22] Kyle (1985)", "Continuous Auctions & Insiders", "Theoretical link between informed order flow and price impact."],
    ]
    add_styled_table(
        doc,
        caption="Table 2.1: Structured Literature Review Summary Covering All 22 References",
        headers=["Reference", "Primary Topic", "Relevance to The Overfitting Benchmark"],
        rows=lit_rows,
        col_widths_in=[1.70, 1.65, 2.65],
        font_size=8.4,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "2.3 Research Gap Identification")
    add_para(
        doc,
        "Reviewing the 22 works in Table 2.1 highlights four unresolved gaps in quantitative trading simulation and validation:",
    )
    add_bullet_list(
        doc,
        [
            ("Gap 1 — No Head-to-Head Platform Overfitting Benchmark:", "Open-source platforms (backtrader, backtesting.py, vectorized scripts, and LOB engines) are rarely compared on measured overfitting protection using an anti-gaming composite metric."),
            ("Gap 2 — No Complete Microstructure Factorial Ablation (MVSF):", "Adverse Selection, Fill Probability, Latency, and Market Impact are studied separately, but no prior benchmark evaluates all 2^{4} = 16 combinations with exact Shapley attribution to map the complexity-protection trade-off."),
            ("Gap 3 — Limited Ground-Truth Strategy Controls:", "Evaluating overfitting detectors on unlabeled strategies leaves ground truth uncertain because a poor OOS return can stem from either overfitting or a regime shift. A ground-truth suite spanning random, grid-mined, scalping, ML-memorizing, and robust rules enables exact FPR, TPR, and F1 measurement."),
            ("Gap 4 — Unmeasured Interaction Between Microstructure Fidelity and Generative Paths:", "Microstructure studies seldom include low-turnover ML memorizers, while synthetic-path studies seldom model LOB adverse selection or queue fill asymmetry. Their combined 2×2 complementarity remains untested."),
        ],
    )


def build_chapter_3(doc: Document, tables: dict[str, pd.DataFrame]) -> None:
    """Chapter 3: Proposed System."""
    add_chapter_heading(doc, "Chapter 3: Proposed System", page_break=True)

    add_section_heading(doc, "3.1 Overview of the Benchmark Framework")
    add_para(
        doc,
        "The Overfitting Benchmark is a seeded, strictly causal evaluation framework organized into four layers: (1) a dual data layer combining a controlled L1 synthetic LOB generator with four real equity and crypto series plus IS-trained generative path engines; (2) a controlled ground-truth suite of 74 strategies; (3) an event-driven simulator with four independent microstructure toggles alongside unified adapters for external backtesting libraries; and (4) an evaluation engine computing exact DSR, 924-split CSCV PBO, Purged CPCV vs. WFV, Gated POPS_{v2}, exact 16-coalition Shapley values, and the 2×2 Defense Matrix.",
    )

    add_section_heading(doc, "3.2 Controlled Ground-Truth Strategy Suite (74 Strategies)")
    add_para(
        doc,
        "Every strategy implements a common causal interface outputting per-bar target portfolio weight q_{t} ∈ [−1, 1], order type o_{t} ∈ {MARKET, LIMIT}, and passive quote offset δ_{t} (in basis points) using only public market observations through bar t. Simulator-internal state (hidden informed order flow) is stripped before strategy execution. Table 3.1 summarizes all 74 strategies across 7 categories.",
    )

    ml_bk = tables["rq4_ml"].set_index("category")
    s_rows = [
        ["Type A (Random)", "20", "Noise (0)", "1", f"{ml_bk.loc['Type A (Random)', 'mean_turnover']:.3f}", "Seeded Markov switches, AR(1) Gaussian noise, clipped random walks (20% passive). Expected OOS SR ≈ 0."],
        ["Type B-Grid", "15", "Overfit Rule", "432", f"{ml_bk.loc['Type B-Grid', 'mean_turnover']:.3f}", "Top-15 diverse technical combos (EMA+RSI, Bollinger+Mom, Oscillator) grid-mined strictly on IS."],
        ["Type B-Scalpers", "5", "LOB Illusion", "25", f"{ml_bk.loc['Type B-Scalpers', 'mean_turnover']:.3f}", "High-turnover passive limit contrarian scalpers collecting illusory half-spread under naive execution."],
        ["Type B-ML (Hi-T)", "9", "Overfit ML", "80–120", f"{ml_bk.loc[['Type B-ML (RF)','Type B-ML (GBT)','Type B-ML (MLP)'], 'mean_turnover'].mean():.3f}", "Deep RF (3), GBT/HistGBT (3), and 3-layer MLPs (2 sklearn + 1 PyTorch) trained on 28 causal features (1-bar label)."],
        ["Type B-ML (Lo-T)", "3", "Stealth ML", "100", f"{ml_bk.loc['Type B-ML (Low-Turn)', 'mean_turnover']:.3f}", "RF, GBT, and MLP trained on 10–15 bar IS horizons with 12–16 bar min holding period. Low turnover limits LOB friction impact."],
        ["Type C (Robust)", "20", "Genuine", "1", f"{ml_bk.loc['Type C (Robust)', 'mean_turnover']:.3f}", "Fixed a priori vol-targeted trend (7), slow momentum (7), and latent-signal factor (6) with deadband 0.10."],
        ["Regularized ML", "2", "Honest ML", "2", f"{ml_bk.loc['Regularized ML', 'mean_turnover']:.3f}", "L_{2}-regularized Ridge (α = 500) and Logistic (C = 0.01) on 3 core slow macro features with vol-targeting."],
    ]
    add_styled_table(
        doc,
        caption="Table 3.1: Controlled Ground-Truth Strategy Suite Taxonomy (74 Strategies Across 7 Categories)",
        headers=["Category", "N", "Ground Truth", "Trials", "Mean Turn.", "Construction and Intended Stress Mechanism"],
        rows=s_rows,
        col_widths_in=[1.15, 0.36, 0.85, 0.55, 0.65, 2.44],
        font_size=8.6,
        bold_rows={4, 5},
        align_cols=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
    )

    add_para(
        doc,
        "On Synthetic L1, the 6 latent-signal Type C strategies (TypeC_Latent_01 to TypeC_Latent_06) blend an exponentially smoothed latent_alpha factor with a slow dual-EMA trend signal using fixed weights w_{lat} ∈ [0.50, 0.75]. On real market datasets (SPY, QQQ, BTC-USD, ETH-USD), where no synthetic latent_alpha column exists, these 6 strategies automatically switch to a causal long-horizon risk-premium and slow-trend fallback: combined_{t} = clip(0.45 + 0.55 · tanh(1.2 · (C_{t} − EMA_{trend,t}) / (C_{t} σ_{t} √(0.4 · L_{trend}))), −0.5, 1.0), scaled by target volatility (12% annualized) and filtered through the same 0.10 rebalance deadband.",
        bold_prefix="Type C Real-Market Fallback: ",
    )

    add_section_heading(doc, "3.3 Configurable Event-Driven Execution Engine")
    add_para(
        doc,
        "At bar t, a desired weight change Δq_{t} = q_{t} − q̂_{t−1} maps to dollar order notional Q_{t} = |Δq_{t}| · AUM_{ref}, where AUM_{ref} is scaled to 2.5 percent of median bar dollar volume (clamped to [$1M, $250M]) so synthetic L1 bars and liquid real assets face comparable participation rates. Under the Naive baseline (A = F = L = M = 0), market orders fill frictionlessly at mid-price close and passive limit orders receive 100 percent fill probability earning the full half-spread offset. Whenever any fidelity toggle is active, a base exchange commission of 0.5 bps/side applies alongside the active modules below.",
    )

    add_para(doc, "Latency Injection (Toggle L): ", bold_prefix="1. ")
    add_para(
        doc,
        "Models stochastic network and matching-engine round-trip latency via a seeded log-normal draw τ_{t}, converting heavy-tailed latency spikes into discrete bar delays d_{t} ∈ {0, 1, 2} plus intra-bar stale-quote arrival slippage c_{L}(t):",
    )
    add_numbered_equation(
        doc,
        [
            r"$\tau_t \sim \mathrm{LogNormal}(\mu_L, \sigma_L^2)$",
            r"$c_L(t) = \alpha_L\, s_t \min(\tau_t, 2) + \beta_L\, \sigma_t \sqrt{\min(\tau_t, 2)}$",
        ],
        "3.1",
        "eq_3_1_latency.png",
    )
    add_para(
        doc,
        "where s_{t} is the fractional quoted bid-ask spread, σ_{t} is local bar volatility, and (α_{L}, β_{L}) are larger for passive quotes (0.40, 0.22) than for market orders (0.15, 0.07) to capture stale-quote sniping during rapid moves.",
    )

    add_para(doc, "Queue and Fill Probability (Toggle F): ", bold_prefix="2. ")
    add_para(
        doc,
        "Captures Cont–Kukanov–Stoikov [20] queue-position competition and asymmetric passive fill probability conditioned on next-bar return r_{t+1}. Let q_{ratio} = Q_{shares} / D_{top} be order size relative to L1 depth and v_{ratio} = Q_{shares} / V_{t} be volume participation. For passive limit orders:",
    )
    add_numbered_equation(
        doc,
        [
            r"$p_{\mathrm{fill}}(t) = p_{\mathrm{fav}}\, e^{-\alpha_q q_{\mathrm{ratio}}} \frac{1}{1+4 v_{\mathrm{ratio}}}\,\mathbb{I}(\Delta q_t r_{t+1} > 0)$",
            r"$\quad +\; p_{\mathrm{adv}}\, e^{-0.12\, q_{\mathrm{ratio}}}\,\mathbb{I}(\Delta q_t r_{t+1} \leq 0)$",
        ],
        "3.2",
        "eq_3_2_fill.png",
    )
    add_para(
        doc,
        "With calibrated defaults p_{fav} = 0.25 and p_{adv} = 0.92, favorable limit orders frequently go unfilled behind the queue, whereas losing limit orders are swept. Aggressive market orders pay half-spread 0.5 s_{t} plus a book-walk penalty 2.5 × 10^{−4} √max(0, q_{ratio} − 1) when order size exceeds top-of-book depth.",
    )

    add_para(doc, "Adverse Selection / Toxic Order Flow (Toggle A): ", bold_prefix="3. ")
    add_para(
        doc,
        "Following Glosten and Milgrom [21], Kyle [22], and Lalor and Swishchuk [7], the simulator tracks an internal informed order-flow state I_{t} correlated with next-bar standardized price innovation ε_{t+1} (ρ = 0.68 on Synthetic L1; ρ = 0.62 proxy on real data), scaled by a regime toxicity multiplier m_{tox}(t). Passive fills hit by opposing informed flow (−sign(Δq_{t}) · I_{t} > 0) incur pick-off cost:",
    )
    add_numbered_equation(
        doc,
        [
            r"$c_A^{\mathrm{limit}}(t) = c_{\mathrm{base}}\, m_{\mathrm{tox}}(t)$",
            r"$\quad +\; \kappa \max\!\left(0,\; -\mathrm{sign}(\Delta q_t)\, I_t\right)\left(0.58\,\sigma_t + 0.55\, s_t\right)$",
        ],
        "3.3",
        "eq_3_3_adverse.png",
    )
    add_para(
        doc,
        "Aggressive market orders trading into toxic flow incur widened effective spread and adverse drift c_{A}^{mkt}(t) = 0.28 s_{t} m_{tox}(t) + 0.07 κ |I_{t}| σ_{t}, heavily penalizing high-turnover noise while adding mild friction to low-turnover strategies.",
    )

    add_para(doc, "Square-Root Market Impact (Toggle M): ", bold_prefix="4. ")
    add_para(
        doc,
        "Implements the Almgren–Chriss [19] square-root law separating temporary execution slippage from decaying permanent displacement P_{perm}(t) (decay factor 0.75 per bar):",
    )
    add_numbered_equation(
        doc,
        [
            r"$I_{\mathrm{temp}}(t) = \eta\, \sigma_t \sqrt{Q_t / V_t^{\$}}$",
            r"$I_{\mathrm{perm}}(t) = \mathrm{sign}(\Delta q_t)\, \gamma\, \sigma_t \sqrt{Q_t / V_t^{\$}}$",
        ],
        "3.4",
        "eq_3_4_impact.png",
    )
    add_para(
        doc,
        "with defaults η = 0.09 and γ = 0.03. Combining mark-to-market return and total execution costs yields net bar return r_{net}(t) = q̂_{t−1} r_{mkt}(t) − |Δq̂_{t}| (c_{spread} + c_{L} + c_{A} + c_{M} + c_{comm}).",
    )

    add_section_heading(doc, "3.4 Statistical Overfitting Metrics and Gated POPS_{v2}")
    add_para(
        doc,
        "Strategy returns are evaluated with closed-form statistical estimators across all experiments.",
    )

    add_para(doc, "Annualized Sharpe Ratio, IS–OOS Gap, and Retention: ", bold_prefix="Performance Metrics — ")
    add_numbered_equation(
        doc,
        [
            r"$\mathrm{SR}_{\mathrm{ann}} = \frac{\bar{r}}{s_r}\sqrt{B_{\mathrm{yr}}}, \qquad G_{\mathrm{IS-OOS}} = \mathrm{SR}_{\mathrm{IS}} - \mathrm{SR}_{\mathrm{OOS}}$",
            r"$\mathrm{Ret} = \mathrm{SR}_{\mathrm{OOS}} / \mathrm{SR}_{\mathrm{IS}}$",
        ],
        "3.5",
        "eq_3_5_sharpe.png",
    )

    add_para(doc, "Exact Deflated Sharpe Ratio (Bailey and López de Prado, 2014): ", bold_prefix="DSR — ")
    add_para(
        doc,
        "Computed in non-annualized per-period Sharpe units so sample skewness (γ̂_{3}) and non-excess kurtosis (γ̂_{4}, equal to 3.0 for a Gaussian) enter dimensionally exact [2]:",
    )
    add_numbered_equation(
        doc,
        [
            r"$SR_0 \approx \sqrt{V[\{SR_n\}]}\,[(1-\gamma)\,\Phi^{-1}(1 - 1/N)$",
            r"$\quad +\; \gamma\,\Phi^{-1}(1 - 1/(Ne))]$",
        ],
        "3.6",
        "eq_3_6_sr0.png",
    )
    add_numbered_equation(
        doc,
        r"$\mathrm{DSR} = \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{SR} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{SR}^2}}\right)$",
        "3.7",
        "eq_3_7_dsr.png",
    )
    add_para(
        doc,
        "where γ ≈ 0.57721566 is the Euler–Mascheroni constant, N is the number of searched trials (N = 432 for IS grid-mined strategies with the exact 432-trial variance V[{SR_{n}}]; N = 1 for fixed a priori Type C rules), and Φ is the standard normal CDF.",
    )

    add_para(doc, "Exact CSCV PBO and Purged CPCV: ", bold_prefix="CSCV and CPCV — ")
    add_para(
        doc,
        "Partitioning a T × N return matrix into S = 12 contiguous blocks gives C(12, 6) = 924 symmetric splits c = (J_{c}, J̄_{c}). Precomputing block sufficient statistics (∑ r and ∑ r^{2}) evaluates all 924 splits in under 5 ms. With in-sample winner n_{c}^{*} = argmax_{j} SR(J_{c}, j) and out-of-sample rank rank_{OOS}(n_{c}^{*}) ∈ {1, …, N} [1]:",
    )
    add_numbered_equation(
        doc,
        [
            r"$\omega_c = \frac{\mathrm{rank}_{\mathrm{OOS}}(n_c^*)}{N+1}, \qquad \lambda_c = \ln\!\left(\frac{\omega_c}{1-\omega_c}\right)$",
            r"$\mathrm{PBO} = \frac{1}{924}\sum_{c=1}^{924}\mathbb{I}(\lambda_c \leq 0)$",
        ],
        "3.8",
        "eq_3_8_pbo.png",
    )
    add_para(
        doc,
        "In Purged and Embargoed CPCV [5], every training boundary immediately before a test block is purged by Δ_{purge} = 5 bars, and every training boundary immediately after a test block is embargoed by Δ_{embargo} = 5 bars prior to computing IS Sharpe ratios.",
    )

    add_para(doc, "Multiplicatively Gated Platform Overfitting Protection Score (Gated POPS_{v2}): ", bold_prefix="Gated POPS_{v2} — ")
    add_para(
        doc,
        "To score platforms on a [0, 100] scale without rewarding an infinite-fee simulator, we define four normalized sub-scores in [0, 1] from src/metrics/composite_score.py:",
    )
    add_bullet_list(
        doc,
        [
            ("Type B Rejection (S_{B}, weight 35%, reported as B Rej. = 100 · S_{B}):", "S_{B} = 0.50 · clip((SR_{B,naive} − mean(SR_{B,IS})) / max(|SR_{B,naive}| + 1.5, 1.0), 0, 1) + 0.50 · mean(SR_{B,IS} < 0.75)."),
            ("Type A Noise Suppression (S_{A}, weight 20%):", "S_{A} = 0.55 · mean(SR_{A,IS} ≤ 0.25) + 0.45 · clip(1 − max(0, P_{80}(SR_{A,IS})) / 1.5, 0, 1), where P_{80} is the 80th percentile of Type A IS Sharpe."),
            ("Type C Composite Signal Preservation (S_{C}, weight 25%):", "S_{C} = 0.45 · clip(mean(SR_{C,OOS}) / max(SR_{C,naive}, 0.30), 0, 1) + 0.30 · r_{ret} + 0.25 · mean(SR_{C,OOS} > 0.25), where r_{ret} = clip(mean(SR_{C,OOS}) / max(mean(SR_{C,IS}), 0.20), 0, 1) if mean(SR_{C,IS}) > 0 else 0."),
            ("IS–OOS Rank Fidelity (S_{ρ}, weight 20%):", "S_{ρ} = clip((ρ + 0.25) / 1.25, 0, 1), where ρ is the cross-strategy Spearman rank correlation between IS and OOS Sharpe across all 60 strategies."),
        ],
    )
    add_numbered_equation(
        doc,
        r"$\mathrm{POPS}_{v1} = 100\left(0.35\,S_B + 0.20\,S_A + 0.25\,S_C + 0.20\,S_\rho\right)$",
        "3.9",
        "eq_3_9_popsv1.png",
    )
    add_numbered_equation(
        doc,
        [
            r"$g_C = 0.15 + 0.85 \cdot \mathrm{clip}(S_C, 0, 1)^{0.75}$",
            r"$\mathrm{POPS}_{v2} = \mathrm{POPS}_{v1} \times g_C$",
        ],
        "3.10",
        "eq_3_10_popsv2.png",
    )
    add_para(
        doc,
        "When a simulator preserves genuine Type C alpha (S_{C} ≈ 0.91–0.95), g_{C} stays near 0.94–0.97, giving composite scores around 89–92. When a degenerate 150 bps fee simulator destroys Type C alpha (S_{C} = 0.0), g_{C} hits its 0.15 floor, cutting the score by 85 percent.",
    )

    add_para(doc, "Exact Game-Theoretic Shapley Attribution: ", bold_prefix="Shapley Values — ")
    add_para(
        doc,
        "Because microstructure toggles interact nonlinearly (for example, Fill Probability and Adverse Selection act together on passive limit scalpers), one-at-a-time sensitivity checks misallocate credit. Evaluating v(S) across all 2^{4} = 16 subsets S ⊆ F = {A, F, L, M} yields exact Shapley values [13]:",
    )
    add_numbered_equation(
        doc,
        [
            r"$\phi_i(v) = \sum_{S \subseteq \mathcal{F}\setminus\{i\}} \frac{|S|!\,(|\mathcal{F}| - |S| - 1)!}{|\mathcal{F}|!}\,\left(v(S \cup \{i\}) - v(S)\right)$",
            r"$\sum_{i \in \mathcal{F}} \phi_i(v) = v(\mathcal{F}) - v(\emptyset)$",
        ],
        "3.11",
        "eq_3_11_shapley.png",
    )

    add_section_heading(doc, "3.5 Generative Synthetic Path Validation and the 2×2 Defense Matrix")
    add_para(
        doc,
        "To detect low-turnover ML models that evade microstructure friction in-sample, we add a generative validation layer trained strictly on historical IS market windows. Our neural generator, TimeSeriesVAE, is a conditional 1D-CNN + GRU Variational Autoencoder optimized with a variance-regularized ELBO loss [12]:",
    )
    add_numbered_equation(
        doc,
        [
            r"$\mathcal{L}_{\mathrm{VAE}} = \mathbb{E}_{q_\phi(z|x,c)}\!\left[\|x - \hat{x}\|_2^2\right] + \lambda_{\mathrm{var}}\left(\hat{\sigma}_r - \sigma_r\right)^2$",
            r"$\quad +\; \beta\, D_{\mathrm{KL}}\!\left(q_\phi(z|x,c)\,\|\,\mathcal{N}(0, I)\right)$",
        ],
        "3.12",
        "eq_3_12_vae.png",
    )
    add_para(
        doc,
        "where x ∈ ℝ^{W×C} is a W = 48 bar multivariate IS window of standardized [log_ret, log_vol, log_spread, informed_flow, (optional) latent_alpha], c ∈ ℝ^{2} encodes local volatility and Markov regime state, λ_{var} = 0.15 matches return dispersion, and β = 0.02 prevents posterior collapse. Decoded windows are concatenated directly without overlap-add return averaging and paired with conditional volatility-modulated Student-t(df = 6.5) residual innovations matched to historical IS variance. As a non-parametric baseline, we pair TimeSeriesVAE with a symmetrized Politis–Romano Geometric Block Bootstrap [11] (mean block length L = 16 bars, 50% block-polarity reflection, and 22% residual jitter) that breaks verbatim IS replay while preserving fat tails and volatility clustering.",
    )
    add_para(
        doc,
        "Both generators synthesize K = 30 paths matching the IS horizon, checked via volatility, non-excess kurtosis, volatility clustering ACF_{k}(|r_{t}|), and Kolmogorov–Smirnov distance D_{KS} = sup_{x} |F_{hist}(x) − F_{gen}(x)|. All 72 core benchmark strategies on Synthetic L1 (52 overfit/noise vs. 20 Type C robust; plus 2 Regularized ML tracked separately) are screened by exact PASS/REJECT rules across four defense quadrants (experiments/run_rq4_ml_synthetic.py):",
    )
    add_bullet_list(
        doc,
        [
            ("D1 (Naive + Historical Only):", "PASS if SR_{IS}^{Naive} > 0.20; otherwise REJECT."),
            ("D2 (Naive + Generative Synthetic Paths):", "PASS if SR_{IS}^{Naive} > 0.20, median VAE Sharpe med(SR_{VAE}^{Naive}) > 0.45, VAE path survival rate mean(SR_{VAE}^{Naive} > 0.25) ≥ 0.65, and median Bootstrap Sharpe med(SR_{Boot}^{Naive}) > −0.25."),
            ("D3 (Full Fidelity + Historical Only):", "PASS if SR_{IS}^{Full} > 0.20; otherwise REJECT."),
            ("D4 (Full Fidelity + Generative Synthetic Paths):", "PASS if SR_{IS}^{Full} > 0.20, median VAE Sharpe med(SR_{VAE}^{Full}) > 0.45, VAE path survival rate mean(SR_{VAE}^{Full} > 0.00) ≥ 0.65, and median Bootstrap Sharpe med(SR_{Boot}^{Full}) > −0.25."),
        ],
    )
    add_para(
        doc,
        "Screening performance is evaluated via archetype-specific False Positive Rate (FPR), Type C True Positive Rate (TPR), Overfitting Reduction relative to D1, F1 Score, and Balanced Accuracy:",
    )
    add_numbered_equation(
        doc,
        [
            r"$\mathrm{F1} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}, \qquad \mathrm{BalAcc} = \frac{1}{2}\left(\mathrm{TPR} + (1 - \mathrm{FPR})\right)$",
            r"$\mathrm{Red}_{\%} = 100 \cdot \frac{\mathrm{FP}_{D1} - \mathrm{FP}_q}{\mathrm{FP}_{D1}}$",
        ],
        "3.13",
        "eq_3_13_defense.png",
    )

    add_section_heading(doc, "3.6 Evaluation Approach")
    add_para(
        doc,
        "All experiments follow four design controls: (i) fixed random seeding (GLOBAL_SEED = 42) for reproducible execution; (ii) chronological 50/50 IS/OOS partitioning applied prior to grid-mining, ML fitting, and VAE training; (iii) automated OOS-perturbation tests verifying causality numerically identical within 1e-10 tolerance across all 74 strategies; and (iv) dual evaluation on Synthetic L1 and four real market assets (SPY, QQQ, BTC-USD, ETH-USD) to test external validity.",
    )

    add_section_heading(doc, "3.7 Conclusion")
    add_para(
        doc,
        "This chapter specified the 74-strategy ground-truth suite, the four independent microstructure toggles, exact DSR/CSCV/CPCV estimators, Gated POPS_{v2} sub-scores, exact Shapley attribution, and the PyTorch TimeSeriesVAE and D1–D4 screening rules. Chapter 4 describes the software architecture and module design.",
    )


def build_chapter_4(doc: Document) -> None:
    """Chapter 4: System Design and Analysis."""
    add_chapter_heading(doc, "Chapter 4: System Design and Analysis", page_break=True)

    add_section_heading(doc, "4.1 System Architecture")
    add_para(
        doc,
        "The codebase is organized as a modular Python package inside overfitting-benchmark/ with six layers: src/data (synthetic L1 generator, real market loader, generative synthetic paths), src/strategies (unified base class, causal ML feature builder, and 74 strategies), src/engine (four fidelity models and event-driven simulator), src/platforms (unified adapters for 5 platforms), src/metrics (performance, exact overfitting statistics, and Gated POPS_{v2}), and experiments/ + plotting/ + app.py (experiment runners, 300-DPI plots, and the Streamlit workbench). Figure 4.1 shows the four-stage causal pipeline.",
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig0_system_architecture.png",
        "Figure 4.1: End-to-End Overfitting Benchmark System Architecture (4-Stage Causal Pipeline)",
        width_in=5.80,
    )

    add_para(
        doc,
        "A core design invariant is strict data partitioning via strip_internal_columns(df). Market DataFrames contain public OHLCV/L1 fields (open, high, low, close, mid, bid, ask, spread, spread_bps, bid_depth, ask_depth, volume, volatility, regime, latent_alpha) alongside simulator-internal microstructure state (informed_flow, toxicity_mult). BaseStrategy.generate_intents() strips internal columns automatically before subclass computation, preventing any rule or ML model from accessing hidden order-flow toxicity.",
    )

    add_section_heading(doc, "4.2 Data Pipeline and Feature Engineering Design")
    add_para(
        doc,
        "The Synthetic L1 generator (src/data/synthetic_lob.py) generates 2,400 hourly business-day bars (6 bars/day × 252 days = 1,512 bars/year, evenly divisible by S = 12 CSCV blocks of 200 bars). A three-state Markov chain transitions among Calm (Regime 0), Trending (Regime 1), and Turbulent/Illiquid (Regime 2) states, controlling GARCH volatility, spreads (base 4.5 bps, widening 2.3× in stress), top-of-book depth, and toxicity multipliers. Returns combine a slow AR(1) trend (φ = 0.968) and a weak observable factor latent_alpha (φ = 0.93, lagged by one bar with IC ≈ 0.055) over Student-t(df = 7) shocks.",
    )
    add_para(
        doc,
        "For external validation, src/data/market_data.py loads adjusted daily OHLCV series for SPY, QQQ, BTC-USD, and ETH-USD via yfinance, caches them locally in data_cache/, trims lengths to exact multiples of 12, and derives causal microstructure proxies (High-Low range and rolling volatility spreads, 1.5% ADV top-of-book depth, and three-state rolling volatility regimes). Because real datasets lack synthetic latent_alpha, the six TypeC_Latent strategies engage the causal long-horizon trend and risk-premium fallback described in Section 3.2. All ML features are computed in src/strategies/ml_features.py using backward-looking operations across six groups totaling 28 features (Table 4.1).",
    )

    feat_rows = [
        ["1. Multi-Horizon Lag Returns", "7", "ret_1, ret_2, ret_3, ret_5, ret_10, ret_20, ret_40", "Log returns log(C_{t} / C_{t−k}) capturing short- to medium-term momentum and reversal."],
        ["2. Rolling Vol and Ratios", "5", "vol_5, vol_20, vol_60, vol_ratio_5_20, vol_ratio_20_60", "Causal rolling standard deviation and short/long volatility expansion ratios."],
        ["3. Oscillators and Bands", "6", "rsi_7, rsi_14, macd_norm, macd_hist, bb_z_10, bb_z_20", "Wilder-style causal RSI, normalized MACD spread/histogram, Bollinger z-scores."],
        ["4. Moments and Geometry", "4", "skew_20, kurt_20, hl_range_norm, close_bar_pos", "Rolling 20-bar skewness/kurtosis, High-Low range ratio, close location value."],
        ["5. L1 Microstructure Z-Scores", "3", "spread_z_20, volume_z_20, depth_imbalance", "Causal spread/volume z-scores and L1 (bid_depth − ask_depth)/(bid + ask)."],
        ["6. Nonlinear Interactions", "3", "ret1_x_volratio, rsi14_x_bbz20, ret5_x_spreadz", "Cross-product interaction terms enabling high-capacity IS noise fitting."],
    ]
    add_styled_table(
        doc,
        caption="Table 4.1: 28 Strictly Causal Machine Learning Feature Groups (src/strategies/ml_features.py)",
        headers=["Feature Group", "Count", "Feature Identifiers", "Economic / Statistical Role"],
        rows=feat_rows,
        col_widths_in=[1.40, 0.45, 2.00, 2.15],
        font_size=8.6,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "4.3 Execution Engine and Platform Adapter Design")
    add_para(
        doc,
        "For fair platform comparison in RQ1, src/platforms/adapters.py defines an abstract BasePlatformAdapter with a single method run(df, intents, seed) -> SimulationResult. All five platforms consume identical precomputed causal StrategyIntents and return standardized per-bar returns, equity curves, realized positions, turnover, execution cost (bps), fill rate, and runtime. Figure 4.2 shows how a bar's order intent passes sequentially through the four fidelity toggles inside the event-driven simulator.",
    )

    add_figure(
        doc,
        FIGURES_DIR / "fig0_fidelity_pipeline.png",
        "Figure 4.2: Event-Driven Order Execution Step Showing Independent Toggles (L, F, A, M)",
        width_in=5.80,
    )

    add_para(
        doc,
        "BacktraderPlatformAdapter runs live backtrader.Cerebro instances with default zero-commission next-bar open execution via order_target_percent (capped at 92% exposure to avoid margin rejections on open gaps). BacktestingPyPlatformAdapter runs live backtesting.Backtest instances configured with 3 bps/side commission and the dataset's median quoted spread. Both external adapters initialize with $10,000,000 cash so integer unit sizing remains smooth on high-priced instruments such as BTC-USD.",
    )

    add_section_heading(doc, "4.4 Generative Model Architecture")
    add_para(
        doc,
        "TimeSeriesVAE (src/data/synthetic_paths.py) is sized for deterministic CPU training in under 30 seconds while learning cross-channel microstructure co-movement over 48-bar windows. Table 4.2 specifies its architecture.",
    )

    vae_rows = [
        ["Input Window", "(B, 48, C)", "Standardized [log_ret, log_vol, log_spread, informed_flow, (latent_alpha)]"],
        ["Conditioning Vector c", "(B, 2)", "Window mean normalized volatility and mean Markov regime state ∈ [0, 1]"],
        ["Encoder Conv Block", "Conv1d(C→24→32, k=3) + GELU", "Extracts local volatility bursts and bid-ask spread co-movement"],
        ["Encoder Recurrent", "GRU(32 → 40, 1 layer)", "Compresses temporal dynamics into final hidden state h_{last}"],
        ["Latent Bottleneck", "Linear(42 → 12) × 2", "Predicts Gaussian posterior (μ_{z}, log σ_{z}^{2}) via reparameterization"],
        ["Decoder Conditioning", "Linear(14 → 40) + Linear(14 → 24)", "Initializes decoder GRU hidden state h_{0} and positional phase ramp"],
        ["Decoder Recurrent + Head", "GRU(24 → 40) → Conv1d(40→24→C)", "Reconstructs 48-bar multivariate channel trajectories"],
        ["Post-Processing", "Direct concat + Student-t(6.5)", "Avoids overlap-add return blur; matches IS marginal vol and fat tails"],
    ]
    add_styled_table(
        doc,
        caption="Table 4.2: PyTorch TimeSeriesVAE Conditional 1D-CNN/GRU Architecture Specification",
        headers=["Component", "Shape / Layers", "Architectural Purpose"],
        rows=vae_rows,
        col_widths_in=[1.45, 1.85, 2.70],
        font_size=8.8,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_section_heading(doc, "4.5 Interactive Quant Audit Workbench Design")
    add_para(
        doc,
        "To support interactive strategy auditing and research inspection, we built a three-tab web workbench (app.py) using Streamlit and Plotly:",
    )
    add_bullet_list(
        doc,
        [
            ("Tab 1 — Live Fidelity Sandbox:", "Provides five one-click presets (Naive, MVSF A+F, Mid F+L, Full A+F+L+M, Extreme-Fee 150 bps), four independent (A, F, L, M) toggles, a 0–150 bps fee slider, side-by-side Target Overfit vs. Benchmark Robust comparators, Naive vs. Active Plotly equity curves with shaded OOS windows, and incremental Sharpe degradation waterfalls."),
            ("Tab 2 — Strategy Overfitting Auditor:", "Audits any strategy from the 74-strategy suite or a user-uploaded external returns .csv file, showing D1–D4 PASS/REJECT verdict cards with numeric trigger reasons, exact DSR, 924-split CSCV logit histograms, K = 30 PyTorch VAE and Block Bootstrap Sharpe violins, sample generated equity fans, and JSON Audit Certificate export."),
            ("Tab 3 — Research Benchmark Explorer:", "Displays interactive Plotly views of all RQ1–RQ4 results (dataset switcher for Gated POPS_{v2}, CPCV vs. WFV bars, Extreme-Fee POPS_{v1} vs. POPS_{v2} bars, Shapley bars, Pareto scatter, 2×2 Defense heatmap, Stylized Facts and Real-Market ML tables) plus a 2-column gallery of all 10 experimental figures."),
        ],
    )

    add_section_heading(doc, "4.6 Design Analysis")
    add_para(
        doc,
        "Four design choices drive runtime efficiency and measurement reliability. First, precomputing exact block sufficient statistics (∑ r and ∑ r^{2}) lowers 924-split CSCV time from ~250 ms to under 5 ms with zero approximation, and caching the 28-feature matrix once per synthetic path yields roughly a 6× speedup over the 60-path RQ4 sweep. Second, stripping internal toxicity columns enforces clean separation between strategy signals and simulator execution physics. Third, applying a multiplicative Type C gate in POPS_{v2} ensures monotonic defense against extreme-fee exploits: imposing 150 bps fees zeroes Type C preservation and drops the score below 15 regardless of bad-strategy rejection. Fourth, concatenating decoded VAE windows directly without overlap-add averaging avoids artificial lag-1 return autocorrelation that would distort both trend and contrarian scalping tests.",
    )

    add_section_heading(doc, "4.7 Conclusion")
    add_para(
        doc,
        "This chapter presented the software architecture, causal data and ML feature pipelines, unified platform adapter interface, lightweight PyTorch TimeSeriesVAE topology, and interactive Streamlit workbench. Chapter 5 documents the concrete implementation, runtime environment, and automated unit verification suite.",
    )
