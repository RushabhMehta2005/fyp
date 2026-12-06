"""Section 6 (40-Question Master Viva Q&A Bank across Categories A-F) & Section 7 (1-Page Cheat Sheet)."""

from __future__ import annotations

from typing import Any


def get_master_qa_categories(m: dict[str, Any]) -> list[dict[str, Any]]:
    """Return 6 themed Q&A categories totaling exactly 40 exhaustive examiner questions."""
    return [
        # =====================================================================
        # CATEGORY A — Big Picture, Motivation & Practical Value (6 Qs)
        # =====================================================================
        {
            "code": "Category A",
            "title": "Big Picture, Motivation & Practical Value (6 Questions)",
            "items": [
                (
                    "Q1. Why benchmark trading simulators instead of building one profitable trading strategy?",
                    "If you build one profitable strategy, an examiner can always ask whether it just got lucky on one historical window. Benchmarking the simulators themselves solves the upstream engineering root cause: it measures how easily popular platforms let fake strategies slip through. Our framework gives any quantitative desk an objective testbench to audit its backtester and validation pipeline before deploying live capital.",
                ),
                (
                    "Q2. What is the real-world industry use case for this project?",
                    "In institutional quant funds, researchers submit dozens of candidate alpha models every week, and risk committees need an automated pre-deployment gate. Our Streamlit Quant Audit Workbench (app.py) operationalizes that exact CI/CD workflow: a researcher uploads a strategy's return CSV, runs D1–D4 screening alongside exact DSR, 924-split CSCV, and 30-path PyTorch VAE stress tests, and exports a timestamped JSON Audit Certificate.",
                ),
                (
                    "Q3. Why did you design exactly 74 strategies instead of testing 5 or 500?",
                    "A controlled benchmark needs enough strategies per archetype for stable combinatorial statistics (CSCV over S = 12 blocks requires N ≥ 12–20 for clean rank resolution) while still running end-to-end on standard CPU hardware in under 4 minutes. Our 74 strategies give balanced ground truth: 20 Type A Random, 20 Type B-Rule (15 Grid + 5 Scalpers), 12 Type B-ML (3 each across RF, GBT, MLP, Low-Turn), 20 Type C Robust, and 2 Regularized ML baselines.",
                ),
                (
                    "Q4. How was the engineering work divided among the four team members?",
                    "Mohnish Pathak led the literature synthesis, Type A/Type B rule-based baseline taxonomy, and problem narrative. Kartikay Pandey engineered the 4-toggle LOB execution models, live backtrader and backtesting.py adapters, real-market yfinance proxies, and RQ1 cross-asset runs. Siddhesh Pandey built the exact statistical detectors (DSR, 924-split CSCV, Purged CPCV vs. WFV), Gated POPS v2 validation, and RQ3 16-config Shapley/Pareto analysis. Rushabh Mehta architected the end-to-end pipeline, 12-test causality suite, ML & PyTorch TimeSeriesVAE 2×2 Defense Matrix (RQ4), and Streamlit workbench.",
                ),
                (
                    "Q5. Why didn't you just run everything inside backtrader or QuantConnect?",
                    "Running everything inside one fixed library cannot answer our core research questions: backtrader's default broker lacks independent toggleable adverse selection, asymmetric queue fill probability, stochastic latency, and square-root impact, while cloud platforms like QuantConnect or commercial HFTS do not expose local deterministic APIs for 16-config factorial sweeps. Instead, we wrapped live backtrader and backtesting.py via unified adapters and benchmarked them directly against our configurable 4-toggle LOB engine.",
                ),
                (
                    "Q6. What makes this B.Tech Final Year Project novel compared to existing literature?",
                    "Prior papers study individual pieces in isolation: Bailey & López de Prado [1], [2] built DSR and CSCV; Lalor & Swishchuk [7] studied adverse selection; Sun & Lyuu [6] tested GAN synthetic paths; Arian et al. [9] compared CPCV vs. WFV. No prior benchmark unifies all four inside a 74-strategy ground-truth suite to compare 5 real/custom platforms head-to-head, compute exact 16-coalition Shapley values for LOB modules, introduce anti-gaming Gated POPS v2, and prove the 2×2 orthogonality between LOB fidelity and generative synthetic paths against stealth low-turnover ML.",
                ),
            ],
        },
        # =====================================================================
        # CATEGORY B — Data, Ground Truth & Lookahead Prevention (7 Qs)
        # =====================================================================
        {
            "code": "Category B",
            "title": "Data, Ground Truth & Lookahead Prevention (7 Questions)",
            "items": [
                (
                    "Q7. Why use both a Synthetic L1 generator and real yfinance market datasets?",
                    "Synthetic L1 gives us exact ground truth (known hidden order-flow toxicity, exact L1 spread/depth, controlled weak latent alpha with IC ≈ 0.055) so we can compute exact FPR, TPR, F1, and Shapley values without confounding macro shocks. Adding four real assets across equities (SPY, QQQ) and crypto (BTC-USD, ETH-USD) proves our findings aren't an artifact of synthetic equations — Gated POPS v2 jumps from "
                    f"{m['spy_naive']:.1f} to {m['spy_full']:.1f} on SPY and {m['btc_naive']:.1f} to {m['btc_full']:.1f} on BTC-USD.",
                ),
                (
                    "Q8. How do you guarantee strategies cannot peek at hidden order-flow toxicity?",
                    "Our Market DataFrame carries public L1/OHLCV observables alongside simulator-internal columns (informed_flow and toxicity_mult). BaseStrategy.generate_intents() automatically executes strip_internal_columns(df) before invoking any subclass strategy or ML feature builder, and Unit Test #1 (test_internal_columns_stripped) enforces this invariant automatically on every run.",
                ),
                (
                    "Q9. How do the 6 TypeC_Latent strategies run on real SPY, QQQ, BTC, and ETH where latent_alpha doesn't exist?",
                    "Good catch — on Synthetic L1 (has_latent_alpha = True), those 6 strategies blend smoothed latent_alpha with a slow dual-EMA trend. On real market tickers where no synthetic latent factor exists, src/strategies/type_c_robust.py switches cleanly to a causal long-horizon risk-premium and slow-trend fallback: clip(0.45 + 0.55 · tanh(1.2 · (close − EMA_trend) / (close · vol · √(0.4 · trend_span))), −0.5, 1.0), scaled to 12% target volatility with the same 0.10 rebalance deadband.",
                ),
                (
                    "Q10. Why is Type C's OOS Sharpe (+2.63) higher than its IS Sharpe (+1.16) on Synthetic L1 — isn't that suspicious?",
                    "We verified this carefully: it is a genuine stochastic regime effect, not lookahead bias. Our Synthetic L1 generator drives volatility and drift with a 3-state Markov chain (Calm, Trending, Turbulent), and on GLOBAL_SEED = 42 the second 1,200-bar OOS half happened to spend more bars in the Trending state where slow trend followers naturally thrive. Our automated OOS-scrambling unit test confirms Type C signals depend strictly on data ≤ t within 1e-10 tolerance.",
                ),
                (
                    "Q11. How does your 1e-10 lookahead unit test work, and what real bug did it catch?",
                    "Our adversarial perturbation tests (Tests #2 and #9) multiply every OOS price bar by random log-normal shocks (σ = 0.30), inflate OOS volatility 2.5×, and rerun feature extraction, ML fitting, and signal generation — asserting that every IS prediction and past intent stays numerically identical within 1e-10 tolerance. During development, this exact test failed on RegML_Ridge_01 because continuous predictions were normalized by float(np.median(vol)) computed across the full DataFrame; replacing it with strictly causal per-bar vol[t] * 0.5 fixed the leak immediately.",
                ),
                (
                    "Q12. Why use daily yfinance OHLCV with causal proxies instead of paid Level-3 LOBSTER feeds?",
                    "Institutional nanosecond L3 feeds like NASDAQ ITCH or LOBSTER require commercial academic licenses outside an undergraduate project budget and generate terabytes of messages. By pairing a parametric intraday hourly Synthetic L1 LOB generator (2,400 bars, 1,512 bars/yr) with daily yfinance equities and crypto enriched with strictly causal High-Low spread, depth, and volatility-regime proxies, the full benchmark stays 100% open, free, and reproducible on any laptop CPU.",
                ),
                (
                    "Q13. Why did ETH-USD score only 22.8–26.2 on Gated POPS v2 compared to SPY's 91.6?",
                    "Because Gated POPS v2 honestly reflects weak underlying Type C OOS alpha rather than faking a high score. ETH-USD's chronological OOS window fell across post-2022 crypto drawdown and choppy sideways regimes where slow trend-following Type C achieved only +0.15 Naive OOS Sharpe (+0.08 Mid, +0.04 Full). Even so, Full-Fidelity still cut Platform PBO by 90% on ETH-USD (0.312 → 0.032) and raised IS–OOS Spearman ρ from +0.356 to +0.772.",
                ),
            ],
        },
        # =====================================================================
        # CATEGORY C — Microstructure Frictions, Platforms & Gated POPS v2 (8 Qs)
        # =====================================================================
        {
            "code": "Category C",
            "title": "Microstructure Frictions, Platforms & Gated POPS v2 (8 Questions)",
            "items": [
                (
                    "Q14. Explain Adverse Selection (Toggle A) in plain English.",
                    "When you post a passive limit order to buy at the bid, you are offering a free option to everyone in the market. Informed traders who know price is about to drop rush to sell into your bid, while if price is about to jump, nobody sells to you. So passive orders disproportionately fill right before adverse price moves — turning apparent spread capture into systematic pick-off losses, as formalized by Glosten–Milgrom [21], Kyle [22], and Lalor & Swishchuk [7].",
                ),
                (
                    "Q15. Why is Queue & Fill Probability (Toggle F) asymmetric — 25% favorable vs. 92% adverse?",
                    "In a price-time priority limit order book (Cont, Kukanov & Stoikov [20]), if price moves immediately in your favor, your resting quote sits behind existing queue depth and rarely gets filled (~25% base probability decaying exponentially with order-to-depth ratio). Conversely, when informed directional flow sweeps through the price level against you, the entire queue clears (~92% fill probability) — guaranteeing you get filled on losing trades while missing winners.",
                ),
                (
                    "Q16. Why did default backtrader score only 41.0 while backtesting.py scored 84.4?",
                    f"This highlights how dangerously misleading framework defaults can be. Default backtrader executes next-bar open orders with 0 bps commission and zero spread unless manually overridden, leaving Type B IS Sharpe inflated at {m['bt_b_is']:+.2f} and Platform PBO at {m['bt_pbo']:.1f}%. Configuring backtesting.py with realistic 3 bps/side commission plus median quoted spread immediately penalizes high-turnover overfit rules, jumping Gated POPS v2 to {m['btpy_pops']:.2f} and cutting PBO to {m['btpy_pbo']:.1f}%.",
                ),
                (
                    "Q17. Why did additive POPS v1 fail the 150 bps extreme-fee test, and how does the multiplicative gate fix it?",
                    f"Under additive POPS v1 (35% B + 20% A + 25% C + 20% ρ), a broken simulator charging 150 bps/side fees kills every strategy indiscriminately — earning 100% Type A & B rejection and still collecting {m['ext_v1']:.2f}/100 despite destroying Type C to {m['ext_c_oos']:+.2f} OOS Sharpe (S_C = 0%). Multiplying by g_C = 0.15 + 0.85 · clip(S_C, 0, 1)^0.75 drops the gate to 0.15 when S_C = 0, slashing Degenerate Extreme-Fee to {m['ext_v2']:.2f}/100 while Full-Fidelity holds {m['full_pops']:.2f}/100.",
                ),
                (
                    "Q18. Why did A+F+M (91.65) outscore Full-Fidelity A+F+L+M (89.83) in RQ3?",
                    f"Full-Fidelity ranks 1st among the 5 benchmarked platforms in RQ1 and achieves 100% Type B reduction, 0.000 PBO, and the highest cross-strategy Spearman ρ ({m['full_rho']:+.3f}). In the 16-config RQ3 sweep, adding Latency (L) on top of A+F+M slightly trims Type C OOS retention from {m['afm_c_ret']:.1f}% down to {m['full_c_ret']:.1f}%, reducing the composite score by 1.82 points ({m['afm_pops']:.2f} vs. {m['full_pops']:.2f}, 6th of 16).",
                ),
                (
                    "Q19. Clarify the exact difference between the Pareto frontier and your A+F 2-module MVSF recommendation.",
                    f"On the 2-objective Gated POPS v2 vs. Complexity Pareto frontier (Table 6.7 Pareto = Yes), the six non-dominated configs are None (32.0), L (73.6), F (89.1), F+M ({m['fm_pops']:.1f}), F+L+M (90.8), and A+F+M ({m['afm_pops']:.1f}). Separately, among 2-module configs, A+F achieves the highest actual Type B overfitting reduction ({m['af_red']:.1f}% vs. {m['fm_red']:.1f}% for F+M) and drives Platform PBO to 0.000 while retaining {m['af_c_ret']:.1f}% of Type C OOS Sharpe. Reporting both lets engineers pick F+M/A+F+M for peak composite score or A+F for maximum 2-module overfitting filtering.",
                ),
                (
                    "Q20. Why compute exact Shapley values instead of simply toggling A, F, L, M one at a time?",
                    "Execution modules have strong nonlinear interaction effects — for instance, Fill Probability and Adverse Selection overlap heavily on passive limit scalpers. One-at-a-time solo drops do not sum to the full-fidelity drop and overcount shared effects. Evaluating all 2^4 = 16 coalitions lets us compute exact cooperative-game Shapley values [13] that satisfy the efficiency axiom (∑ φ_i = v(Full) − v(None) to <1e-10), cleanly attributing "
                    f"{m['shap_a_b']:.1f}% to A, {m['shap_f_b']:.1f}% to F, {m['shap_l_b']:.1f}% to L, and {m['shap_m_b']:.1f}% to M.",
                ),
                (
                    "Q21. Does the 0.5 bps base exchange commission distort single-module ablation attributions?",
                    "In our simulator, a realistic 0.5 bps/side base exchange commission activates whenever at least one toggle in {A, F, L, M} is enabled (0.0 bps only on None). This creates a small shared floor across all four single-module configurations, which enters the exact Shapley coalition differences symmetrically across A, F, L, and M without biasing their relative ranking.",
                ),
            ],
        },
        # =====================================================================
        # CATEGORY D — Statistical Overfitting Detectors (6 Qs)
        # =====================================================================
        {
            "code": "Category D",
            "title": "Statistical Overfitting Detectors (6 Questions)",
            "items": [
                (
                    "Q22. Explain Sharpe Ratio vs. Probabilistic Sharpe Ratio (PSR) vs. Deflated Sharpe Ratio (DSR) simply.",
                    "Raw Sharpe is a point estimate of return-per-unit-risk with no confidence interval. PSR asks: given finite sample length T, skewness, and fat tails, what is the probability the true Sharpe exceeds a fixed threshold (like 0)? DSR [2] raises that threshold from 0 to SR_0 — the expected lucky maximum Sharpe from searching N trials (e.g. N = 432 grid combos) — so data-mined winners get rejected (0% DSR pass on Type B-Grid) while fixed Type C rules pass (85% pass).",
                ),
                (
                    "Q23. How does your CSCV engine evaluate all 924 combinations in under 5 milliseconds?",
                    "Instead of slicing and recalculating Sharpe ratios across raw 2,400-bar arrays 924 times, we exploit sufficient statistics: the mean and standard deviation of any 6-block union depend solely on each block's return sum (∑r) and squared-return sum (∑r²). Precomputing those two 12×N matrices once lets vectorized NumPy evaluate all C(12, 6) = 924 splits exactly in <5 ms with zero approximation.",
                ),
                (
                    "Q24. Why does Purged & Embargoed CPCV outperform standard 6-split Walk-Forward Validation?",
                    f"Rolling Walk-Forward only evaluates 6 sequential historical windows, so a single choppy test window creates huge estimation noise — in Table 6.4, WFV even mis-ranked Type B-Grid PBO (33.3%) below Type C (50.0%). Purged CPCV evaluates all 924 combinatorial paths while purging 5 bars before and embargoing 5 bars after every test boundary, cutting OOS Sharpe standard deviation by {m['cpcv_ratio_c']:.1f}× (Type C) up to {m['cpcv_ratio_bg']:.1f}× (Type B-Grid) and {m['cpcv_ratio_all']:.1f}× across the All-60 universe.",
                ),
                (
                    "Q25. Why did passive limit scalpers partially fool CSCV under Naive simulation?",
                    f"CSCV detects instability across time blocks — strategies that win in 6 blocks and fail in the other 6. Under a frictionless Naive simulator, passive limit scalpers collect fake half-spread mechanically in every single one of the 12 blocks, pulling Type B (All) PBO down to {m['pbo_b_all']:.1f}% compared to {m['pbo_b_grid']:.1f}% for Type B (Grid-Mined). This directly proves why statistical detectors must be combined with realistic LOB simulation.",
                ),
                (
                    "Q26. Why do small N = 3 ML families (like RF or GBT alone) sometimes show low CSCV PBO (0.01–0.06)?",
                    "CSCV ranks strategies strictly relative to the peers inside the submitted return matrix. If you pass only 3 identically overfit Random Forests into CSCV, whichever one overfits slightly less than the other two can rank 1st in-sample AND 1st out-of-sample — even though all three lose money OOS! Running CSCV on broader pools (N ≥ 12) or pairing it with absolute OOS/synthetic hurdles resolves this small-N rank-compression artifact.",
                ),
                (
                    "Q27. Why is All-60 Mean DSR (0.397) slightly different from the simple average of the three 20-strategy subgroup means (0.417)?",
                    f"Great eye for detail — the unweighted average of Type A ({m['dsr_a']:.3f}), Type B (0.130), and Type C ({m['dsr_c']:.3f}) is 0.417, while the pooled All-60 Mean DSR is {m['dsr_all60']:.3f}. That happens because the pooled 60-strategy evaluation computes the multiple-testing hurdle SR_0 using the cross-sectional Sharpe variance across all 60 strategies combined rather than each subgroup's narrower internal variance.",
                ),
            ],
        },
        # =====================================================================
        # CATEGORY E — ML Overfitting, PyTorch VAE & 2x2 Defense Matrix (7 Qs)
        # =====================================================================
        {
            "code": "Category E",
            "title": "ML Overfitting, PyTorch VAE & 2×2 Defense Matrix (7 Questions)",
            "items": [
                (
                    "Q28. Why do high-turnover ML models collapse under Full-Fidelity while low-turnover ML models slip past?",
                    f"Our 9 high-turnover ML models (RF, GBT, MLP) predict 1-bar forward returns and flip positions constantly (turnover 0.68–0.83/bar), so LOB spread, latency, and adverse selection crush them in-sample (Full IS = −3.17 to −5.25). Our 3 stealth Low-Turnover ML models train on 10–15 bar horizons with a 12–16 bar minimum holding period, slashing turnover to {m['lt_turn']:.3f}/bar. They barely pay transaction friction, holding {m['lt_fis']:+.2f} Full IS before crashing to {m['lt_foos']:+.2f} OOS.",
                ),
                (
                    "Q29. What are the exact PASS / REJECT thresholds used for D1, D2, D3, and D4?",
                    "From experiments/run_rq4_ml_synthetic.py: D1 passes iff Naive IS SR > 0.20; D3 passes iff Full-Fidelity IS SR > 0.20. D2 and D4 require BOTH the historical hurdle (> 0.20) AND our generative synthetic survival gate: median VAE Sharpe > 0.45, at least 65% of the 30 VAE paths above threshold (> 0.25 under Naive / > 0.00 under Full-Fidelity), and Politis–Romano Block Bootstrap median Sharpe > −0.25.",
                ),
                (
                    "Q30. Why does Combined Defense D4 drop Type C recall (TPR) from 85% down to 65%?",
                    f"Enforcing Full-Fidelity LOB costs plus multi-path synthetic survival naturally filters out the bottom 35% of weaker genuine Type C strategies whose net risk-adjusted return sits near the margin. That is an intentional, transparent precision-recall trade-off: D4 reaches 100% precision (0.0% FPR across all 52 bad strategies, F1 = {m['d4_f1']:.3f}, Balanced Accuracy = {m['d4_bal']:.3f}) while still retaining the strongest {m['d4_tpr']:.0f}% of Type C and 100% of Regularized ML.",
                ),
                (
                    "Q31. Why did you choose a PyTorch 1D-CNN/GRU TimeSeriesVAE instead of a GAN or Diffusion model?",
                    f"Financial GANs are notoriously prone to mode collapse and fragile convergence on 1,200-bar samples, while Diffusion transformers require GPU clusters for fast sampling. Our lightweight Conditional 1D-CNN + GRU VAE trains deterministically on CPU in just {m['vae_sec']:.2f} seconds (45 epochs), conditions directly on local volatility and Markov regime state, and achieves a tight two-sample KS distance of {m['vae_ks']:.3f}.",
                ),
                (
                    "Q32. How do you prove your VAE generates realistic financial paths rather than Gaussian noise?",
                    f"Table 6.8 and Figure 6.9 (BACKUP E) verify four classic stylized facts against Historical IS (vol = {m['hist_vol']:.2f} bps, kurt = {m['hist_kurt']:.2f}, ACF1 = {m['hist_acf1']:.3f}). Our PyTorch VAE matches exact volatility ({m['hist_vol']:.2f} bps), reproduces heavy leptokurtic fat tails (kurt = {m['vae_kurt']:.2f} vs. 3.0 Gaussian), maintains positive volatility clustering (ACF1 = {m['vae_acf1']:.3f}), and achieves KS = {m['vae_ks']:.3f} — using direct 48-bar window concatenation with Student-t(6.5) residual innovations to avoid overlap-add blur.",
                ),
                (
                    "Q33. Why is Type C's median Sharpe only +0.22 on Block Bootstrap versus +1.64 on TimeSeriesVAE?",
                    f"To stop memorizing ML models from replaying verbatim historical IS feature segments, our symmetrized Politis–Romano Block Bootstrap applies 50% random block-polarity reflection (flipping signs of randomly selected 16-bar blocks) plus 22% jitter. While that preserves marginal fat tails (kurt = {m['boot_kurt']:.2f}, KS = {m['boot_ks']:.3f}), flipping block signs breaks long-horizon directional trend persistence, lowering Type C trend Sharpe to {m['c_boot']:+.2f} while still keeping it well above Low-Turn ML ({m['lt_boot']:+.2f}).",
                ),
                (
                    "Q34. Did you validate the 2×2 Defense Matrix on real market data, or only Synthetic L1?",
                    f"We are completely transparent about this boundary: the full 60-path generative D1–D4 matrix ran on Synthetic L1 where ground truth is exact. However, Table 6.11 validates the underlying stealth low-turnover ML collapse — the exact mechanism creating D3's blind spot — directly on real SPY ({m['spy_lt_fis']:+.2f} Full IS → {m['spy_lt_foos']:+.2f} OOS) and BTC-USD ({m['btc_lt_fis']:+.2f} Full IS → {m['btc_lt_foos']:+.2f} OOS, {m['btc_lt_pbo']:.0f}% PBO), while Regularized ML preserves {m['spy_reg_foos']:+.2f} on SPY and {m['btc_reg_foos']:+.2f} on BTC-USD.",
                ),
            ],
        },
        # =====================================================================
        # CATEGORY F — Tough Methodology Critiques & Honest Defense (6 Qs)
        # =====================================================================
        {
            "code": "Category F",
            "title": "Tough Methodology Critiques & Honest Defense (6 Questions)",
            "items": [
                (
                    "Q35. Isn't Toggle A's toxic-flow correlation (ρ = 0.68 / 0.62) calibrated into your generator rather than measured from live equity order books?",
                    "Yes — we state explicitly in Section 6.5 and Section 7.3 that Toggle A's correlation (ρ = 0.68 synthetic, ρ = 0.62 real proxy) is a controlled-experiment calibration, not an empirical measurement of live exchange order-flow predictability. Just like a wind-tunnel test calibrates wind speed to stress-test aircraft wings, calibrating toxic flow lets us isolate and compare how simulators behave under adverse selection; validating against live L3 LOBSTER feeds is our top future-work item.",
                ),
                (
                    "Q36. Doesn't Type C have an unfair advantage because 6 of its 20 strategies use the synthetic generator's latent_alpha?",
                    "That is intentional by construction on Synthetic L1 — in a ground-truth 'metal detector' benchmark, genuine strategies MUST have a weak real economic signal (IC ≈ 0.055) so we can verify simulators don't destroy real alpha. Crucially, 14 of the 20 Type C strategies never touch latent_alpha at all (pure slow trend and momentum), and on all four real datasets (SPY, QQQ, BTC, ETH) where latent_alpha does not exist, all 20 Type C strategies run purely on public OHLCV and still clearly outperform Type B OOS.",
                ),
                (
                    "Q37. All your tables come from a single seed (seed = 42) with no confidence intervals — how robust are your conclusions?",
                    "We acknowledge single-seed determinism (seed = 42) and small N = 3 ML subgroups transparently as a limitation in Section 6.5 and Section 7.3. We chose deterministic seeding so every table, plot, and unit test is 100% reproducible on CPU in 3.4 minutes. Importantly, our core conclusions hold across five completely independent market realizations (Synthetic L1, SPY, QQQ, BTC-USD, ETH-USD) and 924 combinatorial CSCV/CPCV splits, giving strong directional confidence ahead of multi-seed Monte Carlo extensions.",
                ),
                (
                    "Q38. Why do Full-Fidelity Sharpes reach −7 to −12 for scalpers and high-turnover ML? Can a real strategy have −12 Sharpe?",
                    "Mathematically, hourly Synthetic L1 sampling annualizes per-bar return-to-volatility by √1512 ≈ 38.9. A strategy turning over 0.50–0.85 notional per bar while paying 6–12 bps in adverse selection and latency loses ~5 bps per bar deterministically against 34.7 bps bar volatility — producing a large negative ratio. In live trading a risk desk would hit stop-loss limits long before compounding infinitely downward, so the −7 to −12 Sharpe cleanly signals structural unviability.",
                ),
                (
                    "Q39. Why did Mid-Fidelity slightly edge out Full-Fidelity on BTC-USD (69.35 vs. 69.20) and ETH-USD (26.21 vs. 22.76)?",
                    f"Because Gated POPS v2 explicitly rewards preserving genuine Type C OOS Sharpe alongside blocking bad rules. On daily crypto bars where spreads are wide (~13–15 bps) and Type C OOS trend returns are modest, adding Adverse Selection and Market Impact on top of F+L trims Type C OOS Sharpe slightly more than Mid-Fidelity — giving Mid-Fidelity a tiny composite edge on BTC ({m['btc_mid']:.2f} vs. {m['btc_full']:.2f}) and ETH ({m['eth_mid']:.2f} vs. {m['eth_full']:.2f}), even though Full-Fidelity still achieves lower PBO and higher Spearman ρ.",
                ),
                (
                    "Q40. If you had 6 more months to extend this project, what would you build next?",
                    "Three high-impact extensions: first, integrate tick-by-tick Level-3 LOBSTER equity or Binance WebSocket order-book streams to validate our A+F MVSF finding under exact FIFO queue matching; second, run multi-seed Monte Carlo confidence intervals and multi-asset portfolio cross-impact sweeps on a distributed Ray cluster; and third, extend the full 2×2 Defense Matrix with conditional denoising diffusion generators directly onto real intraday multi-asset datasets and a 6-month live paper-trading audit.",
                ),
            ],
        },
    ]


def get_cheat_sheet(m: dict[str, Any]) -> dict[str, Any]:
    """Return Section 7 ultra-scannable 1-Page Printable Desk Cheat Sheet data."""
    return {
        "headline_grid": [
            (
                "RQ1 — Platforms",
                [
                    f"Synth L1 POPS v2: Naive {m['naive_pops']:.1f} (PBO {m['naive_pbo']:.1f}%, ρ {m['naive_rho']:+.2f}) → backtrader {m['bt_pops']:.1f} → backtesting.py {m['btpy_pops']:.1f} → Mid {m['mid_pops']:.1f} → Full {m['full_pops']:.1f} (1st of 5, PBO 0.0%, ρ {m['full_rho']:+.2f})",
                    f"Real Markets: SPY {m['spy_naive']:.1f}→{m['spy_full']:.1f} | QQQ {m['qqq_naive']:.1f}→{m['qqq_full']:.1f} | BTC {m['btc_naive']:.1f}→{m['btc_full']:.1f} (Mid {m['btc_mid']:.1f}) | ETH {m['eth_naive']:.1f}→{m['eth_full']:.1f} (Mid {m['eth_mid']:.1f})",
                ],
            ),
            (
                "RQ2 — Stats & POPS v2",
                [
                    f"924-Split CSCV PBO: B-Grid {m['pbo_b_grid']:.1f}% (0% DSR) vs. Type C {m['pbo_c']:.1f}% ({m['dsr_c_pass']:.0f}% DSR); All-60 Mean DSR = {m['dsr_all60']:.3f}",
                    f"Purged CPCV vs. 6-split WFV std drop: {m['cpcv_ratio_c']:.1f}× (Type C) to {m['cpcv_ratio_bg']:.1f}× (B-Grid), {m['cpcv_ratio_all']:.1f}× All-60",
                    f"150 bps Extreme-Fee Anti-Gaming: POPS v1 {m['ext_v1']:.2f} → Gated POPS v2 {m['ext_v2']:.2f} (Type C OOS {m['ext_c_oos']:+.2f})",
                ],
            ),
            (
                "RQ3 — Shapley & MVSF",
                [
                    f"16-Config Shapley Type B Drop: A {m['shap_a_b']:.1f}% ({m['shap_a_sc']:.1f}% scalpers), F {m['shap_f_b']:.1f}% ({m['shap_f_pops']:.1f}% POPS), L {m['shap_l_b']:.1f}%, M {m['shap_m_b']:.1f}%",
                    f"Pareto Frontier Peak: A+F+M ({m['afm_pops']:.2f}); Best 2-Module Filter: A+F ({m['af_red']:.1f}% red., 0.000 PBO, {m['af_c_ret']:.1f}% C ret.); Full ranks 6th of 16 ({m['full_pops']:.2f})",
                    "Equity Collapse (fig6): TypeB_Grid_04 peaks 1.20× Naive → 0.45× under +L/+F/+M/+A",
                ],
            ),
            (
                "RQ4 — ML & 2×2 Defense",
                [
                    f"Stealth Low-Turn ML ({m['lt_turn']:.3f} turn, 12–16 bar hold): Synth {m['lt_fis']:+.2f}→{m['lt_foos']:+.2f} (VAE {m['lt_vae']:+.2f}); SPY {m['spy_lt_fis']:+.2f}→{m['spy_lt_foos']:+.2f}; BTC {m['btc_lt_fis']:+.2f}→{m['btc_lt_foos']:+.2f} ({m['btc_lt_pbo']:.0f}% PBO); Reg-ML SPY {m['spy_reg_foos']:+.2f}, BTC {m['btc_reg_foos']:+.2f}",
                    f"Generators (IS-only, K=30): PyTorch VAE ({m['vae_sec']:.0f}s CPU, kurt {m['vae_kurt']:.2f}, KS {m['vae_ks']:.3f}) | Block Boot (kurt {m['boot_kurt']:.2f}, KS {m['boot_ks']:.3f}, Type C {m['c_boot']:+.2f})",
                    f"2×2 Matrix (Synth L1): D2 {m['d2_red']:.1f}% red. (misses {m['d2_scalp']:.0f}% scalp, {m['d2_grid']:.0f}% grid) | D3 misses 100% Lo-T ML | D4 0% FPR, F1 {m['d4_f1']:.3f}, BalAcc {m['d4_bal']:.3f}, {m['d4_tpr']:.0f}% Type C TPR",
                ],
            ),
        ],
        "demo_clicks": [
            "1. Pre-warmed at http://localhost:8501 — Alt+Tab from Slide 14.",
            "2. Tab 1 (0:00–0:45): Naive (None) → MVSF (A+F) [Type B drops <5 ms] → Extreme-Fee (150 bps) [both crash -> 11.15].",
            "3. Tab 2 (0:45–1:40): Pick Type B-ML (Low-Turn) → point at D3=PASS vs. D4=REJECT → show VAE violin → click Download JSON Audit Certificate.",
            "4. Tab 3 (1:40–2:00): Flash interactive Pareto hover + 2×2 Defense Heatmap → Alt+Tab back to Slide 15.",
        ],
        "backup_jumps": [
            ("17 + Enter", "BACKUP A — DSR (SR_0, skewness/kurtosis), 924-split CSCV PBO & Purged CPCV formulas"),
            ("18 + Enter", "BACKUP B — Event-Driven (L→F→A→M) Pipeline & Gated POPS v2 multiplicative gate formula"),
            ("19 + Enter", "BACKUP C — Full 5-Platform RQ1 Table & 150 bps Extreme-Fee RQ2 Table"),
            ("20 + Enter", "BACKUP D — All 16 (A, F, L, M) Factorial Ablation Configs Ranked"),
            ("21 + Enter", "BACKUP E — PyTorch TimeSeriesVAE & Block Bootstrap Stylized Facts (Kurtosis, ACF, KS)"),
        ],
        "golden_rules": [
            "1. Stay Calm & Breathe: Pause 1 second before answering — composed answers always sound more authoritative.",
            "2. Lead With Plain English: Give the 1-sentence intuition FIRST, then back it up with the exact metric from our CSVs.",
            "3. Never Fabricate or Overclaim: Cite only our 22 verified references (zero unverified surveys or external bank reports); Harvey et al. = 'at least 316 factors'; SPY Reg-ML = +0.94.",
            "4. Own Trade-Offs & Limits Openly: Proactively acknowledge D4's 65% Type C TPR trade-off, single seed 42, daily yfinance proxies, and Synthetic L1 D1–D4 scope.",
            "5. Pass Cleanly as a Team: Give a 1-line high-level answer, then pass smoothly to the teammate who owns that module or jump to Slides 17–21.",
        ],
    }
