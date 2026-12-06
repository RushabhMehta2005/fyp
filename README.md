# The Overfitting Benchmark

**Evaluating Backtest Overfitting Detection and Simulation Fidelity Across Trading Platforms**

> B.Tech Final Year Project — Department of Computer Engineering and Information Technology, **Veermata Jijabai Technological Institute (VJTI), Mumbai** (Academic Year 2026–27)

**Team:** Rushabh Mehta (`231070029`) · Mohnish Pathak (`231070031`) · Siddhesh Pandey (`231070039`) · Kartikay Pandey (`231080048`)  
**Project Guide:** Dr. Neha Singh

---

## Overview

`The Overfitting Benchmark` is a deterministic (`GLOBAL_SEED = 42`), strictly causal Python research framework that evaluates how effectively trading platforms, statistical overfitting detectors, and generative synthetic market paths separate genuine economic alpha from rule-based and machine learning (ML) overfitting.

### Key Research Contributions (RQ1–RQ4)

- **Controlled 74-Strategy Ground-Truth Suite (7 Categories):**
  - `Type A (20)` — Seeded random/noise strategies (expected OOS Sharpe ≈ 0)
  - `Type B-Rule (20)` — 15 IS grid-mined technical strategies (searched across 432 combos strictly on IS) + 5 passive limit-order scalpers
  - `Type B-ML (12)` — Deep Random Forests (3), Gradient Boosted Trees (3), 3-layer MLPs including PyTorch (3), and 3 **stealth low-turnover memorizing ML models** (12–16 bar min holding period)
  - `Type C (20)` + `Regularized ML (2)` — Fixed-parameter vol-targeted trend, slow momentum, latent-signal factor (with causal trend/risk-premium real-market fallback), and heavily L2-regularized honest ML baselines
- **RQ1 — 5-Platform Benchmark (`Synthetic L1`, `SPY`, `BTC-USD` across all 5 platforms; `QQQ`, `ETH-USD` across 3 internal tiers):** Benchmarks `Vectorized Naive`, `backtrader`, `backtesting.py`, `Mid-Fidelity (F+L)`, and `Full-Fidelity (A+F+L+M)` using anti-gaming **Gated POPS v2** (`32.03 → 89.83` on Synthetic L1; `60.62 → 91.58` on `SPY`; `53.15 → 84.11` on `QQQ`; `39.82 → 69.20` on `BTC-USD`; Extreme-Fee 150 bps drops from `74.35` additive v1 to `11.15`).
- **RQ2 — Exact Statistical Overfitting Detection:** Exact 924-split CSCV PBO (`Type B-Grid = 75.9%`, `0%` DSR pass vs. `Type C = 30.7%`, `85%` DSR pass), Bailey & López de Prado Deflated Sharpe Ratio (DSR), and Purged & Embargoed CPCV vs. 6-split Walk-Forward Validation (**`1.6×–4.6×`** lower OOS estimation std; **`2.9×`** across All-60).
- **RQ3 — Full $2^4 = 16$ Microstructure Ablation & Exact Shapley Attribution:** **Adverse Selection (`35.9%`; `48.0%` scalpers)** and **Fill Probability (`30.3%`; `35.5%` POPS gain)** drive two-thirds of Type B overfitting reduction. On Gated POPS v2 vs. complexity, `A+F+M` peaks the Pareto frontier (`91.65`; Full-Fidelity ranks 6th of 16 at `89.83`), while **`A+F`** leads 2-module Type B reduction (`79.9%`, `0.000` PBO, `86.9%` Type C OOS retention).
- **RQ4 — PyTorch `TimeSeriesVAE` & 2×2 Defense Matrix (Synthetic L1 + Real SPY/BTC-USD ML Validation):**
  - `TimeSeriesVAE` trains in `20s` CPU (`KS = 0.028`, `kurt = 5.65`, `ACF1 = 0.050`); Block Bootstrap achieves `KS = 0.039`.
  - Stealth low-turnover ML holds `+7.39` Full IS before collapsing to `-0.94` OOS (corroborated on `SPY` `+2.47 → +0.25` and `BTC-USD` `+3.68 → -0.03`; Regularized ML holds `+0.94` SPY and `+0.57` BTC).
  - `D2` (Synthetic Only): `64.4%` reduction & `0%` Stealth ML FPR, but misses `40%` scalpers & `87%` grid rules.
  - `D3` (Full Fidelity Only): stops scalpers & grid rules, but misses `100%` of Stealth Low-Turnover ML.
  - **`D4` (Combined Defense):** **`0.0%` FPR across all bad archetypes**, `100.0%` reduction, peak **F1 (`0.788`)**, and **Balanced Accuracy (`0.825`)** at an explicit **`65%` Type C recall** trade-off.

---

## Repository Structure

```text
.
├── app.py                         # Interactive Streamlit + Plotly Quant Audit Workbench (3 tabs)
├── config.py                      # Global seeds, experiment & simulator configurations
├── requirements.txt               # Exact Python dependencies
├── src/
│   ├── data/                      # Synthetic L1 LOB, yfinance real data, PyTorch TimeSeriesVAE & Block Bootstrap
│   ├── strategies/                # Unified base, 28 causal ML features, Type A / B-Rule / B-ML / C / Reg-ML
│   ├── engine/                    # Event-driven simulator & (A, F, L, M) microstructure fidelity models
│   ├── metrics/                   # Performance, exact CSCV/CPCV/WFV/DSR, and Gated POPS v2
│   └── platforms/                 # Unified adapters (Naive, backtrader, backtesting.py, Mid/Full Fidelity)
├── experiments/                   # RQ1, RQ2, RQ3, RQ4 runners + master run_all.py
├── plotting/                      # 300-DPI publication figures (fig1–fig10) & architecture diagrams (fig0)
├── scripts/                       # PPTX deck builder, VJTI DOCX report builder, WeasyPrint Viva Guide & QA scripts
├── tests/                         # 12 automated pytest unit tests (including 1e-10 causality checks)
└── outputs/
    ├── tables/                    # All RQ1–RQ4 quantitative CSV & JSON tables
    ├── figures/                   # 12 publication-grade 300-DPI PNG figures
    └── deliverables/              # FYP_Presentation.pptx (16+5), FYP_Project_Report.docx, Viva Study Guide PDFs
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all 12 automated unit & zero-lookahead verification tests
pytest tests/test_core.py -v

# 2. Run the full RQ1–RQ4 benchmark suite and regenerate all tables & figures
python experiments/run_all.py

# 3. Launch the Interactive Quant Audit Workbench
streamlit run app.py

# 4. Regenerate Presentation, VJTI Report & Viva Study Guide PDFs
python plotting/generate_diagrams.py
python scripts/build_ppt.py && python scripts/qa_preview_pptx.py
python scripts/build_report.py && python scripts/qa_check_docx.py
python scripts/build_study_guide.py
```

---

## Deliverables Included
- **Viva Presentation (16 Main + 5 Backup Slides):** `outputs/deliverables/FYP_Presentation.pptx` (plus archived 23-slide technical deck `FYP_Presentation_Detailed_Archive.pptx`)
- **VJTI Final Year Project Report (DOCX):** `outputs/deliverables/FYP_Project_Report.docx`
- **Master Viva Study Guide & 4 Teammate Role Packs (PDF):** `outputs/deliverables/Viva_Master_Study_Guide_and_Script.pdf` & `outputs/deliverables/role_packs/`
- **12 Publication-Grade 300-DPI Figures & Complete CSV/JSON Tables:** `outputs/figures/` & `outputs/tables/`
