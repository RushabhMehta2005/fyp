"""The Overfitting Benchmark — Institutional Quant Audit Workbench (Streamlit + Plotly).

Interactive viva demonstration suite covering:
  - Tab 1: Live Fidelity Sandbox (Real-time A/F/L/M microstructure toggles & presets)
  - Tab 2: Strategy Overfitting Auditor (74-strategy suite + custom CSV + PyTorch VAE/Bootstrap)
  - Tab 3: Research Benchmark Explorer (RQ1–RQ4 interactive results & 10 publication figures)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR, GLOBAL_SEED, SIM_CFG, TABLES_DIR, SimulatorConfig
from src.data.market_data import load_real_market_data
from src.data.synthetic_lob import generate_synthetic_lob
from src.data.synthetic_paths import BlockBootstrapGenerator, TimeSeriesVAE
from src.engine.fidelity_models import FidelityFlags
from src.engine.simulator import SimulationResult, run_event_driven_simulation
from src.metrics.overfitting import compute_cscv_pbo, deflated_sharpe_ratio
from src.metrics.performance import (
    annualized_sharpe,
    compute_performance_summary,
    max_drawdown,
    per_bar_sharpe,
)
from src.strategies.base import BaseStrategy, StrategyIntents
from src.strategies.ml_features import build_causal_ml_features
from src.strategies.type_a_random import build_type_a_strategies
from src.strategies.type_b_ml import OverfitMLStrategy, build_type_b_ml_strategies
from src.strategies.type_b_overfit import build_type_b_strategies
from src.strategies.type_c_robust import build_type_c_strategies

# ---------------------------------------------------------------------------
# Palette & Page Config
# ---------------------------------------------------------------------------

NAVY = "#1B365D"
DEEP_NAVY = "#0F253E"
TEAL = "#008080"
CORAL = "#E05A47"
AMBER = "#D9822B"
SLATE = "#5C6F84"
LIGHT_BG = "#F8FAFC"
BORDER_COLOR = "#E2E8F0"

st.set_page_config(
    page_title="The Overfitting Benchmark — Quant Audit Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        .masthead {
            background: linear-gradient(120deg, #0F253E 0%, #1B365D 62%, #1E4E68 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 10px;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 37, 62, 0.14);
        }
        .masthead h1 {
            margin: 0;
            font-size: 1.58rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: #FFFFFF;
        }
        .masthead p {
            margin: 0.35rem 0 0.7rem 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .pill {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F1F5F9;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.85rem 1.0rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.42rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-delta-good {
            display: inline-block;
            margin-top: 0.28rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #0F766E;
            background: #CCFBF1;
            padding: 0.1rem 0.45rem;
            border-radius: 4px;
        }
        .kpi-delta-bad {
            display: inline-block;
            margin-top: 0.28rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #B91C1C;
            background: #FEE2E2;
            padding: 0.1rem 0.45rem;
            border-radius: 4px;
        }
        .kpi-delta-neutral {
            display: inline-block;
            margin-top: 0.28rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #475569;
            background: #F1F5F9;
            padding: 0.1rem 0.45rem;
            border-radius: 4px;
        }
        .alert-collapse {
            background: #FEF2F2;
            border-left: 4px solid #DC2626;
            border-radius: 6px;
            padding: 0.7rem 1rem;
            color: #991B1B;
            font-size: 0.88rem;
            font-weight: 600;
        }
        .alert-survive {
            background: #F0FDFA;
            border-left: 4px solid #0D9488;
            border-radius: 6px;
            padding: 0.7rem 1rem;
            color: #115E59;
            font-size: 0.88rem;
            font-weight: 600;
        }
        .alert-warn {
            background: #FFFBEB;
            border-left: 4px solid #D97706;
            border-radius: 6px;
            padding: 0.7rem 1rem;
            color: #92400E;
            font-size: 0.88rem;
            font-weight: 600;
        }
        .verdict-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.85rem 0.95rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .verdict-title {
            font-size: 0.82rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.35rem;
        }
        .badge-pass {
            display: inline-block;
            background: #0D9488;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.78rem;
            padding: 0.18rem 0.6rem;
            border-radius: 5px;
            letter-spacing: 0.04em;
        }
        .badge-reject {
            display: inline-block;
            background: #DC2626;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.78rem;
            padding: 0.18rem 0.6rem;
            border-radius: 5px;
            letter-spacing: 0.04em;
        }
        .verdict-reason {
            margin-top: 0.4rem;
            font-size: 0.78rem;
            color: #475569;
            line-height: 1.35;
        }
        .section-hdr {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1B365D;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.3rem;
            margin-top: 0.8rem;
            margin-bottom: 0.75rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.94rem;
            padding: 0.55rem 1.05rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plotly_layout(title: str = "", height: int = 420, hovermode: str = "x unified") -> dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(size=14, color=DEEP_NAVY, family="Inter, DejaVu Sans, sans-serif")),
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,1)",
        plot_bgcolor="rgba(255,255,255,1)",
        font=dict(family="Inter, DejaVu Sans, sans-serif", size=12, color="#1E293B"),
        margin=dict(l=52, r=24, t=48, b=46),
        hovermode=hovermode,
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )


# ---------------------------------------------------------------------------
# Cached Data, Strategy, Precomputed Tables & Generative Path Loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_dataset(dataset_name: str) -> pd.DataFrame:
    """Load Synthetic L1 or cached real market ticker DataFrame."""
    if dataset_name == "Synthetic L1":
        return generate_synthetic_lob()
    return load_real_market_data(dataset_name)


@st.cache_resource(show_spinner="Building 74-strategy benchmark suite...")
def load_strategy_suite(
    dataset_name: str,
) -> tuple[list[BaseStrategy], dict[str, StrategyIntents], dict[str, BaseStrategy], int, int]:
    """Build all 74 strategies (Type A, B-Rule, B-ML, Type C, Reg-ML) and causal intents once."""
    df = load_dataset(dataset_name)
    is_end = int(len(df) * float(df.attrs.get("is_fraction", 0.50)))
    bpy = int(df.attrs.get("bars_per_year", 1512))

    strats_a = build_type_a_strategies(n_strategies=20, seed=GLOBAL_SEED)
    strats_b_rule, _ = build_type_b_strategies(df=df, is_end=is_end, bars_per_year=bpy)
    strats_b_ml, strats_reg_ml = build_type_b_ml_strategies(df=df, is_end=is_end, seed=GLOBAL_SEED)
    strats_c = build_type_c_strategies()

    all_strats = [*strats_a, *strats_b_rule, *strats_b_ml, *strats_c, *strats_reg_ml]
    feats_28 = build_causal_ml_features(df).to_numpy(dtype=np.float64)
    intents_map: dict[str, StrategyIntents] = {}
    for s in all_strats:
        if isinstance(s, OverfitMLStrategy):
            intents_map[s.name] = s.compute_intents_from_features(feats_28)
        else:
            intents_map[s.name] = s.generate_intents(df)

    strat_by_name = {s.name: s for s in all_strats}
    return all_strats, intents_map, strat_by_name, is_end, bpy


@st.cache_data(show_spinner=False)
def load_precomputed_tables() -> dict[str, Any]:
    """Load all precomputed RQ1–RQ4 tables and logits from outputs/tables/."""
    tables: dict[str, Any] = {}

    csv_specs = {
        "rq1_leaderboard": ("rq1_platform_leaderboard.csv", True),
        "rq1_all_leaderboards": ("rq1_real_vs_synthetic_leaderboard.csv", True),
        "rq1_syn_archetypes": ("rq1_synthetic_archetype_summary.csv", True),
        "rq2_arch_metrics": ("rq2_archetype_overfitting_metrics.csv", True),
        "rq2_cpcv_wfv": ("rq2_cpcv_vs_wfv.csv", True),
        "rq2_pops_val": ("rq2_pops_validation.csv", True),
        "rq3_ablation": ("rq3_ablation_16_configs.csv", False),
        "rq3_shapley": ("rq3_shapley_importance.csv", False),
        "rq3_pareto": ("rq3_pareto_frontier.csv", False),
        "rq4_stylized": ("rq4_stylized_facts.csv", True),
        "rq4_ml_breakdown": ("rq4_ml_archetype_breakdown.csv", True),
        "rq4_defense_matrix": ("rq4_defense_matrix_2x2.csv", True),
        "rq4_real_ml": ("rq4_real_market_ml_validation.csv", True),
        "rq4_per_strategy": ("rq4_per_strategy_defense.csv", True),
    }
    for key, (fname, default_na) in csv_specs.items():
        path = TABLES_DIR / fname
        if path.exists():
            tables[key] = pd.read_csv(path, keep_default_na=default_na)
        else:
            tables[key] = pd.DataFrame()

    logits_path = TABLES_DIR / "rq2_cscv_logits.json"
    if logits_path.exists():
        with open(logits_path, "r", encoding="utf-8") as f:
            tables["rq2_logits"] = json.load(f)
    else:
        tables["rq2_logits"] = {}

    return tables


@st.cache_resource(show_spinner="Initializing PyTorch TimeSeriesVAE & Block Bootstrap (K=30 paths)...")
def load_synthetic_path_bundle() -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[np.ndarray], list[np.ndarray]]:
    """Train PyTorch TimeSeriesVAE once on Synthetic L1 IS and cache K=30 VAE + K=30 Bootstrap paths."""
    df = load_dataset("Synthetic L1")
    is_end = int(len(df) * float(df.attrs.get("is_fraction", 0.50)))
    df_is = df.iloc[:is_end].copy()
    df_is.attrs = dict(df.attrs)

    vae = TimeSeriesVAE(
        window_len=48,
        stride=2,
        latent_dim=12,
        hidden_dim=40,
        epochs=45,
        batch_size=64,
        lr=0.004,
        beta_kl=0.02,
        seed=GLOBAL_SEED,
    ).fit(df_is)

    vae_paths = vae.generate_paths(df_is, n_paths=30, path_length=is_end, seed=GLOBAL_SEED + 700)
    boot_paths = BlockBootstrapGenerator(mean_block_len=16, seed=GLOBAL_SEED + 900).generate_paths(
        df_is, n_paths=30, path_length=is_end
    )

    vae_feats = [build_causal_ml_features(p).to_numpy(dtype=np.float64) for p in vae_paths]
    boot_feats = [build_causal_ml_features(p).to_numpy(dtype=np.float64) for p in boot_paths]
    return vae_paths, boot_paths, vae_feats, boot_feats


def _strategy_category_label(strat: BaseStrategy) -> str:
    if strat.archetype == "Type A":
        return "Type A (Random)"
    if strat.archetype == "Type B":
        return "Type B-Scalpers" if strat.subtype == "microstructure_scalper" else "Type B-Grid"
    if strat.archetype == "Type B-ML":
        return {
            "ml_rf": "Type B-ML (RF)",
            "ml_gbt": "Type B-ML (GBT)",
            "ml_mlp": "Type B-ML (MLP)",
            "ml_low_turnover": "Type B-ML (Low-Turn)",
        }.get(strat.subtype, "Type B-ML")
    if strat.archetype == "Reg-ML":
        return "Regularized ML"
    return "Type C (Robust)"


def _render_kpi_card(label: str, value: str, delta_text: str, delta_kind: str = "neutral") -> None:
    cls = {
        "good": "kpi-delta-good",
        "bad": "kpi-delta-bad",
        "neutral": "kpi-delta-neutral",
    }.get(delta_kind, "kpi-delta-neutral")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="{cls}">{delta_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_verdict_card(title: str, passed: bool, reason: str) -> None:
    badge = '<span class="badge-pass">PASS</span>' if passed else '<span class="badge-reject">REJECT</span>'
    st.markdown(
        f"""
        <div class="verdict-card">
            <div class="verdict-title">{title}</div>
            <div>{badge}</div>
            <div class="verdict-reason">{reason}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# TAB 1: LIVE FIDELITY SANDBOX
# ---------------------------------------------------------------------------


def _apply_preset(a: bool, f: bool, l_flag: bool, m: bool, fee: float) -> None:
    st.session_state["sb_a"] = a
    st.session_state["sb_f"] = f
    st.session_state["sb_l"] = l_flag
    st.session_state["sb_m"] = m
    st.session_state["sb_fee"] = fee


def render_tab1_sandbox() -> None:
    # Initialize session state defaults for live checkboxes & fee slider
    defaults = {"sb_a": True, "sb_f": True, "sb_l": True, "sb_m": True, "sb_fee": 0.5}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.markdown('<div class="section-hdr">Microstructure Fidelity Controls & Quick Presets</div>', unsafe_allow_html=True)

    # Preset buttons row
    p_cols = st.columns(5)
    with p_cols[0]:
        st.button(
            "Naive (None)",
            width="stretch",
            on_click=_apply_preset,
            args=(False, False, False, False, 0.0),
        )
    with p_cols[1]:
        st.button(
            "MVSF Recommended (A+F)",
            width="stretch",
            on_click=_apply_preset,
            args=(True, True, False, False, 0.5),
        )
    with p_cols[2]:
        st.button(
            "Mid-Fidelity (F+L)",
            width="stretch",
            on_click=_apply_preset,
            args=(False, True, True, False, 0.5),
        )
    with p_cols[3]:
        st.button(
            "Full-Fidelity (A+F+L+M)",
            type="primary",
            width="stretch",
            on_click=_apply_preset,
            args=(True, True, True, True, 0.5),
        )
    with p_cols[4]:
        st.button(
            "Extreme-Fee (150 bps)",
            width="stretch",
            on_click=_apply_preset,
            args=(True, True, True, True, 150.0),
        )

    ctrl_left, ctrl_right = st.columns([1.05, 2.35], gap="large")

    with ctrl_left:
        st.markdown("#### Market & Strategy Selection")
        dataset_name = st.selectbox(
            "Market Dataset",
            options=["Synthetic L1", "SPY", "QQQ", "BTC-USD", "ETH-USD"],
            index=0,
            key="sb_dataset",
        )
        all_strats, intents_map, strat_by_name, is_end, bpy = load_strategy_suite(dataset_name)
        df = load_dataset(dataset_name)

        bad_strats = [s for s in all_strats if s.archetype in ("Type B", "Type B-ML", "Type A")]
        good_strats = [s for s in all_strats if s.archetype in ("Type C", "Reg-ML")]

        bad_labels = {f"[{_strategy_category_label(s)}] {s.name}": s.name for s in bad_strats}
        good_labels = {f"[{_strategy_category_label(s)}] {s.name}": s.name for s in good_strats}

        bad_keys = list(bad_labels.keys())
        good_keys = list(good_labels.keys())
        default_bad_idx = next((i for i, k in enumerate(bad_keys) if "TypeB_Grid_04" in k), 0)
        default_good_idx = next((i for i, k in enumerate(good_keys) if "TypeC_Latent_02" in k), 0)

        target_choice = st.selectbox("Target Overfit / Noise Strategy", options=bad_keys, index=default_bad_idx)
        bench_choice = st.selectbox("Benchmark Robust Strategy", options=good_keys, index=default_good_idx)

        target_strat = strat_by_name[bad_labels[target_choice]]
        bench_strat = strat_by_name[good_labels[bench_choice]]

        st.markdown("#### Independent Fidelity Toggles")
        t_a = st.checkbox("Adverse Selection (A) — Toxic Order Flow", key="sb_a")
        t_f = st.checkbox("Fill Probability (F) — Queue & Spread Crossing", key="sb_f")
        t_l = st.checkbox("Latency Injection (L) — Log-Normal Delay", key="sb_l")
        t_m = st.checkbox("Market Impact (M) — Sqrt Temp + Perm", key="sb_m")
        fee_bps = st.slider(
            "Commission / Exchange Fee (bps per side)",
            min_value=0.0,
            max_value=150.0,
            step=0.5,
            key="sb_fee",
            help="Slide up to 150 bps to demonstrate how extreme fees destroy genuine Type C alpha (captured by Gated POPS v2).",
        )

    active_flags = FidelityFlags(
        adverse_selection=t_a,
        fill_probability=t_f,
        latency_injection=t_l,
        market_impact=t_m,
    )
    naive_flags = FidelityFlags(False, False, False, False)
    active_cfg = SimulatorConfig(
        initial_capital=SIM_CFG.initial_capital,
        commission_bps=float(fee_bps),
        adverse_selection_kappa=SIM_CFG.adverse_selection_kappa,
        passive_toxic_penalty_bps=SIM_CFG.passive_toxic_penalty_bps,
        queue_position_alpha=SIM_CFG.queue_position_alpha,
        favorable_fill_prob_base=SIM_CFG.favorable_fill_prob_base,
        adverse_fill_prob_base=SIM_CFG.adverse_fill_prob_base,
        latency_lognorm_mu=SIM_CFG.latency_lognorm_mu,
        latency_lognorm_sigma=SIM_CFG.latency_lognorm_sigma,
        latency_max_bars=SIM_CFG.latency_max_bars,
        temp_impact_eta=SIM_CFG.temp_impact_eta,
        perm_impact_gamma=SIM_CFG.perm_impact_gamma,
        participation_scale=SIM_CFG.participation_scale,
    )
    # Apply explicit fee even when all 4 toggles are off if user moved slider > 0
    def _run_sim(strat: BaseStrategy, flags: FidelityFlags, cfg: SimulatorConfig) -> SimulationResult:
        res = run_event_driven_simulation(
            df=df,
            intents=intents_map[strat.name],
            flags=flags,
            cfg=cfg,
            seed=GLOBAL_SEED + abs(hash(strat.name)) % 500,
            platform_name=flags.label,
        )
        if flags.n_enabled == 0 and cfg.commission_bps > 0.0:
            extra_cost = res.turnover * (cfg.commission_bps / 10_000.0)
            adj_ret = res.returns - extra_cost
            adj_eq = np.cumprod(1.0 + np.clip(adj_ret, -0.95, 5.0))
            return SimulationResult(
                returns=adj_ret,
                equity_curve=adj_eq,
                positions=res.positions,
                turnover=res.turnover,
                total_cost_bps=float(cfg.commission_bps),
                fill_rate=res.fill_rate,
                runtime_ms=res.runtime_ms,
                platform_name=f"Fee({cfg.commission_bps:.1f}bps)",
            )
        return res

    res_t_naive = _run_sim(target_strat, naive_flags, SIM_CFG)
    res_t_active = _run_sim(target_strat, active_flags, active_cfg)
    res_b_naive = _run_sim(bench_strat, naive_flags, SIM_CFG)
    res_b_active = _run_sim(bench_strat, active_flags, active_cfg)

    p_t_naive = compute_performance_summary(res_t_naive, is_end=is_end, bars_per_year=bpy)
    p_t_active = compute_performance_summary(res_t_active, is_end=is_end, bars_per_year=bpy)
    p_b_naive = compute_performance_summary(res_b_naive, is_end=is_end, bars_per_year=bpy)
    p_b_active = compute_performance_summary(res_b_active, is_end=is_end, bars_per_year=bpy)

    with ctrl_right:
        cfg_tag = f"{active_flags.label} | Fee={fee_bps:.1f} bps"
        st.markdown(f"#### Live Comparison — Active Engine: `{cfg_tag}`")

        # Live Collapse Alert / Survival Banner
        t_drop = p_t_naive["is_sharpe"] - p_t_active["is_sharpe"]
        b_pres = (
            100.0 * p_b_active["oos_sharpe"] / max(p_b_naive["oos_sharpe"], 0.1)
            if p_b_naive["oos_sharpe"] > 0.1
            else 0.0
        )
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if p_t_active["is_sharpe"] < 0.25 and p_t_naive["is_sharpe"] > 0.75:
                st.markdown(
                    f'<div class="alert-collapse">OVERFITTING ILLUSION EXPOSED ({target_strat.name}): '
                    f'IS Sharpe collapsed {p_t_naive["is_sharpe"]:+.2f} → {p_t_active["is_sharpe"]:+.2f} '
                    f'(Δ = {-t_drop:+.2f}).</div>',
                    unsafe_allow_html=True,
                )
            elif target_strat.subtype == "ml_low_turnover" and p_t_active["is_sharpe"] > 1.0:
                st.markdown(
                    f'<div class="alert-warn">LOW-TURNOVER ML EVASION ({target_strat.name}): '
                    f'IS Sharpe remains {p_t_active["is_sharpe"]:+.2f} despite {active_flags.label}, '
                    f'yet OOS collapses to {p_t_active["oos_sharpe"]:+.2f}! Run Tab 2 VAE Stress Test.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="alert-warn">TARGET STATUS ({target_strat.name}): '
                    f'IS Sharpe = {p_t_active["is_sharpe"]:+.2f} | OOS = {p_t_active["oos_sharpe"]:+.2f} '
                    f'(Gap = {p_t_active["sharpe_gap"]:+.2f}).</div>',
                    unsafe_allow_html=True,
                )
        with b_col2:
            if p_b_active["oos_sharpe"] > 0.35:
                st.markdown(
                    f'<div class="alert-survive">ROBUST SIGNAL SURVIVED ({bench_strat.name}): '
                    f'OOS Sharpe = {p_b_active["oos_sharpe"]:+.2f} ({b_pres:.0f}% of Naive OOS preserved; '
                    f'Turnover = {p_b_active["mean_turnover"]:.3f}).</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="alert-collapse">SIGNAL DESTROYED ({bench_strat.name}): '
                    f'Excessive friction crushed robust OOS Sharpe to {p_b_active["oos_sharpe"]:+.2f} '
                    f'(Gated POPS v2 heavily penalizes this regime).</div>',
                    unsafe_allow_html=True,
                )

        st.write("")
        # KPI Strip (5 metrics × 2 rows: Target vs Benchmark)
        st.caption(f"**Target Strategy:** `{target_strat.name}` ({_strategy_category_label(target_strat)})")
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            d_is = p_t_active["is_sharpe"] - p_t_naive["is_sharpe"]
            _render_kpi_card("IS Sharpe", f"{p_t_active['is_sharpe']:+.2f}", f"vs Naive {p_t_naive['is_sharpe']:+.2f} ({d_is:+.2f})", "bad" if d_is < -0.5 else "neutral")
        with k2:
            d_oos = p_t_active["oos_sharpe"] - p_t_naive["oos_sharpe"]
            _render_kpi_card("OOS Sharpe", f"{p_t_active['oos_sharpe']:+.2f}", f"vs Naive {p_t_naive['oos_sharpe']:+.2f} ({d_oos:+.2f})", "bad" if p_t_active["oos_sharpe"] < 0.0 else "neutral")
        with k3:
            _render_kpi_card("IS–OOS Gap", f"{p_t_active['sharpe_gap']:+.2f}", f"Naive Gap {p_t_naive['sharpe_gap']:+.2f}", "bad" if p_t_active["sharpe_gap"] > 1.0 else "neutral")
        with k4:
            _render_kpi_card("Max Drawdown", f"{p_t_active['full_max_dd']*100:.1f}%", f"Naive DD {p_t_naive['full_max_dd']*100:.1f}%", "bad" if p_t_active["full_max_dd"] > 0.25 else "neutral")
        with k5:
            _render_kpi_card("Mean Turnover", f"{p_t_active['mean_turnover']:.3f}", f"Avg Cost {p_t_active['avg_cost_bps']:.1f} bps", "neutral")

        st.write("")
        st.caption(f"**Benchmark Robust Strategy:** `{bench_strat.name}` ({_strategy_category_label(bench_strat)})")
        r1, r2, r3, r4, r5 = st.columns(5)
        with r1:
            d_bis = p_b_active["is_sharpe"] - p_b_naive["is_sharpe"]
            _render_kpi_card("IS Sharpe", f"{p_b_active['is_sharpe']:+.2f}", f"vs Naive {p_b_naive['is_sharpe']:+.2f} ({d_bis:+.2f})", "good" if p_b_active["is_sharpe"] > 0.25 else "bad")
        with r2:
            d_boos = p_b_active["oos_sharpe"] - p_b_naive["oos_sharpe"]
            _render_kpi_card("OOS Sharpe", f"{p_b_active['oos_sharpe']:+.2f}", f"vs Naive {p_b_naive['oos_sharpe']:+.2f} ({d_boos:+.2f})", "good" if p_b_active["oos_sharpe"] > 0.35 else "bad")
        with r3:
            _render_kpi_card("IS–OOS Gap", f"{p_b_active['sharpe_gap']:+.2f}", f"Retention {p_b_active['retention_ratio']:.2f}x", "good" if p_b_active["oos_sharpe"] > 0.35 else "bad")
        with r4:
            _render_kpi_card("Max Drawdown", f"{p_b_active['full_max_dd']*100:.1f}%", f"Naive DD {p_b_naive['full_max_dd']*100:.1f}%", "good" if p_b_active["full_max_dd"] < 0.20 else "bad")
        with r5:
            _render_kpi_card("Mean Turnover", f"{p_b_active['mean_turnover']:.3f}", f"Avg Cost {p_b_active['avg_cost_bps']:.1f} bps", "good")

    st.write("")
    # Interactive Cumulative Equity Curves (Naive dashed vs Active solid)
    x_idx = df.index
    split_x = x_idx[is_end]

    fig_eq = go.Figure()
    fig_eq.add_vrect(
        x0=split_x,
        x1=x_idx[-1],
        fillcolor="rgba(226, 232, 240, 0.38)",
        layer="below",
        line_width=0,
        annotation_text="Out-of-Sample (OOS)",
        annotation_position="top right",
        annotation_font=dict(size=11, color=SLATE),
    )
    fig_eq.add_vline(x=split_x, line_width=1.5, line_dash="dash", line_color="#475569")
    fig_eq.add_hline(y=1.0, line_width=1.0, line_dash="dot", line_color="#94A3B8")

    fig_eq.add_trace(
        go.Scatter(
            x=x_idx,
            y=res_t_naive.equity_curve,
            name=f"{target_strat.name} — Naive",
            line=dict(color=CORAL, width=1.8, dash="dash"),
            opacity=0.80,
        )
    )
    fig_eq.add_trace(
        go.Scatter(
            x=x_idx,
            y=res_t_active.equity_curve,
            name=f"{target_strat.name} — {active_flags.label}",
            line=dict(color="#B91C1C", width=2.6),
        )
    )
    fig_eq.add_trace(
        go.Scatter(
            x=x_idx,
            y=res_b_naive.equity_curve,
            name=f"{bench_strat.name} — Naive",
            line=dict(color=TEAL, width=1.8, dash="dash"),
            opacity=0.80,
        )
    )
    fig_eq.add_trace(
        go.Scatter(
            x=x_idx,
            y=res_b_active.equity_curve,
            name=f"{bench_strat.name} — {active_flags.label}",
            line=dict(color=NAVY, width=2.6),
        )
    )
    fig_eq.update_layout(
        **_plotly_layout(
            title=f"Cumulative Equity Curves ({dataset_name}): Naive Baseline (Dashed) vs. Active Fidelity `{cfg_tag}` (Solid)",
            height=430,
        ),
        xaxis_title="Market Timestamp",
        yaxis_title="Cumulative Equity (Initial = 1.0)",
    )
    st.plotly_chart(fig_eq, width="stretch")

    # Live Degradation Waterfall / Toggle Attribution
    st.markdown('<div class="section-hdr">Incremental Fidelity Degradation Waterfall (IS Sharpe)</div>', unsafe_allow_html=True)

    ordered_active: list[tuple[str, FidelityFlags]] = [("Naive (None)", naive_flags)]
    running = dict(adverse_selection=False, fill_probability=False, latency_injection=False, market_impact=False)
    toggle_seq = [
        ("L", "latency_injection", t_l),
        ("F", "fill_probability", t_f),
        ("M", "market_impact", t_m),
        ("A", "adverse_selection", t_a),
    ]
    for code, field, enabled in toggle_seq:
        if enabled:
            running[field] = True
            ordered_active.append((f"+{code}", FidelityFlags(**running)))

    wf_t_vals: list[float] = []
    wf_b_vals: list[float] = []
    wf_labels: list[str] = []
    for lbl, fl in ordered_active:
        rt = _run_sim(target_strat, fl, active_cfg if fl.n_enabled > 0 else SIM_CFG)
        rb = _run_sim(bench_strat, fl, active_cfg if fl.n_enabled > 0 else SIM_CFG)
        wf_labels.append(lbl)
        wf_t_vals.append(annualized_sharpe(rt.returns[:is_end], bpy))
        wf_b_vals.append(annualized_sharpe(rb.returns[:is_end], bpy))

    # Build waterfall deltas
    def _to_wf_deltas(vals: list[float]) -> tuple[list[str], list[float]]:
        measures = ["absolute"] + ["relative"] * (len(vals) - 1) + ["total"]
        ys = [vals[0]] + [vals[i] - vals[i - 1] for i in range(1, len(vals))] + [0.0]
        return measures, ys

    w_col1, w_col2 = st.columns(2)
    with w_col1:
        measures_t, ys_t = _to_wf_deltas(wf_t_vals)
        fig_wft = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=measures_t,
                x=[*wf_labels, "Final Active"],
                y=ys_t,
                text=[f"{v:+.2f}" for v in [*wf_t_vals[:1], *ys_t[1:-1], wf_t_vals[-1]]],
                textposition="outside",
                increasing=dict(marker=dict(color=TEAL)),
                decreasing=dict(marker=dict(color=CORAL)),
                totals=dict(marker=dict(color=NAVY)),
                connector=dict(line=dict(color="#CBD5E1")),
            )
        )
        fig_wft.update_layout(
            **_plotly_layout(f"Target Degradation: {target_strat.name} (IS Sharpe)", height=360, hovermode="closest"),
            yaxis_title="Annualized IS Sharpe",
        )
        st.plotly_chart(fig_wft, width="stretch")

    with w_col2:
        measures_b, ys_b = _to_wf_deltas(wf_b_vals)
        fig_wfb = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=measures_b,
                x=[*wf_labels, "Final Active"],
                y=ys_b,
                text=[f"{v:+.2f}" for v in [*wf_b_vals[:1], *ys_b[1:-1], wf_b_vals[-1]]],
                textposition="outside",
                increasing=dict(marker=dict(color=TEAL)),
                decreasing=dict(marker=dict(color=AMBER)),
                totals=dict(marker=dict(color=TEAL)),
                connector=dict(line=dict(color="#CBD5E1")),
            )
        )
        fig_wfb.update_layout(
            **_plotly_layout(f"Benchmark Resilience: {bench_strat.name} (IS Sharpe)", height=360, hovermode="closest"),
            yaxis_title="Annualized IS Sharpe",
        )
        st.plotly_chart(fig_wfb, width="stretch")


# ---------------------------------------------------------------------------
# TAB 2: STRATEGY OVERFITTING AUDITOR (ML + PYTORCH VAE STRESS TEST)
# ---------------------------------------------------------------------------


def _evaluate_single_strategy_on_synthetic(
    strat: BaseStrategy,
    paths: list[pd.DataFrame],
    feats_list: list[np.ndarray],
    flags: FidelityFlags,
    bpy: int,
    seed_offset: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run one strategy across K=30 cached paths, returning Sharpes and equity curves."""
    sharpes = np.zeros(len(paths), dtype=np.float64)
    eqs: list[np.ndarray] = []
    for p_idx, (p_df, f28) in enumerate(zip(paths, feats_list)):
        if isinstance(strat, OverfitMLStrategy):
            intents = strat.compute_intents_from_features(f28)
        else:
            intents = strat.generate_intents(p_df)
        res = run_event_driven_simulation(
            p_df, intents, flags=flags, seed=GLOBAL_SEED + seed_offset + p_idx, platform_name=flags.label
        )
        sharpes[p_idx] = annualized_sharpe(res.returns, bpy)
        eqs.append(res.equity_curve)
    return sharpes, eqs


def render_tab2_auditor(tables: dict[str, Any]) -> None:
    st.markdown('<div class="section-hdr">Institutional Strategy Overfitting Auditor</div>', unsafe_allow_html=True)

    mode = st.radio(
        "Audit Input Mode",
        options=["Benchmark 74-Strategy Suite (Synthetic L1)", "Upload Custom Strategy Returns (.csv)"],
        horizontal=True,
    )

    if mode == "Upload Custom Strategy Returns (.csv)":
        _render_custom_csv_auditor()
        return

    all_strats, intents_map, strat_by_name, is_end, bpy = load_strategy_suite("Synthetic L1")
    df = load_dataset("Synthetic L1")
    per_strat_rq4 = tables.get("rq4_per_strategy", pd.DataFrame())
    logits_map = tables.get("rq2_logits", {})

    # Category filter + strategy picker
    all_cats = list(dict.fromkeys(_strategy_category_label(s) for s in all_strats))
    c1, c2 = st.columns([1.0, 1.5])
    with c1:
        default_cat_idx = all_cats.index("Type B-ML (Low-Turn)") if "Type B-ML (Low-Turn)" in all_cats else 0
        sel_cat = st.selectbox("Filter by Strategy Archetype", options=["All 74 Strategies", *all_cats], index=default_cat_idx + 1)
    with c2:
        filtered = all_strats if sel_cat == "All 74 Strategies" else [s for s in all_strats if _strategy_category_label(s) == sel_cat]
        strat_names = [f"{s.name}  ({_strategy_category_label(s)})" for s in filtered]
        sel_label = st.selectbox("Select Strategy to Audit", options=strat_names, index=0)
        sel_strat = filtered[strat_names.index(sel_label)]

    cat_label = _strategy_category_label(sel_strat)

    # Run Naive and Full-Fidelity on Synthetic L1
    naive_res = run_event_driven_simulation(df, intents_map[sel_strat.name], FidelityFlags(), seed=GLOBAL_SEED)
    full_res = run_event_driven_simulation(df, intents_map[sel_strat.name], FidelityFlags(True, True, True, True), seed=GLOBAL_SEED)

    p_naive = compute_performance_summary(naive_res, is_end=is_end, bars_per_year=bpy)
    p_full = compute_performance_summary(full_res, is_end=is_end, bars_per_year=bpy)

    # Exact DSR
    n_tr = 1 if sel_strat.archetype in ("Type C", "Reg-ML") else max(20, sel_strat.n_trials_searched)
    trial_var = getattr(sel_strat, "trial_per_bar_sr_var", None)
    dsr_full = deflated_sharpe_ratio(full_res.returns, n_trials=n_tr, trial_sharpe_variance=trial_var)
    dsr_naive = deflated_sharpe_ratio(naive_res.returns, n_trials=n_tr, trial_sharpe_variance=trial_var)

    # Group CSCV PBO + 924-split logit distribution
    group_strats = [s for s in all_strats if _strategy_category_label(s) == cat_label]
    if len(group_strats) >= 2:
        grp_mat = np.column_stack(
            [run_event_driven_simulation(df, intents_map[s.name], FidelityFlags(), seed=GLOBAL_SEED + i).returns for i, s in enumerate(group_strats)]
        )
        cscv_grp = compute_cscv_pbo(grp_mat, n_blocks=12, bars_per_year=bpy)
        grp_pbo = cscv_grp.pbo
        grp_logits = cscv_grp.logits
    else:
        grp_pbo = 0.0
        grp_logits = np.array([0.0])

    # Generative Synthetic Path Stress Test (K=30 VAE + K=30 Bootstrap)
    vae_paths, boot_paths, vae_feats, boot_feats = load_synthetic_path_bundle()
    vae_sr_naive, _ = _evaluate_single_strategy_on_synthetic(
        sel_strat, vae_paths, vae_feats, FidelityFlags(), bpy, seed_offset=1000
    )
    boot_sr_naive, _ = _evaluate_single_strategy_on_synthetic(
        sel_strat, boot_paths, boot_feats, FidelityFlags(), bpy, seed_offset=2000
    )
    vae_sr_full, vae_eqs_full = _evaluate_single_strategy_on_synthetic(
        sel_strat, vae_paths, vae_feats, FidelityFlags(True, True, True, True), bpy, seed_offset=3000
    )
    boot_sr_full, _ = _evaluate_single_strategy_on_synthetic(
        sel_strat, boot_paths, boot_feats, FidelityFlags(True, True, True, True), bpy, seed_offset=4000
    )

    vae_naive_med = float(np.median(vae_sr_naive))
    vae_naive_surv = float(np.mean(vae_sr_naive > 0.25))
    boot_naive_med = float(np.median(boot_sr_naive))

    vae_full_med = float(np.median(vae_sr_full))
    vae_full_p05 = float(np.percentile(vae_sr_full, 5))
    vae_full_surv = float(np.mean(vae_sr_full > 0.0))
    boot_full_med = float(np.median(boot_sr_full))

    # 2x2 Defense Verdicts (aligned with RQ4 screening gates)
    pass_d1 = p_naive["is_sharpe"] > 0.20
    pass_d2 = (p_naive["is_sharpe"] > 0.20) and (vae_naive_med > 0.45) and (vae_naive_surv >= 0.65) and (boot_naive_med > -0.25)
    pass_d3 = p_full["is_sharpe"] > 0.20
    pass_d4 = (p_full["is_sharpe"] > 0.20) and (vae_full_med > 0.45) and (vae_full_surv >= 0.65) and (boot_full_med > -0.25)

    r_d1 = f"Naive IS SR = {p_naive['is_sharpe']:+.2f} {'>' if pass_d1 else '<='} 0.20 hurdle."
    r_d2 = (
        f"Naive VAE Med SR = {vae_naive_med:+.2f}, Surv = {vae_naive_surv*100:.0f}%, Boot Med = {boot_naive_med:+.2f}."
    )
    r_d3 = f"Full-Fidelity IS SR = {p_full['is_sharpe']:+.2f} {'>' if pass_d3 else '<='} 0.20 hurdle (Turnover = {p_full['mean_turnover']:.3f})."
    r_d4 = (
        f"Full-Fidelity IS = {p_full['is_sharpe']:+.2f} | VAE Med = {vae_full_med:+.2f} (Surv {vae_full_surv*100:.0f}%), Boot Med = {boot_full_med:+.2f}."
    )

    st.markdown("#### 2×2 Defense Matrix Verdict")
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        _render_verdict_card("D1 — Naive + Historical", pass_d1, r_d1)
    with v2:
        _render_verdict_card("D2 — Naive + Synthetic Paths", pass_d2, r_d2)
    with v3:
        _render_verdict_card("D3 — Full Fidelity + Historical", pass_d3, r_d3)
    with v4:
        _render_verdict_card("D4 — Combined Defense (Fidelity + VAE)", pass_d4, r_d4)

    st.write("")
    st.markdown("#### Statistical Overfitting Diagnostics")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        _render_kpi_card("Deflated Sharpe (DSR)", f"{dsr_full['dsr']:.3f}", f"Naive DSR {dsr_naive['dsr']:.3f} (N={n_tr})", "good" if dsr_full["dsr"] >= 0.90 else "bad")
    with m2:
        _render_kpi_card("Full-Fidelity IS SR", f"{p_full['is_sharpe']:+.2f}", f"Naive IS {p_naive['is_sharpe']:+.2f}", "good" if p_full["is_sharpe"] > 0.35 else "bad")
    with m3:
        _render_kpi_card("Full-Fidelity OOS SR", f"{p_full['oos_sharpe']:+.2f}", f"Naive OOS {p_naive['oos_sharpe']:+.2f}", "good" if p_full["oos_sharpe"] > 0.35 else "bad")
    with m4:
        _render_kpi_card("Group CSCV PBO", f"{grp_pbo*100:.1f}%", f"{cat_label} (924 splits)", "bad" if grp_pbo >= 0.50 else "good")
    with m5:
        _render_kpi_card("VAE Med SR (Full)", f"{vae_full_med:+.2f}", f"5th pct {vae_full_p05:+.2f} | Surv {vae_full_surv*100:.0f}%", "good" if vae_full_med > 0.45 else "bad")
    with m6:
        _render_kpi_card("Mean Turnover", f"{p_full['mean_turnover']:.3f}", f"Max DD {p_full['full_max_dd']*100:.1f}%", "neutral")

    st.write("")
    # Charts row: (Left) VAE & Bootstrap Sharpe Violin/Hist | (Right) Sample Generated Equity Fan
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Violin(
                x=vae_sr_full,
                name="PyTorch TimeSeriesVAE (K=30)",
                orientation="h",
                side="positive",
                width=1.4,
                points="all",
                pointpos=-0.2,
                jitter=0.12,
                fillcolor="rgba(0, 128, 128, 0.35)",
                line=dict(color=TEAL, width=1.8),
                marker=dict(size=5, color=TEAL),
            )
        )
        fig_dist.add_trace(
            go.Violin(
                x=boot_sr_full,
                name="Block Bootstrap (K=30)",
                orientation="h",
                side="positive",
                width=1.4,
                points="all",
                pointpos=-0.2,
                jitter=0.12,
                fillcolor="rgba(217, 130, 43, 0.32)",
                line=dict(color=AMBER, width=1.8),
                marker=dict(size=5, color=AMBER),
            )
        )
        fig_dist.add_vline(x=0.0, line_dash="dash", line_color=DEEP_NAVY, line_width=1.6, annotation_text="SR = 0", annotation_position="top")
        fig_dist.add_vline(x=vae_full_med, line_dash="dot", line_color=TEAL, line_width=1.5, annotation_text=f"VAE Med ({vae_full_med:+.2f})", annotation_position="bottom right")
        fig_dist.add_vline(x=vae_full_p05, line_dash="dot", line_color=CORAL, line_width=1.3, annotation_text=f"P5 ({vae_full_p05:+.2f})", annotation_position="top left")
        fig_dist.update_layout(
            **_plotly_layout(f"Synthetic-Path Sharpe Distribution (Full-Fidelity): {sel_strat.name}", height=390, hovermode="closest"),
            xaxis_title="Annualized Sharpe Ratio Across K=30 Paths",
        )
        st.plotly_chart(fig_dist, width="stretch")

    with g_col2:
        eq_stack = np.vstack(vae_eqs_full)  # (30, T)
        t_bars = np.arange(eq_stack.shape[1])
        p05_eq = np.percentile(eq_stack, 5, axis=0)
        p50_eq = np.percentile(eq_stack, 50, axis=0)
        p95_eq = np.percentile(eq_stack, 95, axis=0)

        fig_fan = go.Figure()
        fig_fan.add_trace(
            go.Scatter(
                x=np.concatenate([t_bars, t_bars[::-1]]),
                y=np.concatenate([p95_eq, p05_eq[::-1]]),
                fill="toself",
                fillcolor="rgba(27, 54, 93, 0.12)",
                line=dict(color="rgba(255,255,255,0)"),
                name="5th–95th Percentile Band",
            )
        )
        for idx_p in range(min(10, len(vae_eqs_full))):
            fig_fan.add_trace(
                go.Scatter(
                    x=t_bars,
                    y=vae_eqs_full[idx_p],
                    line=dict(color="rgba(0, 128, 128, 0.28)", width=1.0),
                    showlegend=(idx_p == 0),
                    name="Sample VAE Paths" if idx_p == 0 else None,
                    hoverinfo="skip",
                )
            )
        fig_fan.add_trace(
            go.Scatter(
                x=t_bars,
                y=p50_eq,
                name="Median VAE Equity",
                line=dict(color=NAVY if pass_d4 else CORAL, width=2.8),
            )
        )
        fig_fan.add_hline(y=1.0, line_dash="dot", line_color="#94A3B8")
        fig_fan.update_layout(
            **_plotly_layout(f"Sample Generated Equity Fan (K=30 VAE Paths, Full-Fidelity): {sel_strat.name}", height=390),
            xaxis_title="Synthetic Bar Index",
            yaxis_title="Cumulative Equity (Initial = 1.0)",
        )
        st.plotly_chart(fig_fan, width="stretch")

    # Bottom row: CSCV Logit Histogram + Download Certificate JSON
    l_col, r_col = st.columns([1.85, 1.0])
    with l_col:
        fig_logit = go.Figure()
        fig_logit.add_trace(
            go.Histogram(
                x=grp_logits,
                nbinsx=26,
                histnorm="probability density",
                marker_color=CORAL if grp_pbo >= 0.50 else TEAL,
                opacity=0.72,
                name=f"{cat_label} (PBO={grp_pbo:.2f})",
            )
        )
        if "Type C (Robust)" in logits_map and cat_label != "Type C (Robust)":
            fig_logit.add_trace(
                go.Histogram(
                    x=logits_map["Type C (Robust)"],
                    nbinsx=26,
                    histnorm="probability density",
                    marker_color=NAVY,
                    opacity=0.35,
                    name="Type C Robust Ref.",
                )
            )
        fig_logit.add_vline(x=0.0, line_dash="dash", line_color=DEEP_NAVY, line_width=1.8, annotation_text="Overfit Threshold (λ = 0)")
        fig_logit.update_layout(
            **_plotly_layout(f"Group CSCV Logit Distribution (S=12, 924 Exact Splits) — {cat_label}", height=320),
            barmode="overlay",
            xaxis_title="Relative OOS Rank Logit λ = ln(ω / (1 - ω))",
            yaxis_title="Density",
        )
        st.plotly_chart(fig_logit, width="stretch")

    with r_col:
        audit_certificate = {
            "benchmark": "The Overfitting Benchmark — Institutional Quant Audit Certificate",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "SYNTHETIC_L1",
            "strategy": {
                "name": sel_strat.name,
                "archetype": sel_strat.archetype,
                "category": cat_label,
                "subtype": sel_strat.subtype,
                "n_trials_searched": n_tr,
            },
            "defense_verdicts": {
                "D1_naive_historical": {"verdict": "PASS" if pass_d1 else "REJECT", "reason": r_d1},
                "D2_naive_synthetic": {"verdict": "PASS" if pass_d2 else "REJECT", "reason": r_d2},
                "D3_full_fidelity_historical": {"verdict": "PASS" if pass_d3 else "REJECT", "reason": r_d3},
                "D4_combined_defense": {"verdict": "PASS" if pass_d4 else "REJECT", "reason": r_d4},
            },
            "metrics": {
                "naive_is_sharpe": round(p_naive["is_sharpe"], 4),
                "naive_oos_sharpe": round(p_naive["oos_sharpe"], 4),
                "full_fidelity_is_sharpe": round(p_full["is_sharpe"], 4),
                "full_fidelity_oos_sharpe": round(p_full["oos_sharpe"], 4),
                "full_fidelity_max_dd": round(p_full["full_max_dd"], 4),
                "mean_turnover": round(p_full["mean_turnover"], 5),
                "deflated_sharpe_ratio_full": round(dsr_full["dsr"], 4),
                "probabilistic_sharpe_ratio_full": round(dsr_full["psr"], 4),
                "group_cscv_pbo": round(grp_pbo, 4),
            },
            "generative_stress_test": {
                "n_paths_per_generator": 30,
                "vae_full_median_sharpe": round(vae_full_med, 4),
                "vae_full_p05_sharpe": round(vae_full_p05, 4),
                "vae_full_survival_rate": round(vae_full_surv, 4),
                "bootstrap_full_median_sharpe": round(boot_full_med, 4),
            },
        }
        st.markdown("#### Export Audit Certificate")
        st.info(
            f"**Final Combined Verdict (D4):** `{'APPROVED FOR PAPER/LIVE' if pass_d4 else 'REJECTED — OVERFIT / FRAGILE'}`\n\n"
            f"Export a machine-readable JSON certificate containing exact DSR, group CSCV PBO, "
            f"2×2 defense verdicts, and 30-path VAE/Bootstrap percentiles."
        )
        st.download_button(
            label="Download Audit Certificate (JSON)",
            data=json.dumps(audit_certificate, indent=2),
            file_name=f"audit_certificate_{sel_strat.name}.json",
            mime="application/json",
            type="primary",
            width="stretch",
        )


def _render_custom_csv_auditor() -> None:
    """Audit any user-uploaded strategy returns CSV with DSR + stationary block bootstrap."""
    st.caption(
        "Upload a `.csv` file containing a per-bar strategy return column (e.g., `return`, `returns`, or the first numeric column). "
        "Computes exact Bailey & Lopez de Prado DSR, IS/OOS split decay, and a 30-path stationary block-bootstrap stress test."
    )
    c1, c2, c3 = st.columns([2.0, 1.0, 1.0])
    with c1:
        uploaded = st.file_uploader("Upload Strategy Returns CSV", type=["csv"])
    with c2:
        bpy = int(st.number_input("Bars per Year (Annualization)", min_value=12, max_value=50000, value=252, step=10))
    with c3:
        n_trials = int(st.number_input("Trials Searched (N for DSR)", min_value=1, max_value=5000, value=50, step=5))

    if uploaded is None:
        # Offer a quick downloadable sample template
        sample_df = pd.DataFrame({"return": np.random.default_rng(42).normal(0.0004, 0.01, size=500)})
        st.download_button(
            "Download Sample Returns CSV Template",
            data=sample_df.to_csv(index=False),
            file_name="sample_strategy_returns.csv",
            mime="text/csv",
        )
        return

    raw = pd.read_csv(uploaded)
    ret_col = next((c for c in raw.columns if c.lower() in ("return", "returns", "ret", "strategy_return")), None)
    if ret_col is None:
        num_cols = raw.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.error("No numeric return column found in the uploaded CSV.")
            return
        ret_col = num_cols[0]

    rets = raw[ret_col].dropna().to_numpy(dtype=np.float64)
    if len(rets) < 40:
        st.error("Uploaded return series must contain at least 40 observations.")
        return

    is_end = len(rets) // 2
    sr_is = annualized_sharpe(rets[:is_end], bpy)
    sr_oos = annualized_sharpe(rets[is_end:], bpy)
    sr_full = annualized_sharpe(rets, bpy)
    eq = np.cumprod(1.0 + np.clip(rets, -0.95, 5.0))
    mdd = max_drawdown(eq)
    dsr_out = deflated_sharpe_ratio(rets, n_trials=n_trials)

    # 30-path stationary geometric block bootstrap stress test on uploaded returns
    rng = np.random.default_rng(GLOBAL_SEED)
    n_len = len(rets)
    boot_srs = np.zeros(30, dtype=np.float64)
    boot_eqs = []
    for k in range(30):
        idx = np.empty(n_len, dtype=np.int64)
        curr = int(rng.integers(0, n_len))
        u = rng.random(n_len)
        starts = rng.integers(0, n_len, size=n_len)
        for t in range(n_len):
            if t > 0 and u[t] < 1.0 / 16.0:
                curr = int(starts[t])
            else:
                curr = (curr + 1) % n_len
            idx[t] = curr
        rb = rets[idx]
        boot_srs[k] = annualized_sharpe(rb, bpy)
        boot_eqs.append(np.cumprod(1.0 + np.clip(rb, -0.95, 5.0)))

    med_boot = float(np.median(boot_srs))
    p05_boot = float(np.percentile(boot_srs, 5))
    surv_boot = float(np.mean(boot_srs > 0.0))

    pass_hist = sr_is > 0.20
    pass_dsr = dsr_out["dsr"] >= 0.95
    pass_boot = (med_boot > 0.40) and (surv_boot >= 0.65)
    pass_comb = pass_hist and pass_dsr and pass_boot

    v1, v2, v3, v4 = st.columns(4)
    with v1:
        _render_verdict_card("Historical IS Gate", pass_hist, f"IS SR = {sr_is:+.2f} (OOS = {sr_oos:+.2f})")
    with v2:
        _render_verdict_card("Multiple-Testing DSR Gate", pass_dsr, f"DSR = {dsr_out['dsr']:.3f} at N={n_trials} trials")
    with v3:
        _render_verdict_card("Bootstrap Path Stress Gate", pass_boot, f"Med SR = {med_boot:+.2f} | Surv = {surv_boot*100:.0f}%")
    with v4:
        _render_verdict_card("Combined Audit Verdict", pass_comb, f"Full SR = {sr_full:+.2f} | Max DD = {mdd*100:.1f}%")

    c_l, c_r = st.columns(2)
    with c_l:
        fig_h = go.Figure(go.Histogram(x=boot_srs, nbinsx=15, marker_color=TEAL, opacity=0.78))
        fig_h.add_vline(x=0.0, line_dash="dash", line_color=DEEP_NAVY)
        fig_h.add_vline(x=med_boot, line_dash="dot", line_color=CORAL, annotation_text=f"Med {med_boot:+.2f}")
        fig_h.update_layout(**_plotly_layout("Custom CSV: 30-Path Bootstrap Sharpe Distribution", height=350), xaxis_title="Annualized Sharpe")
        st.plotly_chart(fig_h, width="stretch")
    with c_r:
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(y=eq, name="Uploaded Strategy Equity", line=dict(color=NAVY, width=2.4)))
        fig_c.add_vline(x=is_end, line_dash="dash", line_color=SLATE, annotation_text="50/50 IS-OOS Split")
        fig_c.update_layout(**_plotly_layout("Uploaded Cumulative Equity Curve", height=350), xaxis_title="Bar", yaxis_title="Equity")
        st.plotly_chart(fig_c, width="stretch")

    cert = {
        "source": uploaded.name,
        "return_column": ret_col,
        "n_observations": int(n_len),
        "is_sharpe": round(sr_is, 4),
        "oos_sharpe": round(sr_oos, 4),
        "full_sharpe": round(sr_full, 4),
        "max_drawdown": round(mdd, 4),
        "dsr": round(dsr_out["dsr"], 4),
        "n_trials": n_trials,
        "bootstrap_median_sharpe": round(med_boot, 4),
        "bootstrap_p05_sharpe": round(p05_boot, 4),
        "bootstrap_survival_rate": round(surv_boot, 4),
        "overall_verdict": "PASS" if pass_comb else "REJECT",
    }
    st.download_button(
        "Download Custom Audit Certificate (JSON)",
        data=json.dumps(cert, indent=2),
        file_name=f"custom_audit_{Path(uploaded.name).stem}.json",
        mime="application/json",
        type="primary",
    )


# ---------------------------------------------------------------------------
# TAB 3: RESEARCH BENCHMARK EXPLORER (RQ1–RQ4 + FIGURE GALLERY)
# ---------------------------------------------------------------------------


def render_tab3_explorer(tables: dict[str, Any]) -> None:
    sub_rq1, sub_rq2, sub_rq3, sub_rq4, sub_gallery = st.tabs(
        [
            "RQ1: Platform Leaderboard",
            "RQ2: Metrics & POPS v2",
            "RQ3: 16-Config Ablation & Pareto",
            "RQ4: ML & 2×2 Defense Matrix",
            "Publication Figure Gallery (10)",
        ]
    )

    # --- RQ1 ---
    with sub_rq1:
        lb_all = tables.get("rq1_all_leaderboards", pd.DataFrame())
        if lb_all.empty:
            st.warning("RQ1 tables not found. Run `python experiments/run_all.py` first.")
        else:
            datasets = list(lb_all["dataset"].unique())
            sel_ds = st.selectbox("Select Benchmark Dataset", options=datasets, index=0, key="rq1_ds")
            sub = lb_all[lb_all["dataset"] == sel_ds].sort_values("pops_score", ascending=True)

            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                colors = [CORAL if p < 50 else (AMBER if p < 80 else (TEAL if p < 89.5 else NAVY)) for p in sub["pops_score"]]
                fig_pops = go.Figure(
                    go.Bar(
                        y=sub["platform"],
                        x=sub["pops_score"],
                        orientation="h",
                        marker_color=colors,
                        text=[f"{v:.2f}" for v in sub["pops_score"]],
                        textposition="outside",
                    )
                )
                fig_pops.update_layout(
                    **_plotly_layout(f"Gated POPS v2 Platform Leaderboard ({sel_ds})", height=380, hovermode="closest"),
                    xaxis=dict(title="Gated POPS v2 Score (0–100)", range=[0, 108]),
                )
                st.plotly_chart(fig_pops, width="stretch")

            with c2:
                fig_pbo = go.Figure()
                fig_pbo.add_trace(
                    go.Bar(
                        x=sub["platform"],
                        y=sub["platform_pbo"] * 100.0,
                        name="Platform PBO (%)",
                        marker_color=CORAL,
                        text=[f"{v*100:.1f}%" for v in sub["platform_pbo"]],
                        textposition="outside",
                    )
                )
                fig_pbo.add_trace(
                    go.Scatter(
                        x=sub["platform"],
                        y=sub["spearman_is_oos_rho"] * 100.0,
                        name="IS–OOS Rank Corr ρ (×100)",
                        mode="lines+markers",
                        line=dict(color=NAVY, width=2.5),
                        marker=dict(size=8),
                    )
                )
                fig_pbo.update_layout(
                    **_plotly_layout(f"Platform PBO vs. IS–OOS Rank Fidelity ({sel_ds})", height=380),
                    yaxis_title="Percentage / Correlation (×100)",
                )
                st.plotly_chart(fig_pbo, width="stretch")

            st.markdown("#### Full Sortable Platform Leaderboard")
            show_cols = [
                c
                for c in [
                    "dataset",
                    "platform",
                    "pops_score",
                    "platform_pbo",
                    "spearman_is_oos_rho",
                    "type_b_is_sharpe",
                    "type_b_oos_sharpe",
                    "type_c_is_sharpe",
                    "type_c_oos_sharpe",
                    "mean_dsr_type_c",
                    "mean_dsr_type_b",
                ]
                if c in sub.columns
            ]
            st.dataframe(sub.sort_values("pops_score", ascending=False)[show_cols], width="stretch", hide_index=True)

    # --- RQ2 ---
    with sub_rq2:
        cpcv_df = tables.get("rq2_cpcv_wfv", pd.DataFrame())
        pops_val = tables.get("rq2_pops_val", pd.DataFrame())
        arch_df = tables.get("rq2_arch_metrics", pd.DataFrame())

        c1, c2 = st.columns(2)
        with c1:
            if not cpcv_df.empty:
                groups = ["Type A (Random)", "Type B (Grid-Mined)", "Type C (Robust)", "All 60 Strategies"]
                cpcv_sub = cpcv_df[cpcv_df["method"].str.startswith("CPCV")].set_index("group")
                wfv_sub = cpcv_df[cpcv_df["method"].str.startswith("Walk")].set_index("group")

                fig_cv = go.Figure()
                fig_cv.add_trace(
                    go.Bar(
                        x=groups,
                        y=[float(cpcv_sub.loc[g, "pbo"]) * 100.0 for g in groups],
                        name="Purged CPCV (924 splits)",
                        marker_color=NAVY,
                        text=[f"{float(cpcv_sub.loc[g, 'pbo'])*100:.1f}%" for g in groups],
                        textposition="outside",
                    )
                )
                fig_cv.add_trace(
                    go.Bar(
                        x=groups,
                        y=[float(wfv_sub.loc[g, "pbo"]) * 100.0 for g in groups],
                        name="Walk-Forward (6 splits)",
                        marker_color=AMBER,
                        text=[f"{float(wfv_sub.loc[g, 'pbo'])*100:.1f}%" for g in groups],
                        textposition="outside",
                    )
                )
                fig_cv.update_layout(
                    **_plotly_layout("Purged CPCV vs. Rolling Walk-Forward PBO (%)", height=390),
                    barmode="group",
                    yaxis=dict(title="Estimated PBO (%)", range=[0, 100]),
                )
                st.plotly_chart(fig_cv, width="stretch")

        with c2:
            if not pops_val.empty:
                fig_pv = go.Figure()
                fig_pv.add_trace(
                    go.Bar(
                        x=pops_val["engine"],
                        y=pops_val["pops_v1"],
                        name="Legacy Additive POPS v1",
                        marker_color=SLATE,
                        text=[f"{v:.1f}" for v in pops_val["pops_v1"]],
                        textposition="outside",
                    )
                )
                fig_pv.add_trace(
                    go.Bar(
                        x=pops_val["engine"],
                        y=pops_val["pops_score"],
                        name="Gated POPS v2 (Type C Gate)",
                        marker_color=TEAL,
                        text=[f"{v:.1f}" for v in pops_val["pops_score"]],
                        textposition="outside",
                    )
                )
                fig_pv.update_layout(
                    **_plotly_layout("Gated POPS v2 vs. Legacy POPS v1 (Extreme-Fee Stress Test)", height=390),
                    barmode="group",
                    yaxis=dict(title="Composite Score (0–100)", range=[0, 112]),
                )
                st.plotly_chart(fig_pv, width="stretch")

        st.markdown("#### Gated POPS v2 Stress-Test Validation Table")
        st.dataframe(pops_val, width="stretch", hide_index=True)
        st.markdown("#### Exact CSCV PBO (S=12, 924 Splits) & Deflated Sharpe Ratio by Archetype")
        st.dataframe(arch_df, width="stretch", hide_index=True)

    # --- RQ3 ---
    with sub_rq3:
        ab = tables.get("rq3_ablation", pd.DataFrame())
        shap = tables.get("rq3_shapley", pd.DataFrame())
        pareto = tables.get("rq3_pareto", pd.DataFrame())

        c1, c2 = st.columns(2)
        with c1:
            if not shap.empty:
                fig_sh = go.Figure()
                fig_sh.add_trace(
                    go.Bar(
                        x=shap["feature_name"],
                        y=shap["shapley_type_b_pct"],
                        name="Type B Overfitting Reduction (%)",
                        marker_color=NAVY,
                        text=[f"{v:.1f}%" for v in shap["shapley_type_b_pct"]],
                        textposition="outside",
                    )
                )
                fig_sh.add_trace(
                    go.Bar(
                        x=shap["feature_name"],
                        y=shap["shapley_pops_pct"],
                        name="Gated POPS v2 Gain (%)",
                        marker_color=TEAL,
                        text=[f"{v:.1f}%" for v in shap["shapley_pops_pct"]],
                        textposition="outside",
                    )
                )
                fig_sh.update_layout(
                    **_plotly_layout("Exact Game-Theoretic Shapley Attribution (A, F, L, M)", height=400),
                    barmode="group",
                    yaxis=dict(title="Shapley Contribution (%)", range=[0, 48]),
                )
                st.plotly_chart(fig_sh, width="stretch")

        with c2:
            if not pareto.empty:
                pareto_bool = pareto["is_pareto"].astype(str).str.lower() == "true"
                is_p = pareto[pareto_bool].sort_values("complexity_cost")
                non_p = pareto[~pareto_bool]

                fig_pf = go.Figure()
                fig_pf.add_trace(
                    go.Scatter(
                        x=non_p["complexity_cost"],
                        y=non_p["pops_score"],
                        mode="markers",
                        name="Dominated Configs",
                        marker=dict(size=10, color=SLATE, opacity=0.65),
                        text=non_p["config"],
                        customdata=np.column_stack(
                            [non_p["type_c_preservation_pct"], non_p["overfitting_reduction_pct"], non_p["platform_pbo"]]
                        ),
                        hovertemplate=(
                            "<b>%{text}</b><br>Complexity: %{x:.1f}<br>Gated POPS v2: %{y:.2f}"
                            "<br>Type C Preserved: %{customdata[0]:.1f}%"
                            "<br>Overfit Reduction: %{customdata[1]:.1f}%"
                            "<br>Platform PBO: %{customdata[2]:.3f}<extra></extra>"
                        ),
                    )
                )
                fig_pf.add_trace(
                    go.Scatter(
                        x=is_p["complexity_cost"],
                        y=is_p["pops_score"],
                        mode="lines+markers+text",
                        name="MVSF Pareto Frontier",
                        text=is_p["config"],
                        textposition="top center",
                        textfont=dict(size=10, color=DEEP_NAVY),
                        line=dict(color=CORAL, width=2.4),
                        marker=dict(size=12, color=CORAL, line=dict(width=1.5, color=NAVY)),
                        customdata=np.column_stack(
                            [is_p["type_c_preservation_pct"], is_p["overfitting_reduction_pct"], is_p["platform_pbo"]]
                        ),
                        hovertemplate=(
                            "<b>PARETO: %{text}</b><br>Complexity: %{x:.1f}<br>Gated POPS v2: %{y:.2f}"
                            "<br>Type C Preserved: %{customdata[0]:.1f}%"
                            "<br>Overfit Reduction: %{customdata[1]:.1f}%"
                            "<br>Platform PBO: %{customdata[2]:.3f}<extra></extra>"
                        ),
                    )
                )
                fig_pf.update_layout(
                    **_plotly_layout("Minimum Viable Simulation Fidelity (MVSF) Pareto Frontier", height=400, hovermode="closest"),
                    xaxis_title="Complexity Cost Index (Base=1.0 + Active Modules)",
                    yaxis=dict(title="Gated POPS v2 Score", range=[24, 102]),
                )
                st.plotly_chart(fig_pf, width="stretch")

        st.markdown("#### Full 2⁴ = 16 Factorial Microstructure Ablation Table")
        st.dataframe(ab, width="stretch", hide_index=True)

    # --- RQ4 ---
    with sub_rq4:
        dm = tables.get("rq4_defense_matrix", pd.DataFrame())
        sf = tables.get("rq4_stylized", pd.DataFrame())
        real_ml = tables.get("rq4_real_ml", pd.DataFrame())

        if not dm.empty:
            c1, c2 = st.columns([1.28, 1.0])
            with c1:
                y_labels = [
                    "D1: Naive + Historical",
                    "D2: Naive + Synthetic Paths",
                    "D3: Full Fidelity + Historical",
                    "D4: Full Fidelity + Synthetic",
                ]
                x_labels = [
                    "Type A Rej.",
                    "B-Grid Rej.",
                    "B-Scalp Rej.",
                    "B-ML (Hi-T)",
                    "B-ML (Lo-T)",
                    "Type C Surv.",
                ]
                z_mat = np.column_stack(
                    [
                        (1.0 - dm["fpr_type_a"].to_numpy()) * 100.0,
                        (1.0 - dm["fpr_type_b_grid"].to_numpy()) * 100.0,
                        (1.0 - dm["fpr_type_b_scalpers"].to_numpy()) * 100.0,
                        (1.0 - dm["fpr_type_b_ml_high_turn"].to_numpy()) * 100.0,
                        (1.0 - dm["fpr_type_b_ml_low_turn"].to_numpy()) * 100.0,
                        dm["tpr_type_c"].to_numpy() * 100.0,
                    ]
                )
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=z_mat,
                        x=x_labels,
                        y=y_labels,
                        colorscale="RdYlGn",
                        zmin=0,
                        zmax=100,
                        text=[[f"{v:.0f}%" for v in row] for row in z_mat],
                        texttemplate="<b>%{text}</b>",
                        textfont=dict(size=12),
                        colorbar=dict(title="Rate (%)"),
                    )
                )
                fig_hm.update_layout(
                    **_plotly_layout("2×2 Defense Matrix: Rejection & Type C Survival (%)", height=390, hovermode="closest"),
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig_hm, width="stretch")

            with c2:
                fig_dm = go.Figure()
                fig_dm.add_trace(
                    go.Bar(
                        x=dm["quadrant"],
                        y=dm["f1_score"] * 100.0,
                        name="F1 Score (%)",
                        marker_color=NAVY,
                        text=[f"{v*100:.1f}%" for v in dm["f1_score"]],
                        textposition="outside",
                    )
                )
                fig_dm.add_trace(
                    go.Bar(
                        x=dm["quadrant"],
                        y=dm["balanced_accuracy"] * 100.0,
                        name="Balanced Accuracy (%)",
                        marker_color=TEAL,
                        text=[f"{v*100:.1f}%" for v in dm["balanced_accuracy"]],
                        textposition="outside",
                    )
                )
                fig_dm.add_trace(
                    go.Bar(
                        x=dm["quadrant"],
                        y=dm["overfitting_reduction_pct"],
                        name="Overfit Reduction (%)",
                        marker_color=CORAL,
                        text=[f"{v:.1f}%" for v in dm["overfitting_reduction_pct"]],
                        textposition="outside",
                    )
                )
                fig_dm.add_hline(y=42.0, line_dash="dash", line_color=AMBER, annotation_text="Deutsche Bank Ref (42%)")
                fig_dm.update_layout(
                    **_plotly_layout("Overall Defense Quadrant Performance", height=390),
                    barmode="group",
                    yaxis=dict(title="Score / Reduction (%)", range=[0, 118]),
                )
                st.plotly_chart(fig_dm, width="stretch")

        st.markdown("#### Generative Stylized Facts Verification (Historical IS vs. PyTorch TimeSeriesVAE vs. Block Bootstrap)")
        st.dataframe(sf, width="stretch", hide_index=True)

        st.markdown("#### Real-Market ML Overfitting Validation (Synthetic L1, SPY, BTC-USD)")
        st.dataframe(real_ml, width="stretch", hide_index=True)

    # --- PUBLICATION FIGURE GALLERY ---
    with sub_gallery:
        fig_specs = [
            ("fig1_is_vs_oos_archetypes.png", "Figure 1 — IS vs. OOS Sharpe by Archetype (Naive vs. Full-Fidelity)"),
            ("fig2_platform_leaderboard.png", "Figure 2 — RQ1 5-Platform Leaderboard Dashboard (Gap, PBO, DSR, Gated POPS v2)"),
            ("fig3_cscv_pbo_and_cpcv.png", "Figure 3 — RQ2 Exact CSCV Logit Distributions (924 Splits) & Purged CPCV vs. WFV"),
            ("fig4_ablation_16_configs.png", "Figure 4 — RQ3 Full 2⁴=16 Factorial Ablation Ranked by Gated POPS v2"),
            ("fig5_feature_importance_pareto.png", "Figure 5 — RQ3 Exact Shapley Feature Attribution & MVSF Pareto Frontier"),
            ("fig6_equity_curve_collapse.png", "Figure 6 — Progressive Equity Curve Collapse (Type B Overfit vs. Type C Robust)"),
            ("fig7_real_vs_synthetic_validation.png", "Figure 7 — External Validity Across Synthetic L1, SPY, QQQ, BTC-USD & ETH-USD"),
            ("fig8_ml_overfitting_collapse.png", "Figure 8 — RQ4 ML Overfitting Collapse (RF, GBT, MLP, Low-Turn ML vs. Reg-ML & Type C)"),
            ("fig9_synthetic_stylized_facts.png", "Figure 9 — RQ4 PyTorch TimeSeriesVAE & Block-Bootstrap Stylized Facts Diagnostics"),
            ("fig10_defense_matrix_2x2.png", "Figure 10 — RQ4 2×2 Defense Matrix Complementarity Heatmap & F1 / Overfit Reduction"),
        ]
        for idx in range(0, len(fig_specs), 2):
            cols = st.columns(2, gap="medium")
            for offset in range(2):
                if idx + offset >= len(fig_specs):
                    continue
                fname, caption = fig_specs[idx + offset]
                fpath = FIGURES_DIR / fname
                with cols[offset]:
                    if fpath.exists():
                        st.image(str(fpath), caption=caption, width="stretch")
                    else:
                        st.warning(f"Missing figure: `{fname}`")


# ---------------------------------------------------------------------------
# MAIN APPLICATION ENTRYPOINT
# ---------------------------------------------------------------------------


def main() -> None:
    _inject_custom_css()
    tables = load_precomputed_tables()

    # Institutional Header Banner
    st.markdown(
        """
        <div class="masthead">
            <h1>The Overfitting Benchmark — Institutional Quant Audit Workbench</h1>
            <p>Evaluating Backtest Overfitting Detection, Microstructure Simulation Fidelity (A+F+L+M), and Generative Synthetic Market Validation</p>
            <div class="pill-row">
                <span class="pill">74 Strategies (Type A / B-Rule / B-ML / Type C / Reg-ML)</span>
                <span class="pill">5 Trading Platforms</span>
                <span class="pill">Gated POPS v2</span>
                <span class="pill">PyTorch TimeSeriesVAE (K=30)</span>
                <span class="pill">Exact CSCV (924 Splits) &amp; DSR</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Live Fidelity Sandbox",
            "Strategy Overfitting Auditor",
            "Research Benchmark Explorer (RQ1–RQ4)",
        ]
    )

    with tab1:
        render_tab1_sandbox()
    with tab2:
        render_tab2_auditor(tables)
    with tab3:
        render_tab3_explorer(tables)


if __name__ == "__main__":
    main()
