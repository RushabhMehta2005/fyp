"""Generate clean vector-style 300-DPI architectural diagrams for the FYP presentation.

Creates:
  1. outputs/figures/fig0_system_architecture.png
  2. outputs/figures/fig0_fidelity_pipeline.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR

NAVY = "#1B2A4A"
TEAL = "#147D7F"
CORAL = "#D9534F"
SLATE = "#4A5568"
AMBER = "#D9822B"
LIGHT_NAVY = "#EDF2F7"
LIGHT_TEAL = "#E6FFFA"
LIGHT_CORAL = "#FFF5F5"
LIGHT_AMBER = "#FFFAF0"
BORDER_GRAY = "#CBD5E0"
TEXT_DARK = "#1A202C"


def _draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.6,
    radius: float = 0.015,
    zorder: int = 2,
) -> mpatches.FancyBboxPatch:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def _draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = NAVY,
    lw: float = 2.0,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=5,
    )


def generate_system_architecture(figures_dir: Path = FIGURES_DIR) -> Path:
    """Create fig0_system_architecture.png (4 clean horizontal stages)."""
    fig, ax = plt.subplots(figsize=(13.6, 5.4), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Stage geometry (4 columns with generous gaps for arrows)
    col_w = 0.215
    gap = 0.036
    x_starts = [0.016 + i * (col_w + gap) for i in range(4)]
    col_y = 0.08
    col_h = 0.84
    hdr_h = 0.115

    stages = [
        (
            "1. DATA LAYER",
            NAVY,
            "#F7FAFC",
            [
                ("Synthetic L1 Microstructure", "Mid, bid/ask spread, depth,\nMarkov regimes, latent alpha,\ncorrelated order-flow toxicity", LIGHT_NAVY, NAVY),
                ("Real Market Validation", "SPY, QQQ, BTC-USD, ETH-USD\n2,508–3,648 daily bars\n+ causal L1 spread/depth proxies", LIGHT_NAVY, NAVY),
                ("Generative Path Engine (RQ4)", "PyTorch TimeSeriesVAE (GRU/CNN)\n& Politis-Romano Block Bootstrap\n(K=30 paths, strictly IS-trained)", LIGHT_TEAL, TEAL),
            ],
        ),
        (
            "2. STRATEGY SUITE (74)",
            TEAL,
            "#F7FAFC",
            [
                ("Type A: Random / Noise (20)", "Seeded zero-alpha baselines\n(Expected OOS Sharpe ~ 0)", "#F1F5F9", SLATE),
                ("Type B-Rule: Overfit (20)", "15 IS Grid-Mined (432 trials)\n+ 5 Limit-Order Scalpers", LIGHT_CORAL, CORAL),
                ("Type B-ML: Memorizing (12)", "RF (3), GBT (3), MLP (3)\n+ 3 Low-Turnover ML Models", LIGHT_CORAL, CORAL),
                ("Type C (20) + Reg-ML (2)", "Vol-trend, slow momentum,\nlatent alpha & L2-Reg ML", LIGHT_TEAL, TEAL),
            ],
        ),
        (
            "3. EXECUTION & PLATFORMS",
            AMBER,
            "#F7FAFC",
            [
                ("Vectorized Naive", "Frictionless close-to-close\n100% passive fill baseline", LIGHT_CORAL, CORAL),
                ("External Frameworks", "backtrader (default broker)\nbacktesting.py (comm + spread)", LIGHT_AMBER, AMBER),
                ("Event-Driven LOB Engine", "4 Independent Fidelity Toggles:\n(A) Adverse Selection\n(F) Fill Prob  (L) Latency\n(M) Sqrt Market Impact\n(Full 2⁴ = 16 Ablations)", LIGHT_NAVY, NAVY),
            ],
        ),
        (
            "4. EVALUATION & AUDIT",
            NAVY,
            "#F7FAFC",
            [
                ("Statistical Detectors (RQ2)", "Exact CSCV PBO (924 splits)\nDeflated Sharpe Ratio (DSR)\nPurged CPCV vs. Walk-Forward", LIGHT_NAVY, NAVY),
                ("Composite & Causal Scores", "Gated POPS v2 (Type C Gate)\nExact Shapley Values (A,F,L,M)\nMVSF Pareto Frontier", LIGHT_TEAL, TEAL),
                ("2×2 Defense & Live UI", "D1–D4 Complementarity Matrix\nStreamlit + Plotly Quant Audit\nWorkbench & JSON Certificate", LIGHT_AMBER, AMBER),
            ],
        ),
    ]

    for idx, (title, hdr_col, bg_col, items) in enumerate(stages):
        cx = x_starts[idx]
        # Outer column container
        _draw_rounded_box(ax, cx, col_y, col_w, col_h, bg_col, BORDER_GRAY, lw=1.3, radius=0.016, zorder=1)
        # Stage header banner
        _draw_rounded_box(ax, cx, col_y + col_h - hdr_h, col_w, hdr_h, hdr_col, hdr_col, lw=1.0, radius=0.014, zorder=2)
        ax.text(
            cx + col_w / 2.0,
            col_y + col_h - hdr_h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color="white",
            zorder=3,
        )

        # Inner item cards
        n_items = len(items)
        pad_x = 0.012
        pad_top = 0.022
        pad_bot = 0.020
        v_gap = 0.018
        avail_h = col_h - hdr_h - pad_top - pad_bot - (n_items - 1) * v_gap

        # Give extra height to larger multi-line cards in Stage 3
        if idx == 2:
            heights = [avail_h * 0.24, avail_h * 0.27, avail_h * 0.49]
        else:
            heights = [avail_h / n_items] * n_items

        cur_top = col_y + col_h - hdr_h - pad_top
        for (card_title, card_body, c_bg, c_edge), ch in zip(items, heights):
            cy = cur_top - ch
            _draw_rounded_box(
                ax, cx + pad_x, cy, col_w - 2 * pad_x, ch, c_bg, c_edge, lw=1.2, radius=0.012, zorder=3
            )
            ax.text(
                cx + col_w / 2.0,
                cy + ch * 0.77 if n_items <= 3 else cy + ch * 0.74,
                card_title,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color=c_edge if c_edge != SLATE else TEXT_DARK,
                zorder=4,
            )
            ax.text(
                cx + col_w / 2.0,
                cy + ch * 0.36 if n_items <= 3 else cy + ch * 0.32,
                card_body,
                ha="center",
                va="center",
                fontsize=6.9,
                color=TEXT_DARK,
                linespacing=1.28,
                zorder=4,
            )
            cur_top = cy - v_gap

        # Connective arrow to next stage
        if idx < 3:
            _draw_arrow(
                ax,
                cx + col_w + 0.004,
                col_y + col_h * 0.46,
                x_starts[idx + 1] - 0.004,
                col_y + col_h * 0.46,
                color=NAVY,
                lw=2.2,
            )

    # Bottom causal integrity bar
    _draw_rounded_box(ax, 0.016, 0.008, 0.968, 0.052, "#EDF2F7", "#CBD5E0", lw=1.0, radius=0.010, zorder=1)
    ax.text(
        0.50,
        0.034,
        "Strict Causal Discipline: Internal toxicity state stripped from strategies  •  All ML & VAE models trained strictly on IS  •  12/12 Bit-for-Bit Lookahead Unit Tests",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=NAVY,
        zorder=3,
    )

    out_path = figures_dir / "fig0_system_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def generate_fidelity_pipeline(figures_dir: Path = FIGURES_DIR) -> Path:
    """Create fig0_fidelity_pipeline.png showing a single event-driven execution step."""
    fig, ax = plt.subplots(figsize=(13.6, 3.85), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    nodes = [
        ("SIGNAL", "Causal Intent", "Target pos qₜ\nMarket / Limit\n(Data ≤ t)", SLATE, "#F1F5F9", "No Lookahead"),
        ("TOGGLE L", "Latency\nInjection", "Log-normal delay\nτ ~ LogN(μ, σ)\nStale-quote drift", AMBER, LIGHT_AMBER, "bar lag dₜ ∈ {0,1,2}"),
        ("TOGGLE F", "Queue & Fill\nProbability", "Asymmetric limit\nfill p_fav vs p_adv\nL1 depth walk", TEAL, LIGHT_TEAL, "p_fill(q/D, dir)"),
        ("TOGGLE A", "Adverse\nSelection", "Toxic order-flow\ncorrelation (ρ=0.68)\nPick-off penalty", CORAL, LIGHT_CORAL, "κ·max(0, −dq·Iₜ)"),
        ("TOGGLE M", "Market\nImpact", "Almgren-Chriss\nsqrt temporary +\npermanent drift", NAVY, LIGHT_NAVY, "ΔP = ησ√(Q/V)"),
        ("OUTPUT", "Realized Fill\n& Net PnL", "Executed pos q̂ₜ\nNet return rₜ\nEquity & Cost", "#0F766E", "#E6FFFA", "t → t+1 MTM"),
    ]

    n = len(nodes)
    box_w = 0.140
    gap = 0.025
    total_w = n * box_w + (n - 1) * gap
    start_x = (1.0 - total_w) / 2.0
    box_y = 0.24
    box_h = 0.62
    hdr_h = 0.14

    for i, (tag, title, desc, col, bg, formula) in enumerate(nodes):
        x = start_x + i * (box_w + gap)
        # Main card
        _draw_rounded_box(ax, x, box_y, box_w, box_h, bg, col, lw=1.7, radius=0.018, zorder=2)
        # Top pill/header
        _draw_rounded_box(ax, x, box_y + box_h - hdr_h, box_w, hdr_h, col, col, lw=1.0, radius=0.016, zorder=3)
        ax.text(
            x + box_w / 2.0,
            box_y + box_h - hdr_h / 2.0,
            tag,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        # Title
        ax.text(
            x + box_w / 2.0,
            box_y + box_h - hdr_h - 0.135,
            title,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=TEXT_DARK,
            linespacing=1.15,
            zorder=4,
        )
        # Description
        ax.text(
            x + box_w / 2.0,
            box_y + 0.145,
            desc,
            ha="center",
            va="center",
            fontsize=7.6,
            color=SLATE,
            linespacing=1.32,
            zorder=4,
        )
        # Formula badge underneath
        _draw_rounded_box(ax, x + 0.005, 0.06, box_w - 0.010, 0.12, "#FFFFFF", BORDER_GRAY, lw=1.0, radius=0.012, zorder=2)
        ax.text(
            x + box_w / 2.0,
            0.12,
            formula,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=col,
            zorder=3,
        )

        if i < n - 1:
            _draw_arrow(
                ax,
                x + box_w + 0.003,
                box_y + box_h * 0.48,
                x + box_w + gap - 0.003,
                box_y + box_h * 0.48,
                color=NAVY,
                lw=2.1,
            )

    ax.text(
        0.50,
        0.94,
        "Event-Driven Execution Pipeline: Independent Microstructure Toggles (All 2⁴ = 16 Ablation Combinations Supported)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=NAVY,
    )

    out_path = figures_dir / "fig0_fidelity_pipeline.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def generate_all_diagrams(figures_dir: Path = FIGURES_DIR) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        generate_system_architecture(figures_dir),
        generate_fidelity_pipeline(figures_dir),
    ]


if __name__ == "__main__":
    paths = generate_all_diagrams()
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")
