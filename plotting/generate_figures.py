"""Publication-grade 300-DPI Matplotlib figure generator for The Overfitting Benchmark.

Generates all 10 figures into outputs/figures/:
  - fig1_is_vs_oos_archetypes.png
  - fig2_platform_leaderboard.png
  - fig3_cscv_pbo_and_cpcv.png
  - fig4_ablation_16_configs.png
  - fig5_feature_importance_pareto.png
  - fig6_equity_curve_collapse.png
  - fig7_real_vs_synthetic_validation.png
  - fig8_ml_overfitting_collapse.png
  - fig9_synthetic_stylized_facts.png
  - fig10_defense_matrix_2x2.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR, TABLES_DIR

# Academic color palette
NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#E05A47"
SLATE = "#5C6F84"
AMBER = "#D9822B"
LIGHT_NAVY = "#4A6FA5"
LIGHT_TEAL = "#4DB6AC"
SOFT_GRAY = "#E6ECF2"


def _configure_style() -> None:
    """Apply clean publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D5DCE4",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.75,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
            "savefig.dpi": 300,
        }
    )


def _annotate_bars(
    ax: plt.Axes,
    bars,
    fmt: str = "{:.2f}",
    fontsize: float = 8.2,
    pad_frac: float = 0.025,
) -> None:
    """Place crisp value labels above positive bars and below negative bars."""
    ymin, ymax = ax.get_ylim()
    yrange = max(ymax - ymin, 1e-6)
    pad = yrange * pad_frac
    for bar in bars:
        val = bar.get_height()
        if not np.isfinite(val):
            continue
        x = bar.get_x() + bar.get_width() / 2.0
        if val >= 0.0:
            ax.text(x, val + pad, fmt.format(val), ha="center", va="bottom", fontsize=fontsize, color="#1F2937")
        else:
            ax.text(x, val - pad, fmt.format(val), ha="center", va="top", fontsize=fontsize, color="#1F2937")


def _short_platform_label(name: str) -> str:
    """Shorten platform names cleanly for x-axis tick labels."""
    mapping = {
        "Vectorized Naive": "Vectorized\nNaive",
        "backtrader (default)": "backtrader\n(default)",
        "backtesting.py (comm+slip)": "backtesting.py\n(comm+slip)",
        "Mid-Fidelity (F+L)": "Mid-Fidelity\n(F+L)",
        "Mid-Fidelity (F+L/HFT)": "Mid-Fidelity\n(F+L/HFT)",
        "Full-Fidelity (A+F+L+M)": "Full-Fidelity\n(A+F+L+M)",
    }
    return mapping.get(name, name)


# ---------------------------------------------------------------------------
# Figure 1: IS vs OOS Sharpe for Type A, B, C under Naive vs Full-Fidelity
# ---------------------------------------------------------------------------


def plot_fig1_is_vs_oos_archetypes(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    df = pd.read_csv(tables_dir / "rq1_synthetic_archetype_summary.csv")
    naive = df[df["platform"] == "Vectorized Naive"].set_index("archetype")
    full = df[df["platform"] == "Full-Fidelity (A+F+L+M)"].set_index("archetype")

    archetypes = ["Type A", "Type B", "Type C"]
    arch_labels = ["Type A\n(Random / Noise)", "Type B\n(Overfit / Illusion)", "Type C\n(Robust Economic)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    x = np.arange(len(archetypes))
    w = 0.34

    panels = [
        (axes[0], naive, "(a) Vectorized Naive Simulator (A=0, F=0, L=0, M=0)", NAVY, CORAL),
        (axes[1], full, "(b) Full-Fidelity LOB Simulator (A+F+L+M)", TEAL, AMBER),
    ]

    # Shared y-limits with headroom for annotations
    all_vals = np.concatenate(
        [
            naive.loc[archetypes, "mean_is_sharpe"].to_numpy(),
            naive.loc[archetypes, "mean_oos_sharpe"].to_numpy(),
            full.loc[archetypes, "mean_is_sharpe"].to_numpy(),
            full.loc[archetypes, "mean_oos_sharpe"].to_numpy(),
        ]
    )
    y_lo = min(-1.5, float(np.min(all_vals)) - 1.3)
    y_hi = max(3.5, float(np.max(all_vals)) + 1.1)

    for ax, sub, title, col_is, col_oos in panels:
        is_vals = sub.loc[archetypes, "mean_is_sharpe"].to_numpy()
        oos_vals = sub.loc[archetypes, "mean_oos_sharpe"].to_numpy()

        ax.set_ylim(y_lo, y_hi)
        ax.axhline(0.0, color="#374151", linewidth=0.9, zorder=1)
        b1 = ax.bar(x - w / 2, is_vals, width=w, label="In-Sample (IS) Sharpe", color=col_is, edgecolor="white", linewidth=0.6)
        b2 = ax.bar(x + w / 2, oos_vals, width=w, label="Out-of-Sample (OOS) Sharpe", color=col_oos, edgecolor="white", linewidth=0.6)
        _annotate_bars(ax, b1, fmt="{:+.2f}")
        _annotate_bars(ax, b2, fmt="{:+.2f}")
        ax.set_xticks(x)
        ax.set_xticklabels(arch_labels)
        ax.set_title(title, pad=10)
        ax.legend(loc="lower left")

    axes[0].set_ylabel("Mean Annualized Sharpe Ratio")
    fig.suptitle(
        "In-Sample vs. Out-of-Sample Sharpe Ratio by Strategy Archetype: Naive vs. Full-Fidelity",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig1_is_vs_oos_archetypes.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: 2x2 Platform Leaderboard Dashboard
# ---------------------------------------------------------------------------


def plot_fig2_platform_leaderboard(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    lb = pd.read_csv(tables_dir / "rq1_platform_leaderboard.csv")
    labels = [_short_platform_label(p) for p in lb["platform"]]
    x = np.arange(len(labels))
    bar_colors = [CORAL, AMBER, SLATE, TEAL, NAVY]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # (a) CSCV IS-OOS Winner Sharpe Gap (lower is better)
    ax = axes[0, 0]
    vals = lb["cscv_is_oos_gap"].to_numpy()
    ax.set_ylim(min(0.0, float(np.min(vals)) - 0.5), float(np.max(vals)) * 1.28 + 0.3)
    bars = ax.bar(x, vals, width=0.58, color=bar_colors, edgecolor="white")
    _annotate_bars(ax, bars, fmt="{:+.2f}")
    ax.axhline(0.0, color="#374151", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Sharpe Ratio Gap (IS - OOS)")
    ax.set_title("(a) CSCV Winner IS-OOS Sharpe Gap (Lower = Less Decay)")

    # (b) Platform CSCV PBO (lower is better)
    ax = axes[0, 1]
    vals = lb["platform_pbo"].to_numpy() * 100.0
    ax.set_ylim(0.0, max(60.0, float(np.max(vals)) * 1.25 + 6.0))
    bars = ax.bar(x, vals, width=0.58, color=bar_colors, edgecolor="white")
    _annotate_bars(ax, bars, fmt="{:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Probability of Backtest Overfitting (%)")
    ax.set_title("(b) Platform-Level CSCV PBO Across 60 Strategies (Lower = Better)")

    # (c) Mean DSR Separation (Type C vs Type B)
    ax = axes[1, 0]
    w = 0.34
    dsr_c = lb["mean_dsr_type_c"].to_numpy()
    dsr_b = lb["mean_dsr_type_b"].to_numpy()
    ax.set_ylim(0.0, 1.32)
    b1 = ax.bar(x - w / 2, dsr_c, width=w, label="Type C (Robust) Mean DSR", color=TEAL, edgecolor="white")
    b2 = ax.bar(x + w / 2, dsr_b, width=w, label="Type B (Overfit) Mean DSR", color=CORAL, edgecolor="white")
    _annotate_bars(ax, b1, fmt="{:.2f}", fontsize=7.8)
    _annotate_bars(ax, b2, fmt="{:.2f}", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Mean Deflated Sharpe Ratio (0-1)")
    ax.set_title("(c) Mean DSR: Type C Retention vs. Type B Rejection")
    ax.legend(loc="upper right", ncol=2, fontsize=8.1)

    # (d) Composite POPS Score (0-100, higher is better)
    ax = axes[1, 1]
    vals = lb["pops_score"].to_numpy()
    ax.set_ylim(0.0, 112.0)
    bars = ax.bar(x, vals, width=0.58, color=bar_colors, edgecolor="white")
    _annotate_bars(ax, bars, fmt="{:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("POPS Score (0-100)")
    ax.set_title("(d) Platform Overfitting Protection Score (POPS, Higher = Better)")

    fig.suptitle(
        "RQ1: Quantitative Trading Platform Leaderboard (Controlled Synthetic L1 Benchmark)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig2_platform_leaderboard.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: CSCV Logit Distributions + CPCV vs Walk-Forward Validation
# ---------------------------------------------------------------------------


def plot_fig3_cscv_pbo_and_cpcv(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    with open(tables_dir / "rq2_cscv_logits.json", "r", encoding="utf-8") as f:
        logits_map = json.load(f)
    cpcv_df = pd.read_csv(tables_dir / "rq2_cpcv_vs_wfv.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # (a) Overlaid CSCV Logit Distribution Histograms (Type A, Type B Grid-Mined, Type C)
    ax = axes[0]
    series_specs = [
        ("Type A (Random)", SLATE, "Type A (Random)"),
        ("Type B (Grid-Mined)", CORAL, "Type B (Grid-Mined Overfit)"),
        ("Type C (Robust)", TEAL, "Type C (Robust Economic)"),
    ]
    bins = np.linspace(-3.4, 3.4, 24)
    for key, color, label in series_specs:
        arr = np.asarray(logits_map[key], dtype=np.float64)
        pbo_val = float(np.mean(arr <= 0.0))
        ax.hist(
            arr,
            bins=bins,
            alpha=0.45,
            density=True,
            color=color,
            edgecolor=color,
            linewidth=1.1,
            label=f"{label} (PBO={pbo_val:.2f})",
        )
    ax.axvline(0.0, color=NAVY, linestyle="--", linewidth=1.6, label="Overfitting Threshold ($\\lambda = 0$)")
    ax.set_xlabel("CSCV Relative OOS Rank Logit $\\lambda_c = \\ln(\\omega_c / (1 - \\omega_c))$")
    ax.set_ylabel("Density (Across 924 Exact Splits)")
    ax.set_title("(a) CSCV Logit Distributions by Archetype (S=12, 924 Splits)")
    ax.legend(loc="upper left", fontsize=8.3)

    # (b) CPCV (Purged + Embargoed) vs Walk-Forward Validation (WFV) PBO comparison
    ax = axes[1]
    groups = ["Type A (Random)", "Type B (Grid-Mined)", "Type C (Robust)", "All 60 Strategies"]
    short_g = ["Type A\n(Random)", "Type B\n(Grid-Mined)", "Type C\n(Robust)", "All 60\nUniverse"]
    cpcv_sub = cpcv_df[cpcv_df["method"].str.startswith("CPCV")].set_index("group")
    wfv_sub = cpcv_df[cpcv_df["method"].str.startswith("Walk")].set_index("group")

    x = np.arange(len(groups))
    w = 0.35
    v_cpcv = cpcv_sub.loc[groups, "pbo"].to_numpy() * 100.0
    v_wfv = wfv_sub.loc[groups, "pbo"].to_numpy() * 100.0

    ax.set_ylim(0.0, 112.0)
    b1 = ax.bar(x - w / 2, v_cpcv, width=w, label="CPCV (Purged+Embargoed, 924 splits)", color=NAVY, edgecolor="white")
    b2 = ax.bar(x + w / 2, v_wfv, width=w, label="Walk-Forward Validation (6 splits)", color=AMBER, edgecolor="white")
    _annotate_bars(ax, b1, fmt="{:.1f}%", fontsize=8.0)
    _annotate_bars(ax, b2, fmt="{:.1f}%", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_g)
    ax.set_ylabel("Estimated PBO (%)")
    ax.set_title("(b) Purged CPCV vs. Rolling Walk-Forward Validation")
    ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        "RQ2: Statistical Backtest Overfitting Detection — Exact CSCV, Purged CPCV & Walk-Forward",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig3_cscv_pbo_and_cpcv.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: All 16 (A, F, L, M) Factorial Ablation Configurations Ranked
# ---------------------------------------------------------------------------


def plot_fig4_ablation_16_configs(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    ab = pd.read_csv(tables_dir / "rq3_ablation_16_configs.csv", keep_default_na=False)
    ab = ab.sort_values("pops_score", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.2), sharey=True)
    y = np.arange(len(ab))

    # Color-code by number of enabled modules
    mod_palette = {0: CORAL, 1: AMBER, 2: SLATE, 3: TEAL, 4: NAVY}
    colors = [mod_palette[int(m)] for m in ab["n_modules"]]

    # Left: POPS Score (0-100)
    ax = axes[0]
    bars = ax.barh(y, ab["pops_score"], height=0.68, color=colors, edgecolor="white")
    ax.set_xlim(0.0, 108.0)
    ax.set_yticks(y)
    ax.set_yticklabels(ab["config"], fontsize=9.2)
    ax.set_xlabel("Composite POPS Score (0-100)")
    ax.set_title("(a) All 16 (A, F, L, M) Configs Ranked by POPS")
    for bar, val in zip(bars, ab["pops_score"]):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}", va="center", ha="left", fontsize=8.3)

    # Right: Type B Overfitting Reduction (%)
    ax = axes[1]
    red_vals = ab["overfitting_reduction_pct"].to_numpy()
    bars2 = ax.barh(y, red_vals, height=0.68, color=colors, edgecolor="white")
    ax.set_xlim(0.0, max(112.0, float(np.max(red_vals)) + 14.0))
    ax.set_xlabel("Type B Overfitting Reduction (% of Full-Fidelity)")
    ax.set_title("(b) Type B IS-Inflation Reduction (%)")
    for bar, val in zip(bars2, red_vals):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", ha="left", fontsize=8.3)

    # Legend for module count
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=mod_palette[k], label=f"{k} Module{'s' if k != 1 else ''}") for k in range(5)
    ]
    axes[1].legend(handles=legend_handles, loc="lower right", title="Active Toggles", fontsize=8.3, title_fontsize=8.5)

    fig.suptitle(
        "RQ3: Full $2^4 = 16$ Factorial Microstructure Ablation Study (Adverse Selection, Fill Prob, Latency, Market Impact)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig4_ablation_16_configs.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: Exact Shapley Feature Importance & MVSF Pareto Frontier
# ---------------------------------------------------------------------------


def plot_fig5_feature_importance_pareto(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    shap = pd.read_csv(tables_dir / "rq3_shapley_importance.csv", keep_default_na=False)
    pareto = pd.read_csv(tables_dir / "rq3_pareto_frontier.csv", keep_default_na=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1))

    # (a) Exact Shapley Contribution (%) to Overfitting Reduction & POPS Gain
    ax = axes[0]
    x = np.arange(len(shap))
    w = 0.35
    b1 = ax.bar(
        x - w / 2,
        shap["shapley_type_b_pct"],
        width=w,
        label="Type B Overfitting Reduction (%)",
        color=NAVY,
        edgecolor="white",
    )
    b2 = ax.bar(
        x + w / 2,
        shap["shapley_pops_pct"],
        width=w,
        label="POPS Score Gain Attribution (%)",
        color=TEAL,
        edgecolor="white",
    )
    ymax = max(float(shap["shapley_type_b_pct"].max()), float(shap["shapley_pops_pct"].max())) * 1.25 + 5.0
    ax.set_ylim(0.0, ymax)
    _annotate_bars(ax, b1, fmt="{:.1f}%", fontsize=8.2)
    _annotate_bars(ax, b2, fmt="{:.1f}%", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in shap["feature_name"]], fontsize=8.8)
    ax.set_ylabel("Exact Shapley Attribution (%)")
    ax.set_title("(a) Exact Shapley Contribution of Fidelity Modules")
    ax.legend(loc="upper right", fontsize=8.4)

    # (b) Minimum Viable Simulation Fidelity (MVSF) Pareto Frontier
    ax = axes[1]
    non_p = pareto[~pareto["is_pareto"]]
    is_p = pareto[pareto["is_pareto"]].sort_values("complexity_cost")

    ax.scatter(
        non_p["complexity_cost"],
        non_p["pops_score"],
        s=65,
        color=SLATE,
        alpha=0.65,
        edgecolors="white",
        linewidth=0.7,
        label="Dominated Configs",
        zorder=3,
    )
    ax.plot(
        is_p["complexity_cost"],
        is_p["pops_score"],
        color=CORAL,
        linewidth=2.2,
        linestyle="-",
        zorder=4,
        label="MVSF Pareto Frontier",
    )
    ax.scatter(
        is_p["complexity_cost"],
        is_p["pops_score"],
        s=95,
        color=CORAL,
        edgecolors=NAVY,
        linewidth=1.2,
        zorder=5,
    )

    # Clean non-overlapping callouts for key Pareto-optimal points
    callout_map = {
        "None": (10, -4),
        "L": (10, -4),
        "F": (-16, 12),
        "F+L": (-36, -24),
        "F+M": (-12, 16),
        "A+F": (-20, -34),
        "F+L+M": (6, -24),
        "A+F+L": (-34, 18),
        "A+F+M": (10, 10),
    }
    for _, row in is_p.iterrows():
        cfg_lbl = str(row["config"])
        dx, dy = callout_map.get(cfg_lbl, (8, 8))
        ax.annotate(
            f"{cfg_lbl} ({row['pops_score']:.1f})",
            xy=(row["complexity_cost"], row["pops_score"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color=NAVY,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75),
        )

    # Label Full-Fidelity reference point cleanly
    full_row = non_p[non_p["config"] == "A+F+L+M"]
    if len(full_row) > 0:
        r0 = full_row.iloc[0]
        ax.annotate(
            f"A+F+L+M ({r0['pops_score']:.1f})",
            xy=(r0["complexity_cost"], r0["pops_score"]),
            xytext=(-34, -22),
            textcoords="offset points",
            fontsize=7.8,
            color="#475569",
            arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.7),
        )

    ax.set_xlabel("Simulation Complexity Cost Index (Base=1.0 + Active Modules)")
    ax.set_ylabel("Platform Overfitting Protection Score (POPS)")
    ax.set_ylim(22.0, 108.0)
    ax.set_xlim(0.7, 6.2)
    ax.set_title("(b) Minimum Viable Simulation Fidelity (MVSF) Pareto Frontier")
    ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "RQ3: Game-Theoretic Shapley Feature Attribution & Minimum Viable Simulation Fidelity Frontier",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig5_feature_importance_pareto.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: Progressive Equity Curve Collapse (Type B vs Type C)
# ---------------------------------------------------------------------------


def plot_fig6_equity_curve_collapse(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    eq_df = pd.read_csv(tables_dir / "rq3_equity_collapse.csv")
    with open(tables_dir / "rq3_equity_collapse_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    stages = meta["stages"]
    is_end = int(meta["is_end"])
    x = np.arange(len(eq_df))

    stage_colors = [NAVY, LIGHT_NAVY, AMBER, CORAL, "#991B1B"]
    stage_styles = ["-", "--", "-.", ":", "-"]
    stage_widths = [2.2, 1.7, 1.7, 1.8, 2.3]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), sharex=True)

    # (a) Type B Overfit strategy progressive collapse
    ax = axes[0]
    for st, col, ls, lw in zip(stages, stage_colors, stage_styles, stage_widths):
        ax.plot(x, eq_df[f"B__{st}"], label=st, color=col, linestyle=ls, linewidth=lw)
    ymin_a, ymax_a = ax.get_ylim()
    ax.set_ylim(ymin_a, ymax_a + (ymax_a - ymin_a) * 0.10)
    ax.axvline(is_end, color="#374151", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axvspan(is_end, len(eq_df), color="#F1F5F9", alpha=0.55, zorder=0)
    y_lbl_a = ax.get_ylim()[1] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055
    ax.text(is_end * 0.45, y_lbl_a, "In-Sample (IS)", ha="center", fontsize=8.6, color="#475569", fontweight="bold")
    ax.text(is_end + (len(eq_df) - is_end) * 0.50, y_lbl_a, "Out-of-Sample (OOS)", ha="center", fontsize=8.6, color="#475569", fontweight="bold")
    ax.axhline(1.0, color="#9CA3AF", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Market Bar Index")
    ax.set_ylabel("Cumulative Equity (Initial = 1.0)")
    ax.set_title(f"(a) Type B Overfit Strategy ({meta['rep_b_name']})\nSevere Collapse Under Fidelity Toggles")
    ax.legend(loc="lower left", fontsize=8.2)

    # (b) Type C Robust strategy resilience
    ax = axes[1]
    stage_colors_c = [NAVY, LIGHT_NAVY, TEAL, LIGHT_TEAL, "#0F766E"]
    for st, col, ls, lw in zip(stages, stage_colors_c, stage_styles, stage_widths):
        ax.plot(x, eq_df[f"C__{st}"], label=st, color=col, linestyle=ls, linewidth=lw)
    ymin_b, ymax_b = ax.get_ylim()
    ax.set_ylim(ymin_b, ymax_b + (ymax_b - ymin_b) * 0.12)
    ax.axvline(is_end, color="#374151", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axvspan(is_end, len(eq_df), color="#F1F5F9", alpha=0.55, zorder=0)
    y_lbl_b = ax.get_ylim()[1] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055
    ax.text(is_end * 0.76, y_lbl_b, "In-Sample (IS)", ha="center", fontsize=8.6, color="#475569", fontweight="bold")
    ax.text(is_end + (len(eq_df) - is_end) * 0.50, y_lbl_b, "Out-of-Sample (OOS)", ha="center", fontsize=8.6, color="#475569", fontweight="bold")
    ax.axhline(1.0, color="#9CA3AF", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Market Bar Index")
    ax.set_ylabel("Cumulative Equity (Initial = 1.0)")
    ax.set_title(f"(b) Type C Robust Strategy ({meta['rep_c_name']})\nHigh Resilience Across All Fidelity Toggles")
    ax.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Progressive Equity Curve Collapse: Enabling Microstructure Toggles (None -> +L -> +L+F -> +L+F+M -> Full)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig6_equity_curve_collapse.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 7: Real Market vs Synthetic L1 Validation (Synthetic, SPY, QQQ, BTC-USD, ETH-USD)
# ---------------------------------------------------------------------------


def plot_fig7_real_vs_synthetic_validation(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    lb_all = pd.read_csv(tables_dir / "rq1_real_vs_synthetic_leaderboard.csv")
    arch_all = pd.read_csv(tables_dir / "rq1_real_vs_synthetic_archetypes.csv")

    preferred_order = ["SYNTHETIC_L1", "SPY", "QQQ", "BTC-USD", "ETH-USD"]
    datasets = [d for d in preferred_order if d in lb_all["dataset"].unique()]
    x = np.arange(len(datasets))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # (a) POPS Score: Vectorized Naive vs Mid-Fidelity vs Full-Fidelity across datasets
    ax = axes[0]
    w = 0.25
    plat_keys = [
        ("Vectorized Naive", CORAL, "Vectorized Naive"),
        ("Mid-Fidelity (F+L)", TEAL, "Mid-Fidelity (F+L)"),
        ("Full-Fidelity (A+F+L+M)", NAVY, "Full-Fidelity (A+F+L+M)"),
    ]
    ax.set_ylim(0.0, 114.0)
    for k_idx, (p_prefix, color, leg_lbl) in enumerate(plat_keys):
        vals = []
        for d in datasets:
            sub = lb_all[(lb_all["dataset"] == d) & (lb_all["platform"].str.startswith(p_prefix[:12]))]
            vals.append(float(sub["pops_score"].iloc[0]) if len(sub) > 0 else np.nan)
        bars = ax.bar(x + (k_idx - 1) * w, vals, width=w, label=leg_lbl, color=color, edgecolor="white")
        _annotate_bars(ax, bars, fmt="{:.1f}", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", "\n") for d in datasets])
    ax.set_ylabel("POPS Score (0-100)")
    ax.set_title("(a) Platform Protection (POPS): Synthetic vs. Real Markets")
    ax.legend(loc="upper right", fontsize=8.3)

    # (b) Type B Overfit IS Sharpe Collapse vs Type C OOS Sharpe Preservation across datasets
    ax = axes[1]
    b_naive, b_full, c_oos_full = [], [], []
    for d in datasets:
        sub_d = arch_all[arch_all["dataset"] == d]
        bn = sub_d[(sub_d["platform"] == "Vectorized Naive") & (sub_d["archetype"] == "Type B")]["mean_is_sharpe"]
        bf = sub_d[(sub_d["platform"] == "Full-Fidelity (A+F+L+M)") & (sub_d["archetype"] == "Type B")]["mean_is_sharpe"]
        cf = sub_d[(sub_d["platform"] == "Full-Fidelity (A+F+L+M)") & (sub_d["archetype"] == "Type C")]["mean_oos_sharpe"]
        b_naive.append(float(bn.iloc[0]) if len(bn) > 0 else 0.0)
        b_full.append(float(bf.iloc[0]) if len(bf) > 0 else 0.0)
        c_oos_full.append(float(cf.iloc[0]) if len(cf) > 0 else 0.0)

    all_v = np.array(b_naive + b_full + c_oos_full)
    ax.set_ylim(min(-2.0, float(np.min(all_v)) - 1.2), max(3.0, float(np.max(all_v)) + 1.1))
    ax.axhline(0.0, color="#374151", linewidth=0.9)
    b1 = ax.bar(x - w, b_naive, width=w, label="Type B IS Sharpe (Naive)", color=AMBER, edgecolor="white")
    b2 = ax.bar(x, b_full, width=w, label="Type B IS Sharpe (Full-Fidelity)", color=CORAL, edgecolor="white")
    b3 = ax.bar(x + w, c_oos_full, width=w, label="Type C OOS Sharpe (Full-Fidelity)", color=TEAL, edgecolor="white")
    _annotate_bars(ax, b1, fmt="{:+.1f}", fontsize=7.4)
    _annotate_bars(ax, b2, fmt="{:+.1f}", fontsize=7.4)
    _annotate_bars(ax, b3, fmt="{:+.1f}", fontsize=7.4)

    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", "\n") for d in datasets])
    ax.set_ylabel("Mean Annualized Sharpe Ratio")
    ax.set_title("(b) Type B Illusion Elimination vs. Type C OOS Preservation")
    ax.legend(loc="lower right", fontsize=8.2)

    fig.suptitle(
        "External Validity: Controlled Synthetic L1 Benchmark vs. Real Equity (SPY, QQQ) & Crypto (BTC-USD, ETH-USD)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig7_real_vs_synthetic_validation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 8: ML Overfitting Collapse vs Rule-Based, Reg-ML, and Type C
# ---------------------------------------------------------------------------


def plot_fig8_ml_overfitting_collapse(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    df = pd.read_csv(tables_dir / "rq4_real_market_ml_validation.csv")

    cat_order = [
        "Type B-Grid",
        "Type B-Scalpers",
        "Type B-ML (RF)",
        "Type B-ML (GBT)",
        "Type B-ML (MLP)",
        "Type B-ML (Low-Turn)",
        "Regularized ML",
        "Type C (Robust)",
    ]
    short_labels = [
        "B-Grid",
        "B-Scalp",
        "ML-RF",
        "ML-GBT",
        "ML-MLP",
        "ML-LowT",
        "Reg-ML",
        "Type C",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    x = np.arange(len(cat_order))
    w = 0.26

    ds_panels = [
        (axes[0, 0], "SYNTHETIC_L1", "(a) Synthetic L1: Naive IS vs. Full-Fidelity IS & OOS (symlog)", True),
        (axes[0, 1], "SPY", "(b) Real Equity (SPY): ML Memorization vs. Robust Alpha", False),
        (axes[1, 0], "BTC-USD", "(c) Real Crypto (BTC-USD): ML Memorization vs. Robust Alpha", False),
    ]

    for ax, ds_name, title, use_symlog in ds_panels:
        sub = df[df["dataset"] == ds_name].set_index("category")
        v_nis = [float(sub.loc[c, "naive_is_sharpe"]) if c in sub.index else 0.0 for c in cat_order]
        v_fis = [float(sub.loc[c, "full_is_sharpe"]) if c in sub.index else 0.0 for c in cat_order]
        v_foos = [float(sub.loc[c, "full_oos_sharpe"]) if c in sub.index else 0.0 for c in cat_order]

        ax.axhline(0.0, color="#374151", linewidth=0.9, zorder=1)
        ax.bar(x - w, v_nis, width=w, label="Naive IS Sharpe", color=AMBER, edgecolor="white")
        ax.bar(x, v_fis, width=w, label="Full-Fidelity IS Sharpe", color=NAVY, edgecolor="white")
        ax.bar(x + w, v_foos, width=w, label="Full-Fidelity OOS Sharpe", color=TEAL, edgecolor="white")
        if use_symlog:
            ax.set_yscale("symlog", linthresh=3.0)
            ax.set_ylim(-25.0, 90.0)
        else:
            ymin = min(-3.0, min(v_nis + v_fis + v_foos) * 1.22)
            ymax = max(4.0, max(v_nis + v_fis + v_foos) * 1.22)
            ax.set_ylim(ymin, ymax)

        # Highlight ML-LowTurn (evades Full-Fidelity IS, collapses OOS!)
        ax.axvspan(4.55, 5.45, color="#FEE2E2", alpha=0.45, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.4)
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.set_title(title, pad=8)
        ax.legend(loc="upper right", fontsize=8.0)

    # (d) CSCV PBO comparison across Synthetic L1, SPY, BTC-USD
    ax = axes[1, 1]
    pbo_cats = ["Type B-Grid", "Type B-ML (MLP)", "Type B-ML (Low-Turn)", "Regularized ML", "Type C (Robust)"]
    pbo_short = ["B-Grid", "ML-MLP", "ML-LowT", "Reg-ML", "Type C"]
    xp = np.arange(len(pbo_cats))
    wp = 0.25
    ds_colors = [("SYNTHETIC_L1", NAVY, "Synthetic L1"), ("SPY", TEAL, "SPY"), ("BTC-USD", CORAL, "BTC-USD")]
    ax.set_ylim(0.0, 118.0)
    for idx_d, (ds_key, col, lbl) in enumerate(ds_colors):
        sub = df[df["dataset"] == ds_key].set_index("category")
        vals = [float(sub.loc[c, "cscv_pbo"]) * 100.0 if c in sub.index else 0.0 for c in pbo_cats]
        bars = ax.bar(xp + (idx_d - 1) * wp, vals, width=wp, label=lbl, color=col, edgecolor="white")
        _annotate_bars(ax, bars, fmt="{:.0f}%", fontsize=7.2)

    ax.axhline(50.0, color="#64748B", linestyle=":", linewidth=1.1)
    ax.set_xticks(xp)
    ax.set_xticklabels(pbo_short, fontsize=8.6)
    ax.set_ylabel("CSCV PBO (%)")
    ax.set_title("(d) CSCV Probability of Backtest Overfitting Across Markets", pad=8)
    ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        "RQ4: Machine Learning Overfitting Collapse — High- vs. Low-Turnover ML, Regularized ML & Robust Strategies",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig8_ml_overfitting_collapse.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 9: Synthetic Market Stylized Facts & Path Sharpe Diagnostics
# ---------------------------------------------------------------------------


def _sample_acf(arr: np.ndarray, max_lag: int = 15) -> np.ndarray:
    """Compute sample autocorrelation for lags 1..max_lag."""
    x = np.asarray(arr, dtype=np.float64) - np.mean(arr)
    denom = float(np.dot(x, x))
    if denom < 1e-15:
        return np.zeros(max_lag, dtype=np.float64)
    return np.array([float(np.dot(x[:-k], x[k:]) / denom) for k in range(1, max_lag + 1)], dtype=np.float64)


def plot_fig9_synthetic_stylized_facts(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    diag = np.load(tables_dir / "rq4_vae_diagnostics.npz")
    sf = pd.read_csv(tables_dir / "rq4_stylized_facts.csv").set_index("source")

    hist_close = diag["hist_close"]
    hist_ret = diag["hist_ret"]
    vae_closes = diag["vae_sample_closes"]
    boot_closes = diag["boot_sample_closes"]
    vae_rets = diag["vae_all_rets"]
    boot_rets = diag["boot_all_rets"]
    sr_ml_2d = diag["vae_sr_full_ml"]
    sr_ml_lt_2d = diag["vae_sr_full_ml_lt"]
    sr_c_2d = diag["vae_sr_full_c"]
    sr_ml = sr_ml_2d.ravel()
    sr_ml_lt = sr_ml_lt_2d.ravel()
    sr_c = sr_c_2d.ravel()
    mm_ml = float(np.mean(np.median(sr_ml_2d, axis=1)))
    mm_ml_lt = float(np.mean(np.median(sr_ml_lt_2d, axis=1)))
    mm_c = float(np.mean(np.median(sr_c_2d, axis=1)))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))

    # (a) Sample generated price paths overlay
    ax = axes[0, 0]
    t_ax = np.arange(len(hist_close))
    for i in range(min(6, len(vae_closes))):
        ax.plot(t_ax, vae_closes[i], color=TEAL, alpha=0.38, linewidth=1.0, label="PyTorch TimeSeriesVAE" if i == 0 else None)
    for i in range(min(6, len(boot_closes))):
        ax.plot(t_ax, boot_closes[i], color=AMBER, alpha=0.35, linewidth=1.0, linestyle="--", label="Block Bootstrap" if i == 0 else None)
    ax.plot(t_ax, hist_close, color=NAVY, linewidth=2.1, label="Historical IS Base", zorder=5)
    ax.set_xlabel("Bar Index")
    ax.set_ylabel("Mid-Price Level")
    ax.set_title("(a) Generated Price Paths Overlay (Sample of K=30)")
    ax.legend(loc="upper left", fontsize=8.2)

    # (b) Return distribution & fat tails (log-density)
    ax = axes[0, 1]
    bins = np.linspace(-0.022, 0.022, 55)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for arr, col, ls, lbl in (
        (hist_ret, NAVY, "-", f"Historical IS (kurt={sf.loc['Historical IS (Base)', 'kurtosis']:.2f})"),
        (vae_rets, TEAL, "-", f"PyTorch VAE (kurt={sf.loc['PyTorch TimeSeriesVAE', 'kurtosis']:.2f}, KS={sf.loc['PyTorch TimeSeriesVAE', 'ks_distance']:.3f})"),
        (boot_rets, AMBER, "--", f"Block Bootstrap (kurt={sf.loc['Politis-Romano Block Bootstrap', 'kurtosis']:.2f}, KS={sf.loc['Politis-Romano Block Bootstrap', 'ks_distance']:.3f})"),
    ):
        dens, _ = np.histogram(arr, bins=bins, density=True)
        mask = dens > 0
        ax.semilogy(centers[mask] * 100.0, dens[mask], color=col, linestyle=ls, linewidth=1.7, label=lbl)

    # Gaussian reference matching IS mean/std
    mu_g, sd_g = float(np.mean(hist_ret)), float(np.std(hist_ret, ddof=1))
    gauss_y = (1.0 / (sd_g * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((centers - mu_g) / sd_g) ** 2)
    ax.semilogy(centers * 100.0, np.maximum(gauss_y, 1e-4), color=CORAL, linestyle=":", linewidth=1.5, label="Gaussian Reference (kurt=3.0)")
    ax.set_ylim(1e-1, 3e2)
    ax.set_xlabel("Per-Bar Log Return (%)")
    ax.set_ylabel("Log Probability Density")
    ax.set_title("(b) Return Distribution & Fat-Tail Preservation")
    ax.legend(loc="lower center", fontsize=7.6)

    # (c) Volatility clustering ACF of |r_t| (lags 1..15)
    ax = axes[1, 0]
    lags = np.arange(1, 16)
    acf_hist = _sample_acf(np.abs(hist_ret), 15)
    # Average ACF across individual 1200-bar generated paths
    n_p = len(vae_closes)
    len_r = len(hist_ret)
    acf_vae = np.mean([_sample_acf(np.abs(vae_rets[i * len_r : (i + 1) * len_r]), 15) for i in range(n_p)], axis=0)
    acf_boot = np.mean([_sample_acf(np.abs(boot_rets[i * len_r : (i + 1) * len_r]), 15) for i in range(n_p)], axis=0)

    ax.axhline(0.0, color="#374151", linewidth=0.8)
    ax.plot(lags, acf_hist, marker="o", markersize=4.5, color=NAVY, linewidth=1.9, label="Historical IS")
    ax.plot(lags, acf_vae, marker="s", markersize=4.2, color=TEAL, linewidth=1.8, label="PyTorch TimeSeriesVAE (30-path avg)")
    ax.plot(lags, acf_boot, marker="^", markersize=4.2, color=AMBER, linewidth=1.6, linestyle="--", label="Block Bootstrap (30-path avg)")
    ax.set_xticks(lags)
    ax.set_xlabel("Lag $k$ (Bars)")
    ax.set_ylabel("Autocorrelation $\\mathrm{ACF}_k(|r_t|)$")
    ax.set_title("(c) Volatility Clustering Autocorrelation of $|r_t|$")
    ax.legend(loc="upper right", fontsize=8.0)

    # (d) Strategy Sharpe distributions across 30 VAE paths (Full-Fidelity)
    ax = axes[1, 1]
    bins_sr = np.linspace(-14.0, 5.5, 36)
    ax.hist(np.clip(sr_ml, -14.0, 5.5), bins=bins_sr, density=True, alpha=0.45, color=CORAL, edgecolor=CORAL, label=f"Type B-ML All (avg strat. med={mm_ml:+.2f})")
    ax.hist(np.clip(sr_ml_lt, -14.0, 5.5), bins=bins_sr, density=True, alpha=0.55, color=AMBER, edgecolor=AMBER, label=f"Type B-ML Low-Turn (avg strat. med={mm_ml_lt:+.2f})")
    ax.hist(np.clip(sr_c, -14.0, 5.5), bins=bins_sr, density=True, alpha=0.58, color=TEAL, edgecolor=TEAL, label=f"Type C Robust (avg strat. med={mm_c:+.2f})")
    ax.axvline(0.0, color=NAVY, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Annualized Sharpe Ratio Across 30 VAE Paths (Full-Fidelity)")
    ax.set_ylabel("Density")
    ax.set_title("(d) Synthetic-Path Sharpe Separation: Type B-ML vs. Type C")
    ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "RQ4: Generative Synthetic Market Path Verification — PyTorch TimeSeriesVAE vs. Block Bootstrap",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig9_synthetic_stylized_facts.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 10: 2x2 Defense Matrix Heatmap & Overall Detection Metrics
# ---------------------------------------------------------------------------


def plot_fig10_defense_matrix_2x2(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> Path:
    dm = pd.read_csv(tables_dir / "rq4_defense_matrix_2x2.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # (a) Heatmap: Rejection Rate (%) on Bad Archetypes + Survival Rate (%) on Type C Robust
    ax = axes[0]
    row_labels = [
        "D1: Naive +\nHistorical",
        "D2: Naive +\nSynthetic Paths",
        "D3: Full Fidelity +\nHistorical",
        "D4: Full Fidelity +\nSynthetic Paths",
    ]
    col_labels = [
        "Type A\nRej.",
        "B-Grid\nRej.",
        "B-Scalp\nRej.",
        "B-ML\n(Hi-Turn)",
        "B-ML\n(Lo-Turn)",
        "Type C\nSurvival",
    ]
    mat = np.column_stack(
        [
            (1.0 - dm["fpr_type_a"].to_numpy()) * 100.0,
            (1.0 - dm["fpr_type_b_grid"].to_numpy()) * 100.0,
            (1.0 - dm["fpr_type_b_scalpers"].to_numpy()) * 100.0,
            (1.0 - dm["fpr_type_b_ml_high_turn"].to_numpy()) * 100.0,
            (1.0 - dm["fpr_type_b_ml_low_turn"].to_numpy()) * 100.0,
            dm["tpr_type_c"].to_numpy() * 100.0,
        ]
    )

    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.grid(False)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8.8)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.8, fontweight="bold")
    # Visual separator between Rejection columns and Type C Survival column
    ax.axvline(4.5, color=NAVY, linewidth=2.2)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if (val < 22.0 or val > 85.0) else "#111827"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Protection / Survival Rate (%)", fontsize=8.8)
    ax.set_title("(a) 2x2 Defense Matrix: Overfit Rejection & Type C Survival (%)", pad=10)

    # (b) Grouped bar chart: F1 Score, Balanced Accuracy & Overfitting Reduction (%)
    ax = axes[1]
    x = np.arange(len(dm))
    w = 0.25
    f1_pct = dm["f1_score"].to_numpy() * 100.0
    bal_pct = dm["balanced_accuracy"].to_numpy() * 100.0
    red_pct = dm["overfitting_reduction_pct"].to_numpy()

    ax.set_ylim(0.0, 118.0)
    b1 = ax.bar(x - w, f1_pct, width=w, label="F1 Score (%)", color=NAVY, edgecolor="white")
    b2 = ax.bar(x, bal_pct, width=w, label="Balanced Accuracy (%)", color=TEAL, edgecolor="white")
    b3 = ax.bar(x + w, red_pct, width=w, label="Overfitting Reduction (%)", color=CORAL, edgecolor="white")
    _annotate_bars(ax, b1, fmt="{:.1f}", fontsize=7.4)
    _annotate_bars(ax, b2, fmt="{:.1f}", fontsize=7.4)
    _annotate_bars(ax, b3, fmt="{:.1f}", fontsize=7.4)

    ax.set_xticks(x)
    ax.set_xticklabels(["D1\nNaive", "D2\nSynth Only", "D3\nFidelity Only", "D4\nCombined"], fontsize=8.8)
    ax.set_ylabel("Score / Reduction (%)")
    ax.set_title("(b) Overall Detection Performance Across 2x2 Matrix", pad=10)
    ax.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "RQ4: Complementarity of Microstructure Simulation Fidelity & Generative Synthetic Market Paths",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "fig10_defense_matrix_2x2.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate all 10 publication-grade figures and return their saved file paths."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig1_is_vs_oos_archetypes(tables_dir, figures_dir),
        plot_fig2_platform_leaderboard(tables_dir, figures_dir),
        plot_fig3_cscv_pbo_and_cpcv(tables_dir, figures_dir),
        plot_fig4_ablation_16_configs(tables_dir, figures_dir),
        plot_fig5_feature_importance_pareto(tables_dir, figures_dir),
        plot_fig6_equity_curve_collapse(tables_dir, figures_dir),
        plot_fig7_real_vs_synthetic_validation(tables_dir, figures_dir),
    ]
    # Generate RQ4 figures whenever RQ4 tables are present
    if (tables_dir / "rq4_defense_matrix_2x2.csv").exists():
        paths.extend(
            [
                plot_fig8_ml_overfitting_collapse(tables_dir, figures_dir),
                plot_fig9_synthetic_stylized_facts(tables_dir, figures_dir),
                plot_fig10_defense_matrix_2x2(tables_dir, figures_dir),
            ]
        )
    return paths


if __name__ == "__main__":
    saved = generate_all_figures()
    print(f"Generated {len(saved)} publication-grade 300-DPI figures:")
    for p in saved:
        print(f"  - {p}")
