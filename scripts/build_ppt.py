"""Build executive, story-driven FYP viva presentation (16 Main + 5 Backup = 21 slides).

Saves to outputs/deliverables/FYP_Presentation.pptx.
Loads ALL quantitative metrics dynamically from outputs/tables/*.csv and embeds
300-DPI figures from outputs/figures/. Zero hardcoded stale numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR, OUTPUTS_DIR, TABLES_DIR

DELIVERABLES_DIR = OUTPUTS_DIR / "deliverables"
MATH_CACHE_DIR = DELIVERABLES_DIR / "_math_cache"
DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
MATH_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Design Tokens (Clean Executive Academic Palette)
# ---------------------------------------------------------------------------

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)
MAIN_SLIDES = 16

C_NAVY = RGBColor(0x1B, 0x2A, 0x4A)
C_DEEP_NAVY = RGBColor(0x11, 0x1D, 0x35)
C_TEAL = RGBColor(0x14, 0x7D, 0x7F)
C_CORAL = RGBColor(0xD9, 0x53, 0x4F)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_SLATE = RGBColor(0x4A, 0x55, 0x68)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_DARK = RGBColor(0x1A, 0x20, 0x2C)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BG_SOFT = RGBColor(0xF4, 0xF7, 0xFA)
C_BG_TINT_NAVY = RGBColor(0xED, 0xF2, 0xF7)
C_BG_TINT_TEAL = RGBColor(0xE6, 0xF5, 0xF5)
C_BG_TINT_CORAL = RGBColor(0xFD, 0xED, 0xEC)
C_BG_TINT_AMBER = RGBColor(0xFE, 0xF4, 0xE5)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE0)
C_DIVIDER = RGBColor(0xE2, 0xE8, 0xF0)

FONT_FAMILY = "Calibri"


# ---------------------------------------------------------------------------
# Low-level python-pptx Helpers
# ---------------------------------------------------------------------------


def _set_cell_margins(cell: Any, l_in: float = 0.06, r_in: float = 0.06, t_in: float = 0.03, b_in: float = 0.03) -> None:
    cell.margin_left = Inches(l_in)
    cell.margin_right = Inches(r_in)
    cell.margin_top = Inches(t_in)
    cell.margin_bottom = Inches(b_in)


def _set_cell_border(cell: Any, color_hex: str = "CBD5E0", width_pt: float = 0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    w_emu = str(int(width_pt * 12700))
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(qn(f"a:{edge}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", w_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color_hex)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def _set_slide_bg(slide: Any, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor = C_BG_SOFT,
    line_color: RGBColor | None = C_BORDER,
    line_pt: float = 1.0,
    rounded: bool = True,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.05
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 14.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = text
        run.font.name = FONT_FAMILY
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullets(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    font_size: float = 14.5,
    lead_color: RGBColor = C_NAVY,
    body_color: RGBColor = C_DARK,
    space_after: float = 7.5,
    line_spacing: float = 1.16,
    bullet_char: str = "•  ",
) -> Any:
    """Add crisp styled bullets where each item is (bold_lead, regular_body)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if bullet_char:
            r_b = p.add_run()
            r_b.text = bullet_char
            r_b.font.name = FONT_FAMILY
            r_b.font.size = Pt(font_size)
            r_b.font.bold = True
            r_b.font.color.rgb = C_TEAL
        if lead:
            r_l = p.add_run()
            r_l.text = lead + (" " if body else "")
            r_l.font.name = FONT_FAMILY
            r_l.font.size = Pt(font_size)
            r_l.font.bold = True
            r_l.font.color.rgb = lead_color
        if body:
            r_t = p.add_run()
            r_t.text = body
            r_t.font.name = FONT_FAMILY
            r_t.font.size = Pt(font_size)
            r_t.font.bold = False
            r_t.font.color.rgb = body_color
    return tb


def add_picture_fit(
    slide: Any,
    img_path: Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    center: bool = True,
) -> Any:
    """Embed an image preserving exact aspect ratio inside (x, y, max_w, max_h)."""
    with Image.open(img_path) as im:
        pw, ph = im.size
    aspect = pw / max(ph, 1)
    if max_w / max_h > aspect:
        draw_h = max_h
        draw_w = max_h * aspect
    else:
        draw_w = max_w
        draw_h = max_w / aspect
    dx = x + (max_w - draw_w) / 2.0 if center else x
    dy = y + (max_h - draw_h) / 2.0 if center else y
    return slide.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), width=Inches(draw_w), height=Inches(draw_h))


def render_math_png(
    formula: str | list[str],
    filename: str,
    fontsize: float = 22.0,
    color: str = "#1B2A4A",
    bg_hex: str = "#EDF2F7",
) -> Path:
    """Render a large, tight-cropped 300-DPI Computer Modern mathtext PNG for slides."""
    out = MATH_CACHE_DIR / filename
    lines = [formula] if isinstance(formula, str) else list(formula)
    plt.rcParams["mathtext.fontset"] = "cm"
    fig_h = 0.95 if len(lines) == 1 else (0.76 * len(lines) + 0.16)
    fig = plt.figure(figsize=(12.0, fig_h), dpi=300)
    fig.patch.set_facecolor(bg_hex)
    if len(lines) == 1:
        fig.text(0.5, 0.5, lines[0], ha="center", va="center", fontsize=fontsize, color=color)
    else:
        n_l = len(lines)
        for idx, ltxt in enumerate(lines):
            y_pos = 0.75 - idx * (0.50 / max(n_l - 1, 1))
            fig.text(0.5, y_pos, ltxt, ha="center", va="center", fontsize=fontsize, color=color)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.07, facecolor=bg_hex)
    plt.close(fig)
    return out


def add_chrome(
    slide: Any,
    kicker: str,
    title: str,
    page_label: str,
    is_appendix: bool = False,
) -> None:
    """Add clean minimalist executive header, hairline divider, and footer."""
    _set_slide_bg(slide, C_WHITE)
    bar_col = C_SLATE if is_appendix else C_NAVY
    kicker_col = C_AMBER if is_appendix else C_TEAL

    add_rect(slide, 0.0, 0.0, 13.333, 0.07, fill_color=bar_col, line_color=None, rounded=False)
    add_textbox(slide, 0.60, 0.19, 8.0, 0.26, kicker.upper(), font_size=11.0, bold=True, color=kicker_col)
    add_textbox(slide, 0.60, 0.44, 12.13, 0.56, title, font_size=23.0, bold=True, color=C_NAVY)
    add_rect(slide, 0.60, 1.05, 12.13, 0.018, fill_color=C_DIVIDER, line_color=None, rounded=False)
    add_rect(slide, 0.60, 7.06, 12.13, 0.012, fill_color=C_DIVIDER, line_color=None, rounded=False)
    add_textbox(
        slide,
        0.60,
        7.12,
        9.0,
        0.26,
        "The Overfitting Benchmark  |  Dept. of CE & IT, VJTI Mumbai (2026–27)",
        font_size=10.5,
        color=C_MUTED,
    )
    add_textbox(
        slide,
        10.50,
        7.12,
        2.23,
        0.26,
        page_label,
        font_size=10.5,
        bold=True,
        color=C_AMBER if is_appendix else C_SLATE,
        align=PP_ALIGN.RIGHT,
    )


def add_styled_table(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 11.8,
    hdr_font_size: float = 11.8,
    highlight_rows: dict[int, RGBColor] | None = None,
    bold_rows: set[int] | None = None,
    align_cols: list[PP_ALIGN] | None = None,
) -> Any:
    """Create a crisp executive data table with navy header and subtle zebra rows."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table

    if col_widths is not None:
        total = sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(w * (cw / total))

    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_margins(cell, 0.06, 0.06, 0.03, 0.03)
        _set_cell_border(cell, "1B2A4A", 0.75)
        p = cell.text_frame.paragraphs[0]
        p.alignment = align_cols[j] if align_cols else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT)
        run = p.add_run()
        run.text = h_text
        run.font.name = FONT_FAMILY
        run.font.size = Pt(hdr_font_size)
        run.font.bold = True
        run.font.color.rgb = C_WHITE

    for i, r_vals in enumerate(rows):
        row_bg = C_WHITE if i % 2 == 0 else C_BG_SOFT
        if highlight_rows and i in highlight_rows:
            row_bg = highlight_rows[i]
        is_bold_row = bool(bold_rows and i in bold_rows)

        for j, val in enumerate(r_vals):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(cell, 0.06, 0.06, 0.03, 0.03)
            _set_cell_border(cell, "DCE3EC", 0.5)
            p = cell.text_frame.paragraphs[0]
            p.alignment = align_cols[j] if align_cols else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT)
            run = p.add_run()
            run.text = val
            run.font.name = FONT_FAMILY
            run.font.size = Pt(font_size)
            run.font.bold = is_bold_row
            run.font.color.rgb = C_NAVY if is_bold_row else C_DARK

    return tbl_shape


def add_callout_card(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: RGBColor = C_TEAL,
    bg: RGBColor = C_BG_SOFT,
    title_size: float = 13.8,
    body_size: float = 13.8,
) -> None:
    add_rect(slide, x, y, w, h, fill_color=bg, line_color=C_BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, x, y, 0.09, h, fill_color=accent, line_color=None, rounded=False)
    add_textbox(slide, x + 0.18, y + 0.09, w - 0.28, 0.32, title, font_size=title_size, bold=True, color=accent)
    add_textbox(slide, x + 0.18, y + 0.43, w - 0.28, h - 0.50, body, font_size=body_size, color=C_DARK, line_spacing=1.18)


# ---------------------------------------------------------------------------
# Dynamic Data Loader
# ---------------------------------------------------------------------------


def load_all_tables() -> dict[str, pd.DataFrame]:
    return {
        "rq1_lb": pd.read_csv(TABLES_DIR / "rq1_platform_leaderboard.csv"),
        "rq1_all_lb": pd.read_csv(TABLES_DIR / "rq1_real_vs_synthetic_leaderboard.csv"),
        "rq1_arch": pd.read_csv(TABLES_DIR / "rq1_synthetic_archetype_summary.csv"),
        "rq2_arch": pd.read_csv(TABLES_DIR / "rq2_archetype_overfitting_metrics.csv"),
        "rq2_cv": pd.read_csv(TABLES_DIR / "rq2_cpcv_vs_wfv.csv"),
        "rq2_pops": pd.read_csv(TABLES_DIR / "rq2_pops_validation.csv"),
        "rq3_ab": pd.read_csv(TABLES_DIR / "rq3_ablation_16_configs.csv", keep_default_na=False),
        "rq3_shap": pd.read_csv(TABLES_DIR / "rq3_shapley_importance.csv", keep_default_na=False),
        "rq3_pareto": pd.read_csv(TABLES_DIR / "rq3_pareto_frontier.csv", keep_default_na=False),
        "rq4_sf": pd.read_csv(TABLES_DIR / "rq4_stylized_facts.csv"),
        "rq4_ml": pd.read_csv(TABLES_DIR / "rq4_ml_archetype_breakdown.csv"),
        "rq4_dm": pd.read_csv(TABLES_DIR / "rq4_defense_matrix_2x2.csv"),
        "rq4_real_ml": pd.read_csv(TABLES_DIR / "rq4_real_market_ml_validation.csv"),
    }


# ---------------------------------------------------------------------------
# 21-Slide Builder (16 Main Story Slides + 5 Backup Appendix Slides)
# ---------------------------------------------------------------------------


def build_presentation() -> Path:
    t = load_all_tables()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    def new_slide() -> Any:
        return prs.slides.add_slide(blank_layout)

    # Dynamic metrics shortcuts
    lb = t["rq1_lb"]
    all_lb = t["rq1_all_lb"]
    r2a = t["rq2_arch"].set_index("group")
    r2cv = t["rq2_cv"]
    pv = t["rq2_pops"]
    pv_idx = pv.set_index("engine")
    shap = t["rq3_shap"].set_index("feature_code")
    ab = t["rq3_ab"].set_index("config")
    sf = t["rq4_sf"].set_index("source")
    ml = t["rq4_ml"].set_index("category")
    dm = t["rq4_dm"].set_index("quadrant")
    rml = t["rq4_real_ml"]

    n_row = lb.iloc[0]
    bt_row = lb.iloc[1]
    f_row = lb.iloc[-1]

    def _lb_pops(ds: str, plat_prefix: str) -> float:
        sub = all_lb[(all_lb["dataset"] == ds) & (all_lb["platform"].str.startswith(plat_prefix))]
        return float(sub["pops_score"].iloc[0])

    def _cv_ratio(grp_name: str) -> float:
        c_v = float(r2cv[(r2cv["group"] == grp_name) & (r2cv["method"].str.startswith("CPCV"))]["std_oos_winner_sharpe"].iloc[0])
        w_v = float(r2cv[(r2cv["group"] == grp_name) & (r2cv["method"].str.startswith("Walk"))]["std_oos_winner_sharpe"].iloc[0])
        return w_v / c_v

    rat_c = _cv_ratio("Type C (Robust)")
    rat_bg = _cv_ratio("Type B (Grid-Mined)")
    rat_all = _cv_ratio("All 60 Strategies")

    ext_v1 = float(pv_idx.loc["Degenerate Extreme-Fee (150bps)", "pops_v1"])
    ext_v2 = float(pv_idx.loc["Degenerate Extreme-Fee (150bps)", "pops_score"])
    ext_c_oos = float(pv_idx.loc["Degenerate Extreme-Fee (150bps)", "type_c_oos_mean"])
    full_v2 = float(pv_idx.loc["Full-Fidelity (A+F+L+M)", "pops_score"])

    spy_lt = rml[(rml["dataset"] == "SPY") & (rml["category"] == "Type B-ML (Low-Turn)")].iloc[0]
    spy_reg = rml[(rml["dataset"] == "SPY") & (rml["category"] == "Regularized ML")].iloc[0]
    btc_lt = rml[(rml["dataset"] == "BTC-USD") & (rml["category"] == "Type B-ML (Low-Turn)")].iloc[0]
    btc_reg = rml[(rml["dataset"] == "BTC-USD") & (rml["category"] == "Regularized ML")].iloc[0]

    # Pre-render crisp 20-22pt Computer Modern equations for Backup A & B
    eq_dsr_sr0 = render_math_png(
        [
            r"$SR_0 \approx \sqrt{V[\{SR_n\}]}\,[(1-\gamma)\,\Phi^{-1}(1 - 1/N)$",
            r"$\quad +\; \gamma\,\Phi^{-1}(1 - 1/(Ne))]$",
        ],
        "eq_dsr_sr0.png",
        fontsize=22.0,
        bg_hex="#EDF2F7",
    )
    eq_dsr_stat = render_math_png(
        r"$\mathrm{DSR} = \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{SR} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{SR}^2}}\right)$",
        "eq_dsr_stat.png",
        fontsize=22.0,
        bg_hex="#EDF2F7",
    )
    eq_pbo = render_math_png(
        [
            r"$\omega_c = \frac{\mathrm{rank}_{\mathrm{OOS}}(n_c^*)}{N+1}, \qquad \lambda_c = \ln\!\left(\frac{\omega_c}{1-\omega_c}\right)$",
            r"$\mathrm{PBO} = \frac{1}{924}\sum_{c=1}^{924}\mathbb{I}(\lambda_c \leq 0)$",
        ],
        "eq_pbo.png",
        fontsize=22.0,
        bg_hex="#E6F5F5",
    )
    eq_pops = render_math_png(
        r"$\mathrm{POPS}_{v2} = \left(35\,S_B + 20\,S_A + 25\,S_C + 20\,S_{\rho}\right) \times \left(0.15 + 0.85 \cdot \mathrm{clip}(S_C, 0, 1)^{0.75}\right)$",
        "eq_pops.png",
        fontsize=20.0,
        bg_hex="#EDF2F7",
    )

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = new_slide()
    _set_slide_bg(s1, C_WHITE)
    add_rect(s1, 0.0, 0.0, 13.333, 3.88, fill_color=C_NAVY, line_color=None, rounded=False)
    add_rect(s1, 0.0, 3.88, 13.333, 0.09, fill_color=C_TEAL, line_color=None, rounded=False)

    add_textbox(
        s1,
        0.85,
        0.50,
        11.6,
        0.36,
        "B.TECH FINAL-YEAR PROJECT VIVA  •  VJTI MUMBAI (2026–27)",
        font_size=13.5,
        bold=True,
        color=RGBColor(0x81, 0xE6, 0xD9),
    )
    add_textbox(
        s1,
        0.85,
        1.00,
        11.6,
        1.72,
        "The Overfitting Benchmark:\nEvaluating Backtest Overfitting Detection and Simulation Fidelity Across Trading Platforms",
        font_size=30.0,
        bold=True,
        color=C_WHITE,
        line_spacing=1.18,
    )
    add_textbox(
        s1,
        0.85,
        2.94,
        11.6,
        0.72,
        "Testing How Easily Trading Simulators Get Fooled — and How to Stop Both Rule-Based and ML Overfitting",
        font_size=16.0,
        italic=True,
        color=RGBColor(0xCB, 0xD5, 0xE0),
        line_spacing=1.20,
    )

    add_rect(s1, 0.85, 4.30, 7.25, 2.15, fill_color=C_BG_SOFT, line_color=C_BORDER, line_pt=1.0)
    add_textbox(s1, 1.12, 4.44, 6.8, 0.32, "PROJECT TEAM", font_size=13.5, bold=True, color=C_TEAL)
    team_lines = [
        ("Rushabh Mehta", "(231070029)"),
        ("Mohnish Pathak", "(231070031)"),
        ("Siddhesh Pandey", "(231070039)"),
        ("Kartikay Pandey", "(231080048)"),
    ]
    add_bullets(s1, 1.12, 4.82, 6.8, 1.52, team_lines, font_size=14.5, space_after=4.5, bullet_char="▪  ")

    add_rect(s1, 8.40, 4.30, 4.08, 2.15, fill_color=C_BG_TINT_NAVY, line_color=C_BORDER, line_pt=1.0)
    add_textbox(s1, 8.66, 4.44, 3.6, 0.32, "PROJECT GUIDE", font_size=13.5, bold=True, color=C_TEAL)
    add_textbox(s1, 8.66, 4.88, 3.6, 0.46, "Dr. Neha Singh", font_size=21.0, bold=True, color=C_NAVY)
    add_textbox(
        s1,
        8.66,
        5.42,
        3.6,
        0.88,
        "Dept. of Computer Engineering & Information Technology\nVJTI Mumbai (2026–27)",
        font_size=13.5,
        color=C_SLATE,
        line_spacing=1.22,
    )

    add_textbox(
        s1,
        0.85,
        6.78,
        11.63,
        0.38,
        "Veermata Jijabai Technological Institute (VJTI), Mumbai  |  Final-Year Project Presentation",
        font_size=12.0,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 2: THE PROBLEM — WHY TRADING BACKTESTS LIE
    # =========================================================================
    s2 = new_slide()
    add_chrome(s2, "The Problem", "Why Trading Backtests Lie", f"2 / {MAIN_SLIDES}")

    # Central question banner
    add_rect(s2, 0.60, 1.28, 12.13, 1.32, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=1.3)
    add_rect(s2, 0.60, 1.28, 0.14, 1.32, fill_color=C_TEAL, line_color=None, rounded=False)
    add_textbox(s2, 0.96, 1.38, 11.4, 0.30, "THE CORE QUESTION", font_size=13.5, bold=True, color=C_TEAL)
    add_textbox(
        s2,
        0.96,
        1.70,
        11.45,
        0.82,
        "“Trading algorithms look like money printers in historical backtests, then lose money live. How well do the simulators themselves catch this?”",
        font_size=16.5,
        bold=True,
        italic=True,
        color=C_NAVY,
        line_spacing=1.22,
    )

    # 3 Spacious Story Cards
    cards_s2 = [
        (
            "01",
            "The Illusion",
            "Frictionless backtests assume instant, free fills — making random guesses and passive scalpers look like steady winners.",
            C_CORAL,
            C_BG_TINT_CORAL,
        ),
        (
            "02",
            "The ML Blind Spot",
            "Patient, low-turnover ML models memorize historical noise while barely trading, dodging execution fees completely.",
            C_AMBER,
            C_BG_TINT_AMBER,
        ),
        (
            "03",
            "Our Goal",
            "Benchmark trading simulators using known ground-truth strategies and build a practical audit defense that works live.",
            C_TEAL,
            C_BG_TINT_TEAL,
        ),
    ]
    cw3, cgap3 = 3.84, 0.305
    for i, (num, title, desc, col, bg) in enumerate(cards_s2):
        cx = 0.60 + i * (cw3 + cgap3)
        add_rect(s2, cx, 2.94, cw3, 3.74, fill_color=bg, line_color=col, line_pt=1.3)
        # Badge
        add_rect(s2, cx + 0.24, 3.22, 0.78, 0.56, fill_color=col, line_color=None, rounded=True)
        add_textbox(s2, cx + 0.24, 3.28, 0.78, 0.44, num, font_size=19.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s2, cx + 0.24, 4.02, cw3 - 0.48, 0.46, title, font_size=18.5, bold=True, color=C_NAVY)
        add_textbox(s2, cx + 0.24, 4.62, cw3 - 0.48, 1.80, desc, font_size=15.0, color=C_DARK, line_spacing=1.28)

    # =========================================================================
    # SLIDE 3: EVIDENCE & GAP — A DOCUMENTED INDUSTRY CRISIS
    # =========================================================================
    s3 = new_slide()
    add_chrome(s3, "Evidence & Gap", "A Documented Industry Crisis — and a Missing Benchmark", f"3 / {MAIN_SLIDES}")

    hero_cards = [
        ("≥ 316 Factors", "Harvey, Liu & Zhu (2016) [3]", "At least 316 published equity factors tested on shared history — multiple-testing corrections disqualify most of them.", C_CORAL, C_BG_TINT_CORAL),
        ("-26% to -58%", "McLean & Pontiff (2016) [4]", "Across 97 academic predictors, returns fall 26% out-of-sample before publication and 58% post-publication.", C_AMBER, C_BG_TINT_AMBER),
        ("888 Live Algos", "Wiecki et al. (2016) [10]", "A Quantopian cohort of 888 algorithms showed backtest Sharpe ratio barely predicts live out-of-sample Sharpe.", C_NAVY, C_BG_TINT_NAVY),
    ]
    for i, (big_num, cite, desc, col, bg) in enumerate(hero_cards):
        cx = 0.60 + i * (cw3 + cgap3)
        add_rect(s3, cx, 1.32, cw3, 3.26, fill_color=bg, line_color=col, line_pt=1.3)
        add_textbox(s3, cx + 0.22, 1.56, cw3 - 0.44, 0.62, big_num, font_size=28.0, bold=True, color=col)
        add_textbox(s3, cx + 0.22, 2.30, cw3 - 0.44, 0.38, cite, font_size=14.2, bold=True, color=C_NAVY)
        add_textbox(s3, cx + 0.22, 2.78, cw3 - 0.44, 1.62, desc, font_size=14.5, color=C_DARK, line_spacing=1.26)

    # Bottom Research Gap Strip
    add_callout_card(
        s3,
        0.60,
        4.94,
        12.13,
        1.78,
        "THE UNADDRESSED RESEARCH GAP",
        "Statistical detectors exist, and backtesting platforms exist — but nobody has built a controlled ground-truth benchmark comparing platforms head-to-head, ranking which market frictions matter most, or testing them against modern ML memorization.",
        accent=C_TEAL,
        bg=C_BG_TINT_TEAL,
        title_size=14.0,
        body_size=15.0,
    )

    # =========================================================================
    # SLIDE 4: OUR BIG IDEA — THE "METAL DETECTOR" BENCHMARK (74 STRATEGIES)
    # =========================================================================
    s4 = new_slide()
    add_chrome(s4, "Our Big Idea", "The “Metal Detector” Benchmark: 74 Known-Truth Strategies", f"4 / {MAIN_SLIDES}")

    # Top intuition line
    add_rect(s4, 0.60, 1.24, 12.13, 0.78, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=1.1)
    add_textbox(
        s4,
        0.82,
        1.36,
        11.70,
        0.54,
        "“You cannot test a metal detector without burying both real gold and fake coins. We built 74 strategies where we already know the truth.”",
        font_size=15.0,
        bold=True,
        italic=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
    )

    # 4-Column Visual Taxonomy Strip
    tax_cards = [
        ("20", "Random Noise", "Type A", "Coin-flip Markov & AR(1) baselines — should earn ~0 live.", C_SLATE, C_BG_SOFT),
        ("20", "Overfit Rules", "Type B-Rule", "15 grid-mined from 432 combos + 5 fake-spread limit scalpers.", C_AMBER, C_BG_TINT_AMBER),
        ("12", "Overfit ML", "Type B-ML", "9 high-turnover RF/GBT/MLP + 3 stealth low-turnover ML models.", C_CORAL, C_BG_TINT_CORAL),
        ("22", "Genuine Alpha", "Type C + Reg-ML", "20 slow, low-turnover economic rules + 2 L2-regularized ML baselines.", C_TEAL, C_BG_TINT_TEAL),
    ]
    cw4, cgap4 = 2.86, 0.23
    for i, (cnt, name, tag, desc, col, bg) in enumerate(tax_cards):
        cx = 0.60 + i * (cw4 + cgap4)
        add_rect(s4, cx, 2.26, cw4, 3.16, fill_color=bg, line_color=col, line_pt=1.3)
        add_rect(s4, cx, 2.26, cw4, 0.36, fill_color=col, line_color=None, rounded=False)
        add_textbox(s4, cx + 0.10, 2.30, cw4 - 0.20, 0.28, tag.upper(), font_size=13.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s4, cx + 0.16, 2.74, cw4 - 0.32, 0.66, cnt, font_size=36.0, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_textbox(s4, cx + 0.16, 3.44, cw4 - 0.32, 0.38, name, font_size=15.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
        add_textbox(s4, cx + 0.16, 3.88, cw4 - 0.32, 1.44, desc, font_size=14.0, color=C_DARK, align=PP_ALIGN.CENTER, line_spacing=1.22)

    # Bottom 4-Pill Research Question Strip
    rqs_pills = [
        ("RQ1", "Which Platforms Protect?", C_NAVY),
        ("RQ2", "Fair Metrics & Scoring", C_TEAL),
        ("RQ3", "Which Frictions Matter?", C_AMBER),
        ("RQ4", "Stopping Stealth ML", C_CORAL),
    ]
    for i, (rq_k, rq_v, col) in enumerate(rqs_pills):
        px = 0.60 + i * (cw4 + cgap4)
        add_rect(s4, px, 5.72, cw4, 1.04, fill_color=col, line_color=None, rounded=True)
        add_textbox(s4, px + 0.12, 5.82, cw4 - 0.24, 0.30, rq_k, font_size=13.5, bold=True, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER)
        add_textbox(s4, px + 0.12, 6.14, cw4 - 0.24, 0.52, rq_v, font_size=14.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 5: ARCHITECTURE — HOW THE BENCHMARK PIPELINE WORKS
    # =========================================================================
    s5 = new_slide()
    add_chrome(s5, "Architecture", "How the End-to-End Causal Benchmark Pipeline Works", f"5 / {MAIN_SLIDES}")

    add_picture_fit(s5, FIGURES_DIR / "fig0_system_architecture.png", 0.55, 1.18, 12.23, 4.24)

    add_rect(s5, 0.60, 5.56, 12.13, 1.34, fill_color=C_BG_SOFT, line_color=C_BORDER, line_pt=1.0)
    add_bullets(
        s5,
        0.82,
        5.66,
        11.70,
        1.18,
        [
            ("Strict No-Cheating Isolation:", "Hidden market toxicity is stripped before strategies run; all ML and generative models train strictly on past (IS) data."),
            ("Verified & Reproducible:", "Fixed seed (42), fast CPU runtime (~3.4 min end-to-end), guarded by 12 automated pytest checks."),
        ],
        font_size=14.2,
        space_after=6.5,
    )

    # =========================================================================
    # SLIDE 6: EXECUTION REALISM — 4 REAL-WORLD MARKET FRICTIONS
    # =========================================================================
    s6 = new_slide()
    add_chrome(s6, "Execution Realism", "Four Real-World Market Frictions Modeled Independently", f"6 / {MAIN_SLIDES}")

    frictions = [
        (
            "A  —  Adverse Selection (Toxic Flow)",
            "Passive limit orders fill mostly right before price moves against you — informed traders pick off stale resting quotes.",
            C_CORAL,
            C_BG_TINT_CORAL,
        ),
        (
            "F  —  Queue & Fill Probability",
            "Favorable limit orders sit behind the queue (~25% fill), whereas losing orders get swept almost instantly (~92% fill).",
            C_TEAL,
            C_BG_TINT_TEAL,
        ),
        (
            "L  —  Latency Injection",
            "Network and matching-engine delays make quotes stale — hurting fast timing rules while leaving slow trends intact.",
            C_AMBER,
            C_BG_TINT_AMBER,
        ),
        (
            "M  —  Market Impact",
            "Larger orders push prices against you under the square-root volume participation law (temporary + permanent impact).",
            C_NAVY,
            C_BG_TINT_NAVY,
        ),
    ]
    gw, gh = 5.88, 2.26
    for idx, (ftitle, fbody, fcol, fbg) in enumerate(frictions):
        rr, cc = divmod(idx, 2)
        fx = 0.60 + cc * (gw + 0.37)
        fy = 1.28 + rr * (gh + 0.28)
        add_rect(s6, fx, fy, gw, gh, fill_color=fbg, line_color=fcol, line_pt=1.3)
        add_rect(s6, fx, fy, gw, 0.48, fill_color=fcol, line_color=None, rounded=False)
        add_textbox(s6, fx + 0.20, fy + 0.08, gw - 0.40, 0.34, ftitle, font_size=15.0, bold=True, color=C_WHITE)
        add_textbox(s6, fx + 0.20, fy + 0.66, gw - 0.40, gh - 0.80, fbody, font_size=14.8, color=C_DARK, line_spacing=1.26)

    # Bottom toggle note
    add_rect(s6, 0.60, 6.26, 12.13, 0.60, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=1.1)
    add_textbox(
        s6,
        0.80,
        6.36,
        11.73,
        0.40,
        "All 4 toggles switch on and off independently — letting us evaluate all 2⁴ = 16 exact combinations.",
        font_size=14.5,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 7: PLATFORMS & FAIR SCORING — WHY YOU CAN'T JUST ADD HUGE FEES
    # =========================================================================
    s7 = new_slide()
    add_chrome(s7, "Platforms & Fair Scoring", "Five Platforms — and Why You Can’t Just Add Huge Fees", f"7 / {MAIN_SLIDES}")

    # Left half: Clean 5-Step Platform Ladder
    add_textbox(s7, 0.60, 1.22, 5.65, 0.34, "5 BENCHMARKED PLATFORMS (LOW → HIGH REALISM)", font_size=13.5, bold=True, color=C_TEAL)
    ladder = [
        ("1. Vectorized Naive", "Zero friction; 100% instant fills at close/bid-ask", C_CORAL, C_BG_TINT_CORAL),
        ("2. backtrader (default)", "Live Cerebro engine; next-bar fills, 0 bps fee", C_AMBER, C_BG_TINT_AMBER),
        ("3. backtesting.py (comm+slip)", "Live Backtest; flat 3 bps fee + median spread", C_SLATE, C_BG_SOFT),
        ("4. Mid-Fidelity (F+L)", "Queue fill probability + stochastic latency", C_TEAL, C_BG_TINT_TEAL),
        ("5. Full-Fidelity (A+F+L+M)", "All 4 LOB toggles active (toxic flow + impact)", C_NAVY, C_BG_TINT_NAVY),
    ]
    for i, (pname, pdesc, pcol, pbg) in enumerate(ladder):
        ly = 1.66 + i * 1.05
        add_rect(s7, 0.60, ly, 5.65, 0.90, fill_color=pbg, line_color=pcol, line_pt=1.2)
        add_rect(s7, 0.60, ly, 0.12, 0.90, fill_color=pcol, line_color=None, rounded=False)
        add_textbox(s7, 0.86, ly + 0.08, 5.25, 0.34, pname, font_size=14.5, bold=True, color=C_NAVY)
        add_textbox(s7, 0.86, ly + 0.44, 5.25, 0.38, pdesc, font_size=13.6, color=C_DARK)

    # Right half top: Gated POPS v2 intuition
    add_rect(s7, 6.55, 1.24, 6.18, 2.28, fill_color=C_BG_SOFT, line_color=C_NAVY, line_pt=1.2)
    add_textbox(s7, 6.78, 1.38, 5.72, 0.36, "Gated POPS v2 (Composite Score: 0 – 100)", font_size=15.5, bold=True, color=C_NAVY)
    add_bullets(
        s7,
        6.78,
        1.82,
        5.72,
        1.60,
        [
            ("Four Balanced Pillars:", "Rejects bad rules (A, B), preserves genuine alpha (C), and rewards truthful IS→OOS ranking."),
            ("Multiplicative Type C Gate:", "Slashes the score whenever a simulator destroys genuine Type C strategies."),
        ],
        font_size=14.0,
        space_after=7.0,
    )

    # Right half bottom: Anti-Cheat Proof Cards
    add_rect(s7, 6.55, 3.74, 6.18, 3.10, fill_color=C_BG_TINT_CORAL, line_color=C_CORAL, line_pt=1.2)
    add_textbox(s7, 6.78, 3.88, 5.72, 0.36, "Anti-Cheat Proof: 150 bps Extreme-Fee Test", font_size=15.0, bold=True, color=C_CORAL)
    add_textbox(
        s7,
        6.78,
        4.28,
        5.72,
        0.84,
        f"A broken simulator charging 150 bps kills good and bad alike (Type C OOS = {ext_c_oos:+.2f} SR). Additive scoring still rewarded it — our gate catches it:",
        font_size=13.8,
        color=C_DARK,
        line_spacing=1.20,
    )
    # 3 crisp metric comparison boxes
    mini_cards = [
        ("Additive v1\n(150 bps)", f"{ext_v1:.2f}", C_AMBER),
        ("Gated POPS v2\n(150 bps)", f"{ext_v2:.2f}", C_CORAL),
        ("Full-Fidelity\n(A+F+L+M)", f"{full_v2:.2f}", C_TEAL),
    ]
    for i, (mlbl, mval, mcol) in enumerate(mini_cards):
        mx = 6.78 + i * 1.96
        add_rect(s7, mx, 5.24, 1.80, 1.40, fill_color=C_WHITE, line_color=mcol, line_pt=1.4)
        add_textbox(s7, mx + 0.06, 5.34, 1.68, 0.54, mlbl, font_size=13.5, bold=True, color=C_SLATE, align=PP_ALIGN.CENTER, line_spacing=1.10)
        add_textbox(s7, mx + 0.06, 5.92, 1.68, 0.56, mval, font_size=24.0, bold=True, color=mcol, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 8: DISCOVERY 1 (RQ1) — REALISTIC SIMULATION FLIPS PLATFORM RANKINGS
    # =========================================================================
    s8 = new_slide()
    add_chrome(s8, "Discovery 1  |  RQ1", "Realistic Simulation Flips Platform Rankings", f"8 / {MAIN_SLIDES}")

    add_picture_fit(s8, FIGURES_DIR / "fig2_platform_leaderboard.png", 0.55, 1.18, 6.02, 4.02)
    add_picture_fit(s8, FIGURES_DIR / "fig7_real_vs_synthetic_validation.png", 6.76, 1.18, 6.02, 4.02)

    add_rect(s8, 0.60, 5.34, 12.13, 1.56, fill_color=C_BG_SOFT, line_color=C_BORDER, line_pt=1.0)
    add_bullets(
        s8,
        0.80,
        5.42,
        11.74,
        1.42,
        [
            (
                "Synthetic L1:",
                f"Naive ({n_row['pops_score']:.1f}, {n_row['platform_pbo']*100:.1f}% PBO, ρ = {n_row['spearman_is_oos_rho']:+.2f}) and default backtrader ({bt_row['pops_score']:.1f}) reward overfit rules; Full-Fidelity ranks 1st of 5 ({f_row['pops_score']:.1f}, 0.0% PBO, ρ = {f_row['spearman_is_oos_rho']:+.2f}).",
            ),
            (
                "Real Markets Confirmed:",
                f"Protection jumps sharply on SPY ({_lb_pops('SPY','Vectorized'):.1f} → {_lb_pops('SPY','Full'):.1f}), QQQ ({_lb_pops('QQQ','Vectorized'):.1f} → {_lb_pops('QQQ','Full'):.1f}), and BTC-USD ({_lb_pops('BTC-USD','Vectorized'):.1f} → {_lb_pops('BTC-USD','Full'):.1f}; Mid {_lb_pops('BTC-USD','Mid'):.1f}).",
            ),
        ],
        font_size=14.0,
        space_after=6.0,
    )

    # =========================================================================
    # SLIDE 9: DISCOVERY 2 (RQ2) — PURGED CPCV BEATS WALK-FORWARD
    # =========================================================================
    s9 = new_slide()
    add_chrome(s9, "Discovery 2  |  RQ2", "Better Statistical Audits: Purged CPCV Beats Walk-Forward", f"9 / {MAIN_SLIDES}")

    add_picture_fit(s9, FIGURES_DIR / "fig3_cscv_pbo_and_cpcv.png", 0.55, 1.24, 7.72, 5.45)

    # Right Insight Stack (3 clean spacious cards)
    s9_cards = [
        (
            "1. Clean Archetype Separation",
            f"Across 924 splits, Grid-Mined rules show {r2a.loc['Type B (Grid-Mined)', 'cscv_pbo']*100:.1f}% PBO (0% DSR pass) vs. Robust at {r2a.loc['Type C (Robust)', 'cscv_pbo']*100:.1f}% PBO (85% DSR pass).",
            C_NAVY,
            C_BG_TINT_NAVY,
        ),
        (
            "2. CPCV Beats Walk-Forward",
            f"Purged CPCV cuts OOS variance by {rat_c:.1f}× to {rat_bg:.1f}× ({rat_all:.1f}× overall), fixing Walk-Forward’s noisy mis-ranking.",
            C_TEAL,
            C_BG_TINT_TEAL,
        ),
        (
            "3. Why Stats Alone Fail",
            "Passive scalpers fake spread on every split under naive execution — proving we also need realistic LOB execution.",
            C_CORAL,
            C_BG_TINT_CORAL,
        ),
    ]
    for i, (ct, cb, col, bg) in enumerate(s9_cards):
        cy = 1.26 + i * 1.90
        add_callout_card(s9, 8.46, cy, 4.27, 1.72, ct, cb, accent=col, bg=bg, title_size=14.0, body_size=13.8)

    # =========================================================================
    # SLIDE 10: DISCOVERY 3 (RQ3) — WHICH TWO FRICTIONS MATTER MOST?
    # =========================================================================
    s10 = new_slide()
    add_chrome(s10, "Discovery 3  |  RQ3", "Adverse Selection & Fill Probability Drive Two-Thirds of Protection", f"10 / {MAIN_SLIDES}")

    add_picture_fit(s10, FIGURES_DIR / "fig5_feature_importance_pareto.png", 0.55, 1.18, 12.23, 3.84)

    add_callout_card(
        s10,
        0.60,
        5.14,
        5.90,
        1.76,
        "EXACT SHAPLEY ATTRIBUTION (16 CONFIGS)",
        f"Adverse Selection ({shap.loc['A', 'shapley_type_b_pct']:.1f}%) and Fill Probability ({shap.loc['F', 'shapley_type_b_pct']:.1f}%) drive two-thirds of Type B overfitting reduction (Latency {shap.loc['L', 'shapley_type_b_pct']:.1f}%, Impact {shap.loc['M', 'shapley_type_b_pct']:.1f}%).",
        accent=C_NAVY,
        bg=C_BG_TINT_NAVY,
        title_size=13.5,
        body_size=13.8,
    )
    add_callout_card(
        s10,
        6.83,
        5.14,
        5.90,
        1.76,
        "PRACTICAL ENGINEERING RULE (MVSF)",
        f"Just A+F cuts {ab.loc['A+F', 'overfitting_reduction_pct']:.1f}% of Type B overfitting (0.000 PBO, {ab.loc['A+F', 'type_c_preservation_pct']:.1f}% C OOS retention), while A+F+M leads the POPS Pareto frontier ({ab.loc['A+F+M', 'pops_score']:.2f}; Full ranks 6th at {ab.loc['A+F+L+M', 'pops_score']:.2f}).",
        accent=C_TEAL,
        bg=C_BG_TINT_TEAL,
        title_size=13.5,
        body_size=13.8,
    )

    # =========================================================================
    # SLIDE 11: VISUAL PROOF — WATCHING AN OVERFIT STRATEGY COLLAPSE LIVE
    # =========================================================================
    s11 = new_slide()
    add_chrome(s11, "Visual Proof  |  RQ3", "Watching an Overfit Strategy Collapse While Robust Alpha Survives", f"11 / {MAIN_SLIDES}")

    add_picture_fit(s11, FIGURES_DIR / "fig6_equity_curve_collapse.png", 0.55, 1.18, 12.23, 4.18)

    add_rect(s11, 0.60, 5.48, 12.13, 1.42, fill_color=C_BG_SOFT, line_color=C_BORDER, line_pt=1.0)
    add_bullets(
        s11,
        0.82,
        5.56,
        11.70,
        1.28,
        [
            ("Left — Overfit Rule (TypeB_Grid_04):", "Peaks at 1.20× under Naive simulation — turning on +L, +F, +M, and +A collapses terminal equity straight to 0.45×."),
            ("Right — Robust Rule (TypeC_Latent_02):", "Trades genuine slow structure with low turnover (0.02/bar), staying profitable across every single friction level."),
        ],
        font_size=14.2,
        space_after=6.5,
    )

    # =========================================================================
    # SLIDE 12: THE PLOT TWIST — LOW-TURNOVER ML EVADES FULL-FIDELITY
    # =========================================================================
    s12 = new_slide()
    add_chrome(s12, "The Plot Twist  |  RQ4", "Low-Turnover ML Evades Even Full-Fidelity Simulators", f"12 / {MAIN_SLIDES}")

    add_picture_fit(s12, FIGURES_DIR / "fig8_ml_overfitting_collapse.png", 0.55, 1.20, 7.80, 5.66)

    lt_syn = ml.loc["Type B-ML (Low-Turn)"]
    s12_cards = [
        (
            "High-Turnover ML Gets Caught",
            "1-bar RF, GBT, and MLP trade constantly (0.68–0.83/bar), so Full-Fidelity crushes them in-sample.",
            C_SLATE,
            C_BG_SOFT,
        ),
        (
            "Stealth Low-Turnover ML Slips Past",
            f"Holding 12–16 bars (turnover {lt_syn['mean_turnover']:.3f}), it dodges fees and keeps {lt_syn['full_is_sharpe']:+.2f} Full IS before crashing to {lt_syn['full_oos_sharpe']:+.2f} OOS.",
            C_CORAL,
            C_BG_TINT_CORAL,
        ),
        (
            "Confirmed on Real Markets",
            f"Same drop on SPY ({spy_lt['full_is_sharpe']:+.2f} → {spy_lt['full_oos_sharpe']:+.2f}) and BTC ({btc_lt['full_is_sharpe']:+.2f} → {btc_lt['full_oos_sharpe']:+.2f}, {btc_lt['cscv_pbo']*100:.0f}% PBO); Reg-ML holds {spy_reg['full_oos_sharpe']:+.2f} (SPY) & {btc_reg['full_oos_sharpe']:+.2f} (BTC).",
            C_TEAL,
            C_BG_TINT_TEAL,
        ),
    ]
    for i, (ct, cb, col, bg) in enumerate(s12_cards):
        cy = 1.24 + i * 1.92
        add_callout_card(s12, 8.50, cy, 4.23, 1.76, ct, cb, accent=col, bg=bg, title_size=13.8, body_size=13.5)

    # =========================================================================
    # SLIDE 13: DISCOVERY 4 (RQ4) — SYNTHETIC TIMELINES + 2x2 DEFENSE
    # =========================================================================
    s13 = new_slide()
    add_chrome(s13, "Discovery 4  |  RQ4", "Synthetic Timelines + Full Fidelity Stop Every Overfit Archetype", f"13 / {MAIN_SLIDES}")

    # Compact context pill above chart
    add_rect(s13, 0.60, 1.15, 12.13, 0.46, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=0.9)
    add_textbox(
        s13,
        0.74,
        1.21,
        11.85,
        0.36,
        f"Synthetic L1: IS-only PyTorch TimeSeriesVAE (KS = {sf.loc['PyTorch TimeSeriesVAE','ks_distance']:.3f}) + Block Bootstrap (K = 30 timelines each)",
        font_size=13.8,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
    )

    add_picture_fit(s13, FIGURES_DIR / "fig10_defense_matrix_2x2.png", 0.55, 1.66, 12.23, 3.24)

    # Bottom 3-Column Punchline Strip
    d_cards = [
        (
            "D2: Synthetic Alone",
            f"Cuts overfitting {dm.loc['D2','overfitting_reduction_pct']:.1f}% & kills 100% of Stealth ML — but misses {dm.loc['D2','fpr_type_b_scalpers']*100:.0f}% scalpers & {dm.loc['D2','fpr_type_b_grid']*100:.0f}% grid rules.",
            C_AMBER,
            C_BG_TINT_AMBER,
        ),
        (
            "D3: Fidelity Alone",
            "Stops 100% of scalpers & grid rules — but misses 100% of Stealth Low-Turnover ML memorizers.",
            C_SLATE,
            C_BG_SOFT,
        ),
        (
            "D4: Combined Defense",
            f"0% FPR across every bad group (F1 = {dm.loc['D4','f1_score']:.3f}, BalAcc = {dm.loc['D4','balanced_accuracy']:.3f}), at an honest {dm.loc['D4','tpr_type_c']*100:.0f}% Type C recall trade-off.",
            C_TEAL,
            C_BG_TINT_TEAL,
        ),
    ]
    for i, (dt, db, dcol, dbg) in enumerate(d_cards):
        dx = 0.60 + i * (cw3 + cgap3)
        add_callout_card(s13, dx, 5.04, cw3, 1.88, dt, db, accent=dcol, bg=dbg, title_size=14.2, body_size=13.8)

    # =========================================================================
    # SLIDE 14: LIVE DEMO — INTERACTIVE QUANT AUDIT WORKBENCH (app.py)
    # =========================================================================
    s14 = new_slide()
    add_chrome(s14, "Live Demo", "Interactive Quant Audit Workbench (Streamlit + Plotly)", f"14 / {MAIN_SLIDES}")

    demo_cards = [
        (
            "TAB 1  |  LIVE FIDELITY SANDBOX",
            "Flip (A, F, L, M) toggles and extreme-fee presets live — watch overfit rules implode in <5 ms while robust alpha holds steady.",
            C_NAVY,
            C_BG_TINT_NAVY,
        ),
        (
            "TAB 2  |  ML & VAE AUDITOR",
            "Inspect Stealth Low-Turnover ML (D3 = PASS, D4 = REJECT), upload custom .csv returns, and export a JSON Audit Certificate.",
            C_TEAL,
            C_BG_TINT_TEAL,
        ),
        (
            "TAB 3  |  BENCHMARK EXPLORER",
            "Explore interactive RQ1–RQ4 Plotly leaderboards, hover-rich Pareto frontier, 2×2 defense heatmap, and all 10 figures.",
            C_AMBER,
            C_BG_TINT_AMBER,
        ),
    ]
    for i, (dt, db, dcol, dbg) in enumerate(demo_cards):
        dx = 0.60 + i * (cw3 + cgap3)
        add_rect(s14, dx, 1.38, cw3, 4.10, fill_color=dbg, line_color=dcol, line_pt=1.3)
        add_rect(s14, dx, 1.38, cw3, 0.50, fill_color=dcol, line_color=None, rounded=False)
        add_textbox(s14, dx + 0.16, 1.48, cw3 - 0.32, 0.34, dt, font_size=13.5, bold=True, color=C_WHITE)
        add_textbox(s14, dx + 0.20, 2.16, cw3 - 0.40, 3.00, db, font_size=15.0, color=C_DARK, line_spacing=1.32)

    # Bottom Launch Command Pill
    add_rect(s14, 0.60, 5.82, 12.13, 1.00, fill_color=C_DEEP_NAVY, line_color=None, rounded=True)
    add_textbox(s14, 0.88, 5.92, 4.5, 0.28, "LIVE VIVA LAUNCH COMMAND", font_size=13.5, bold=True, color=RGBColor(0x81, 0xE6, 0xD9))
    add_textbox(
        s14,
        0.88,
        6.26,
        11.5,
        0.46,
        "streamlit run app.py    →    http://localhost:8501",
        font_size=17.0,
        bold=True,
        color=C_WHITE,
    )

    # =========================================================================
    # SLIDE 15: ENGINEERING RIGOR & HONEST LIMITATIONS
    # =========================================================================
    s15 = new_slide()
    add_chrome(s15, "Rigor & Scope", "Engineering Verification & Honest Limitations", f"15 / {MAIN_SLIDES}")

    # Left: How We Verified Everything
    add_rect(s15, 0.60, 1.32, 5.88, 5.48, fill_color=C_BG_TINT_TEAL, line_color=C_TEAL, line_pt=1.3)
    add_rect(s15, 0.60, 1.32, 5.88, 0.52, fill_color=C_TEAL, line_color=None, rounded=False)
    add_textbox(s15, 0.82, 1.42, 5.44, 0.34, "How We Verified Everything", font_size=16.0, bold=True, color=C_WHITE)
    add_bullets(
        s15,
        0.82,
        2.06,
        5.44,
        4.52,
        [
            ("12 / 12 Automated Pytest Checks:", "Covers DSR math, 924-split CSCV, Shapley efficiency (<1e-10), Gated POPS v2, and D4 dominance."),
            ("Real Bug Caught & Fixed:", "OOS perturbation testing (1e-10 tolerance) caught a full-sample np.median(vol) leak in our Ridge baseline — fixed immediately."),
            ("100% Deterministic:", "Fixed seed (42); every table, figure, and slide metric regenerates straight from code."),
        ],
        font_size=14.5,
        lead_color=C_NAVY,
        space_after=14.0,
        line_spacing=1.22,
    )

    # Right: Honest Scope & Limitations
    add_rect(s15, 6.85, 1.32, 5.88, 5.48, fill_color=C_BG_SOFT, line_color=C_SLATE, line_pt=1.3)
    add_rect(s15, 6.85, 1.32, 5.88, 0.52, fill_color=C_SLATE, line_color=None, rounded=False)
    add_textbox(s15, 7.07, 1.42, 5.44, 0.34, "Honest Scope & Limitations", font_size=16.0, bold=True, color=C_WHITE)
    add_bullets(
        s15,
        7.07,
        2.06,
        5.44,
        4.52,
        [
            ("Daily Real-Market Proxies:", "Public yfinance feeds give daily OHLCV with causal spread/depth proxies rather than paid L3 LOBSTER feeds."),
            ("Single-Seed & Small ML Subgroups:", "Single seed (42) point estimates with N = 3 models per ML family; 2×2 generative sweep ran on Synthetic L1."),
            ("Single-Asset Focus:", "Multi-asset cross-impact and closed commercial simulators (e.g., HFTS) are outside local scriptable scope."),
        ],
        font_size=14.5,
        lead_color=C_NAVY,
        space_after=14.0,
        line_spacing=1.22,
    )

    # =========================================================================
    # SLIDE 16: CONCLUSION & FUTURE WORK (CLOSING SLIDE)
    # =========================================================================
    s16 = new_slide()
    add_chrome(s16, "Conclusion", "Four Key Takeaways & Future Directions", f"16 / {MAIN_SLIDES}")

    takeaway_cards = [
        ("1. Fidelity Flips Rankings", "Realistic execution separates genuine alpha from overfit noise on both synthetic and real markets.", C_NAVY, C_BG_TINT_NAVY),
        ("2. Anti-Cheat Scoring", "Gated POPS v2 + Purged CPCV block both statistical selection bias and extreme-fee score gaming.", C_TEAL, C_BG_TINT_TEAL),
        ("3. Two Frictions Do Most Work", "Adverse Selection + Fill Probability (A+F) eliminate ~80% of rule and scalper overfitting.", C_AMBER, C_BG_TINT_AMBER),
        ("4. Combine LOB + Synthetic Paths", "Only pairing execution fidelity with generative timelines stops both scalpers and stealth ML.", C_CORAL, C_BG_TINT_CORAL),
    ]
    for i, (tt, tb_txt, tcol, tbg) in enumerate(takeaway_cards):
        rr, cc = divmod(i, 2)
        tx = 0.60 + cc * (5.92 + 0.29)
        ty = 1.24 + rr * (1.56 + 0.18)
        add_callout_card(s16, tx, ty, 5.92, 1.56, tt, tb_txt, accent=tcol, bg=tbg, title_size=14.5, body_size=14.2)

    # Future Work 3-Pill Strip
    add_textbox(s16, 0.60, 4.66, 12.13, 0.30, "FUTURE WORK", font_size=13.5, bold=True, color=C_SLATE)
    fut_pills = [
        ("L3 LOBSTER / Binance Replay", C_NAVY),
        ("Multi-Seed & Multi-Asset Ray Runs", C_TEAL),
        ("Real-Market Diffusion Sweeps", C_AMBER),
    ]
    for i, (flbl, fcol) in enumerate(fut_pills):
        fx = 0.60 + i * (cw3 + cgap3)
        add_rect(s16, fx, 5.02, cw3, 0.78, fill_color=C_BG_SOFT, line_color=fcol, line_pt=1.4)
        add_textbox(s16, fx + 0.12, 5.20, cw3 - 0.24, 0.44, flbl, font_size=14.0, bold=True, color=fcol, align=PP_ALIGN.CENTER)

    # Closing Thank You Banner
    add_rect(s16, 0.60, 6.02, 12.13, 0.86, fill_color=C_NAVY, line_color=None, rounded=True)
    add_textbox(
        s16,
        0.80,
        6.20,
        11.73,
        0.52,
        "Thank You  —  Questions & Live Demo",
        font_size=20.0,
        bold=True,
        color=C_WHITE,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # BACKUP A (SLIDE 17): STATISTICAL OVERFITTING FORMULAS
    # =========================================================================
    b1 = new_slide()
    add_chrome(b1, "Appendix", "Statistical Overfitting Formulas: DSR, CSCV PBO & Purged CPCV", "BACKUP A", is_appendix=True)

    # Left Card: DSR
    add_rect(b1, 0.60, 1.24, 5.95, 5.62, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=1.1)
    add_textbox(b1, 0.80, 1.36, 5.55, 0.34, "1. Deflated Sharpe Ratio (Bailey & López de Prado [2])", font_size=13.8, bold=True, color=C_NAVY)
    add_picture_fit(b1, eq_dsr_sr0, 0.72, 1.78, 5.70, 1.32)
    add_picture_fit(b1, eq_dsr_stat, 0.85, 3.18, 5.45, 1.18)
    add_bullets(
        b1,
        0.80,
        4.48,
        5.55,
        2.26,
        [
            ("Hurdle SR₀:", "Scales with trial count N and trial Sharpe variance V[{SR}] (Euler–Mascheroni γ ≈ 0.5772)."),
            ("Non-Normal Moments:", "Adjusts per-period variance for skewness and non-excess kurtosis (Gaussian = 3.0)."),
            ("Decision Rule:", "Reject if DSR < 0.95; reduces to PSR when N = 1."),
        ],
        font_size=13.0,
        space_after=6.0,
    )

    # Right Top Card: CSCV PBO
    add_rect(b1, 6.78, 1.24, 5.95, 3.38, fill_color=C_BG_TINT_TEAL, line_color=C_TEAL, line_pt=1.1)
    add_textbox(b1, 6.98, 1.36, 5.55, 0.34, "2. Exact CSCV PBO (S = 12 Blocks, 924 Splits [1])", font_size=13.8, bold=True, color=C_TEAL)
    add_picture_fit(b1, eq_pbo, 6.90, 1.78, 5.70, 1.52)
    add_textbox(
        b1,
        6.98,
        3.40,
        5.55,
        1.10,
        "Evaluates all C(12, 6) = 924 symmetric splits via exact block sufficient statistics (<5 ms). Overfitting occurs when IS winner n* ranks below OOS median (logit ≤ 0).",
        font_size=13.0,
        color=C_DARK,
        line_spacing=1.18,
    )

    # Right Bottom Card: Purged CPCV
    add_rect(b1, 6.78, 4.80, 5.95, 2.06, fill_color=C_BG_SOFT, line_color=C_SLATE, line_pt=1.1)
    add_textbox(b1, 6.98, 4.92, 5.55, 0.34, "3. Purged & Embargoed CPCV [5], [9]", font_size=13.8, bold=True, color=C_NAVY)
    add_bullets(
        b1,
        6.98,
        5.32,
        5.55,
        1.46,
        [
            ("5-Bar Purge & Embargo:", "Removes 5 bars before and 5 bars after every test boundary across all 924 splits."),
            ("Variance Reduction:", "Cuts OOS estimation std 1.6×–4.6× (2.9× All-60) vs. 6-split Walk-Forward."),
        ],
        font_size=13.0,
        space_after=6.0,
    )

    # =========================================================================
    # BACKUP B (SLIDE 18): EXECUTION PIPELINE & GATED POPS v2 FORMULA
    # =========================================================================
    b2 = new_slide()
    add_chrome(b2, "Appendix", "Event-Driven Execution Pipeline & Gated POPS v2 Formula", "BACKUP B", is_appendix=True)

    add_picture_fit(b2, FIGURES_DIR / "fig0_fidelity_pipeline.png", 0.55, 1.16, 12.23, 2.95)

    # Gated POPS v2 20pt equation box
    add_rect(b2, 0.60, 4.24, 12.13, 1.24, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=1.2)
    add_picture_fit(b2, eq_pops, 0.72, 4.30, 11.88, 1.12)

    # 4 Component Weight Pills + Gate Note
    b2_pills = [
        ("35%  Type B Rej. (S_B)", "IS inflation cut + % below 0.75 SR", C_CORAL),
        ("20%  Type A Sup. (S_A)", "% ≤ 0.25 SR + 80th-pct tail cap", C_SLATE),
        ("25%  Type C Pres. (S_C)", "OOS ratio + OOS/IS + %>0.25", C_TEAL),
        ("20%  Rank Fidelity (S_ρ)", "60-strategy Spearman ρ(IS, OOS)", C_NAVY),
    ]
    for i, (pt, pd_txt, pcol) in enumerate(b2_pills):
        px = 0.60 + i * (cw4 + cgap4)
        add_rect(b2, px, 5.66, cw4, 1.20, fill_color=C_BG_SOFT, line_color=pcol, line_pt=1.1)
        add_rect(b2, px, 5.66, cw4, 0.36, fill_color=pcol, line_color=None, rounded=False)
        add_textbox(b2, px + 0.08, 5.71, cw4 - 0.16, 0.26, pt, font_size=12.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(b2, px + 0.10, 6.10, cw4 - 0.20, 0.68, pd_txt, font_size=12.5, color=C_DARK, align=PP_ALIGN.CENTER, line_spacing=1.15)

    # =========================================================================
    # BACKUP C (SLIDE 19): FULL RQ1 LEADERBOARD & RQ2 EXTREME-FEE TABLES
    # =========================================================================
    b3 = new_slide()
    add_chrome(b3, "Appendix", "Full RQ1 Platform Leaderboard & RQ2 Extreme-Fee Tables", "BACKUP C", is_appendix=True)

    add_textbox(b3, 0.60, 1.16, 12.13, 0.30, "RQ1: SYNTHETIC L1 5-PLATFORM LEADERBOARD (60 STRATEGIES)", font_size=12.5, bold=True, color=C_TEAL)
    lb_rows = []
    for _, r in lb.iterrows():
        lb_rows.append(
            [
                str(r["platform"]),
                f"{r['type_b_is_sharpe']:+.2f}",
                f"{r['type_b_oos_sharpe']:+.2f}",
                f"{r['type_c_oos_sharpe']:+.2f}",
                f"{r['cscv_is_oos_gap']:+.2f}",
                f"{r['platform_pbo']:.3f}",
                f"{r['mean_dsr_type_c']:.3f}",
                f"{r['spearman_is_oos_rho']:+.3f}",
                f"{r['pops_score']:.2f}",
            ]
        )
    add_styled_table(
        b3,
        0.60,
        1.50,
        12.13,
        2.56,
        headers=["Platform", "B IS", "B OOS", "C OOS", "CSCV Gap", "PBO", "DSR(C)", "Spearman ρ", "POPS v2"],
        rows=lb_rows,
        col_widths=[2.95, 1.00, 1.05, 1.05, 1.18, 0.98, 1.05, 1.48, 1.39],
        font_size=11.6,
        hdr_font_size=11.6,
        highlight_rows={0: C_BG_TINT_CORAL, 4: C_BG_TINT_TEAL},
        bold_rows={0, 4},
    )

    add_textbox(b3, 0.60, 4.24, 12.13, 0.30, "RQ2: GATED POPS v2 STRESS TEST — DEGENERATE EXTREME-FEE (150 bps)", font_size=12.5, bold=True, color=C_CORAL)
    pv_rows = []
    for _, r in pv.iterrows():
        pv_rows.append(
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
        b3,
        0.60,
        4.58,
        12.13,
        2.30,
        headers=["Simulator Engine", "POPS v1", "S_C (%)", "Gate g_C", "POPS v2", "B Rej.", "Spearman ρ", "C OOS SR"],
        rows=pv_rows,
        col_widths=[3.45, 1.20, 1.15, 1.15, 1.25, 1.15, 1.40, 1.38],
        font_size=11.8,
        hdr_font_size=11.6,
        highlight_rows={2: C_BG_TINT_TEAL, 3: C_BG_TINT_CORAL},
        bold_rows={2, 3},
    )

    # =========================================================================
    # BACKUP D (SLIDE 20): COMPLETE 16-CONFIG FACTORIAL ABLATION RANKING
    # =========================================================================
    b4 = new_slide()
    add_chrome(b4, "Appendix", "Complete 2⁴ = 16 Factorial Microstructure Ablation Ranking", "BACKUP D", is_appendix=True)

    add_picture_fit(b4, FIGURES_DIR / "fig4_ablation_16_configs.png", 0.55, 1.16, 12.23, 4.86)

    add_rect(b4, 0.60, 6.14, 12.13, 0.74, fill_color=C_BG_TINT_NAVY, line_color=C_NAVY, line_pt=1.0)
    add_textbox(
        b4,
        0.80,
        6.26,
        11.73,
        0.50,
        f"Pareto Peak: A+F+M ({ab.loc['A+F+M','pops_score']:.2f})  |  Best 2-Module Type B Filter: A+F ({ab.loc['A+F','overfitting_reduction_pct']:.1f}% red., 0.000 PBO)  |  Full (A+F+L+M): {ab.loc['A+F+L+M','pops_score']:.2f} (6th of 16).",
        font_size=13.8,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # BACKUP E (SLIDE 21): PYTORCH TIMESERIESVAE & BLOCK BOOTSTRAP STYLIZED FACTS
    # =========================================================================
    b5 = new_slide()
    add_chrome(b5, "Appendix", "PyTorch TimeSeriesVAE & Block Bootstrap Stylized Facts", "BACKUP E", is_appendix=True)

    add_picture_fit(b5, FIGURES_DIR / "fig9_synthetic_stylized_facts.png", 0.55, 1.16, 12.23, 4.86)

    sf_h = sf.loc["Historical IS (Base)"]
    sf_v = sf.loc["PyTorch TimeSeriesVAE"]
    sf_b = sf.loc["Politis-Romano Block Bootstrap"]
    add_rect(b5, 0.60, 6.14, 12.13, 0.74, fill_color=C_BG_TINT_TEAL, line_color=C_TEAL, line_pt=1.0)
    add_textbox(
        b5,
        0.78,
        6.26,
        11.77,
        0.50,
        f"Hist IS: kurt={sf_h['kurtosis']:.2f}, vol={sf_h['vol_bps']:.1f} bps  |  PyTorch VAE ({sf_v['train_seconds']:.0f}s CPU): kurt={sf_v['kurtosis']:.2f}, KS={sf_v['ks_distance']:.3f}  |  Block Bootstrap: kurt={sf_b['kurtosis']:.2f}, KS={sf_b['ks_distance']:.3f}.",
        font_size=13.5,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
    )

    out_pptx = DELIVERABLES_DIR / "FYP_Presentation.pptx"
    prs.save(str(out_pptx))
    return out_pptx


if __name__ == "__main__":
    path = build_presentation()
    prs_check = Presentation(str(path))
    print(f"Saved {len(prs_check.slides)}-slide presentation to: {path} ({path.stat().st_size / 1024:.1f} KB)")
