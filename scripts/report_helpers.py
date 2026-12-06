"""Reusable python-docx styling, equation rendering, table formatting, and classic VJTI front-matter helpers."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR, OUTPUTS_DIR, TABLES_DIR

DELIVERABLES_DIR = OUTPUTS_DIR / "deliverables"
EQ_CACHE_DIR = DELIVERABLES_DIR / "_docx_eq_cache"
DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
EQ_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Classic Black-and-White VJTI Academic Palette
HEX_HDR_GRAY = "EDEDED"
HEX_WHITE = "FFFFFF"
HEX_BORDER = "444444"

RGB_BLACK = RGBColor(0x00, 0x00, 0x00)
RGB_DARK = RGBColor(0x00, 0x00, 0x00)
RGB_MUTED = RGBColor(0x33, 0x33, 0x33)

FONT_BODY = "Times New Roman"

STUDENTS: list[tuple[str, str]] = [
    ("Rushabh Mehta", "231070029"),
    ("Mohnish Pathak", "231070031"),
    ("Siddhesh Pandey", "231070039"),
    ("Kartikay Pandey", "231080048"),
]

_RICH_TOKEN_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\})")


# ---------------------------------------------------------------------------
# Rich Text Helper (Native Word XML Subscripts & Superscripts)
# ---------------------------------------------------------------------------


def add_rich_text(
    paragraph: Any,
    text: str,
    font_size: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = RGB_BLACK,
) -> None:
    """Emit runs with native Word XML subscripts (_{...}) and superscripts (^{...})."""
    if not text:
        return
    parts = _RICH_TOKEN_RE.split(text)
    for part in parts:
        if not part:
            continue
        is_sub = False
        is_sup = False
        content = part
        if part.startswith("_{") and part.endswith("}"):
            is_sub = True
            content = part[2:-1]
        elif part.startswith("^{") and part.endswith("}"):
            is_sup = True
            content = part[2:-1]

        run = paragraph.add_run(content)
        run.font.name = FONT_BODY
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
        if is_sub:
            run.font.subscript = True
        elif is_sup:
            run.font.superscript = True


# ---------------------------------------------------------------------------
# Document Initialization & Page Setup
# ---------------------------------------------------------------------------


def configure_section_a4(section: Any) -> None:
    """Apply A4 dimensions and VJTI binding margins (Left 1.25in, others 1.0in)."""
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Inches(1.25)
    section.right_margin = Inches(1.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.header_distance = Inches(0.45)
    section.footer_distance = Inches(0.45)


def init_document() -> Document:
    """Create and configure a classic black-and-white VJTI A4 Word Document."""
    doc = Document()
    configure_section_a4(doc.sections[0])

    # Auto-update PAGE fields when opened in Word
    settings_el = doc.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings_el.append(update_fields)

    # Normal body style: Times New Roman 12pt, 1.5 line spacing, justified, 6pt after
    normal = doc.styles["Normal"]
    normal.font.name = FONT_BODY
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGB_BLACK
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT_BODY)

    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)

    # Classic black VJTI Headings (16pt Chapter, 13pt Section, 12pt Subsection)
    h1 = doc.styles["Heading 1"]
    h1.font.name = FONT_BODY
    h1.font.size = Pt(16)
    h1.font.bold = True
    h1.font.color.rgb = RGB_BLACK
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.line_spacing = 1.15
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.page_break_before = True

    h2 = doc.styles["Heading 2"]
    h2.font.name = FONT_BODY
    h2.font.size = Pt(13)
    h2.font.bold = True
    h2.font.color.rgb = RGB_BLACK
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.line_spacing = 1.2
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    h3.font.name = FONT_BODY
    h3.font.size = Pt(12)
    h3.font.bold = True
    h3.font.color.rgb = RGB_BLACK
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.line_spacing = 1.2
    h3.paragraph_format.keep_with_next = True

    return doc


def _add_xml_field(paragraph: Any, field_instr: str, dirty: bool = True, font_size: float = 10.5) -> None:
    """Insert a native Word XML complex field (e.g., PAGE)."""
    run_begin = paragraph.add_run()
    run_begin.font.name = FONT_BODY
    run_begin.font.size = Pt(font_size)
    run_begin.font.color.rgb = RGB_BLACK
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    if dirty:
        fld_begin.set(qn("w:dirty"), "true")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    run_instr.font.name = FONT_BODY
    run_instr.font.size = Pt(font_size)
    run_instr.font.color.rgb = RGB_BLACK
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_instr} "
    run_instr._r.append(instr)

    run_sep = paragraph.add_run()
    run_sep.font.name = FONT_BODY
    run_sep.font.size = Pt(font_size)
    run_sep.font.color.rgb = RGB_BLACK
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_end = paragraph.add_run()
    run_end.font.name = FONT_BODY
    run_end.font.size = Pt(font_size)
    run_end.font.color.rgb = RGB_BLACK
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def start_main_body_section(doc: Document) -> None:
    """Start Chapter 1 section with no running header and centered Arabic page numbers starting at 1."""
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section_a4(sec)
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False

    # Reset page numbering to 1 (decimal)
    sectPr = sec._sectPr
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), "decimal")
    pgNumType.set(qn("w:start"), "1")
    sectPr.append(pgNumType)

    # Ensure header is completely empty (traditional VJTI thesis look)
    hp = sec.header.paragraphs[0]
    hp.text = ""

    # Centered PAGE number in footer
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(4)
    _add_xml_field(fp, "PAGE", dirty=True, font_size=10.5)


# ---------------------------------------------------------------------------
# Typography, Headings, Bullets, Equations, Figures & Tables
# ---------------------------------------------------------------------------


def _add_thin_rule(paragraph: Any, color_hex: str = "444444", sz: str = "6") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def add_chapter_heading(doc: Document, chapter_label: str, page_break: bool = True) -> Any:
    """Add a 16pt Bold Black Times New Roman chapter heading (no colored bar)."""
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.page_break_before = page_break
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_rich_text(p, chapter_label, font_size=16.0, bold=True, color=RGB_BLACK)
    return p


def add_section_heading(doc: Document, title: str) -> Any:
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_rich_text(p, title, font_size=13.0, bold=True, color=RGB_BLACK)
    return p


def add_subsection_heading(doc: Document, title: str) -> Any:
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_rich_text(p, title, font_size=12.0, bold=True, color=RGB_BLACK)
    return p


def add_para(
    doc: Document,
    text: str,
    bold_prefix: str = "",
    italic: bool = False,
    space_after: float = 6.0,
    font_size: float = 12.0,
    line_spacing: float = 1.5,
) -> Any:
    """Add a justified Times New Roman body paragraph supporting _{sub} and ^{sup}."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        add_rich_text(p, bold_prefix, font_size=font_size, bold=True, color=RGB_BLACK)
    if text:
        add_rich_text(p, text, font_size=font_size, bold=False, italic=italic, color=RGB_BLACK)
    return p


def add_bullet_list(doc: Document, items: list[tuple[str, str]], space_after: float = 4.0) -> None:
    """Add cleanly formatted bullet points with bold lead-ins and rich sub/superscripts."""
    for lead, body in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.4
        p.paragraph_format.space_after = Pt(space_after)
        if lead:
            add_rich_text(p, lead + (" " if body else ""), font_size=11.5, bold=True, color=RGB_BLACK)
        if body:
            add_rich_text(p, body, font_size=11.5, bold=False, color=RGB_BLACK)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_width_dxa(cell: Any, width_in: float) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcW")):
        tcPr.remove(existing)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(int(round(width_in * 1440))))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def _set_table_fixed_grid(table: Any, widths_in: list[float]) -> None:
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is not None:
        tblPr.remove(tblW)
    new_w = OxmlElement("w:tblW")
    new_w.set(qn("w:w"), str(int(round(sum(widths_in) * 1440))))
    new_w.set(qn("w:type"), "dxa")
    tblPr.append(new_w)

    layout = tblPr.find(qn("w:tblLayout"))
    if layout is not None:
        tblPr.remove(layout)
    new_layout = OxmlElement("w:tblLayout")
    new_layout.set(qn("w:type"), "fixed")
    tblPr.append(new_layout)

    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    tblGrid = OxmlElement("w:tblGrid")
    for w_in in widths_in:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_in * 1440))))
        tblGrid.append(gc)
    tblPr.addnext(tblGrid)


def _set_cell_margins(cell: Any, top: int = 75, bottom: int = 75, left: int = 85, right: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table: Any, color_hex: str = HEX_BORDER, sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _remove_table_borders(table: Any) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_in: list[float] | None = None,
    font_size: float = 9.0,
    bold_rows: set[int] | None = None,
    align_cols: list[WD_ALIGN_PARAGRAPH] | None = None,
) -> Any:
    """Insert a classic black-and-white academic table (#EDEDED header, #FFFFFF rows, #444444 borders)."""
    if caption:
        cap_p = doc.add_paragraph()
        cap_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cap_p.paragraph_format.space_before = Pt(8)
        cap_p.paragraph_format.space_after = Pt(4)
        cap_p.paragraph_format.line_spacing = 1.2
        cap_p.paragraph_format.keep_with_next = True
        add_rich_text(cap_p, caption, font_size=10.5, bold=True, color=RGB_BLACK)

    n_cols = len(headers)
    table = doc.add_table(rows=len(rows) + 1, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table, HEX_BORDER, sz="4")

    # Normalize column widths to 6.00 in usable A4 width
    if col_widths_in is None:
        widths = [6.00 / n_cols] * n_cols
    else:
        tot = sum(col_widths_in)
        widths = [6.00 * (w / tot) for w in col_widths_in]
    _set_table_fixed_grid(table, widths)

    # Header row with neutral #EDEDED shading, bold black text, tblHeader + cantSplit
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        _set_cell_width_dxa(cell, widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, HEX_HDR_GRAY)
        _set_cell_margins(cell, top=80, bottom=80, left=70, right=70)
        p = cell.paragraphs[0]
        p.alignment = align_cols[j] if align_cols else (WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT)
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_rich_text(p, htxt, font_size=min(9.5, font_size + 0.3), bold=True, color=RGB_BLACK)

    # Body rows: pure white #FFFFFF, thin #444444 borders, cantSplit
    for i, rvals in enumerate(rows):
        row_obj = table.rows[i + 1]
        r_trPr = row_obj._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        is_b = bool(bold_rows and i in bold_rows)

        for j, val in enumerate(rvals):
            cell = row_obj.cells[j]
            _set_cell_width_dxa(cell, widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, HEX_WHITE)
            _set_cell_margins(cell, top=60, bottom=60, left=70, right=70)
            p = cell.paragraphs[0]
            p.alignment = align_cols[j] if align_cols else (WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            add_rich_text(p, str(val), font_size=font_size, bold=is_b, color=RGB_BLACK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)
    sp.paragraph_format.line_spacing = 1.0
    return table


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.80) -> None:
    """Embed a 300-DPI figure centered at width_in with keep_with_next and bold black caption below."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.2
    add_rich_text(p_cap, caption, font_size=10.0, bold=True, color=RGB_BLACK)


def add_numbered_equation(
    doc: Document,
    latex_expr: str | list[str],
    eq_num: str,
    filename: str,
    fontsize: float = 15.0,
    max_width_in: float = 5.10,
) -> None:
    """Render a crisp 300-DPI serif mathtext equation (1 or 2 stacked lines) with zero clipping."""
    out_png = EQ_CACHE_DIR / filename
    lines = [latex_expr] if isinstance(latex_expr, str) else list(latex_expr)

    plt.rcParams["mathtext.fontset"] = "cm"
    fig_h = 0.70 if len(lines) == 1 else (0.52 * len(lines) + 0.14)
    fig = plt.figure(figsize=(10.5, fig_h), dpi=300)
    fig.patch.set_facecolor("white")

    if len(lines) == 1:
        fig.text(0.5, 0.5, lines[0], ha="center", va="center", fontsize=fontsize, color="#000000")
    else:
        n_l = len(lines)
        for idx, line_txt in enumerate(lines):
            y_pos = 0.75 - idx * (0.50 / max(n_l - 1, 1))
            fig.text(0.5, y_pos, line_txt, ha="center", va="center", fontsize=fontsize, color="#000000")

    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

    with Image.open(out_png) as im:
        pw, _ph = im.size
    nat_w_in = pw / 300.0
    # Never exceed 5.10 inches and never upscale above natural 300-DPI width
    draw_w = min(max_width_in, nat_w_in)

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _remove_table_borders(tbl)
    _set_table_fixed_grid(tbl, [5.30, 0.70])
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    _set_cell_width_dxa(c0, 5.30)
    _set_cell_width_dxa(c1, 0.70)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    _set_cell_margins(c0, top=40, bottom=40, left=15, right=15)
    _set_cell_margins(c1, top=40, bottom=40, left=5, right=15)

    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.line_spacing = 1.0
    p0.add_run().add_picture(str(out_png), width=Inches(draw_w))

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.0
    add_rich_text(p1, f"({eq_num})", font_size=11.0, bold=False, color=RGB_BLACK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)
    sp.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------------------
# Classic VJTI Institutional Front Matter Builders
# ---------------------------------------------------------------------------


def _centered_line(
    doc: Document,
    text: str,
    size: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = RGB_BLACK,
    space_before: float = 0.0,
    space_after: float = 6.0,
    line_spacing: float = 1.25,
) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    add_rich_text(p, text, font_size=size, bold=bold, italic=italic, color=color)
    return p


def _add_toc_entry(doc: Document, text: str, level: int = 0) -> None:
    """Add a clean plain-text indented Table of Contents line."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(4 if level == 0 else 1)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Inches(0.0 if level == 0 else (0.28 if level == 1 else 0.56))
    add_rich_text(
        p,
        text,
        font_size=11.0 if level == 0 else (10.5 if level == 1 else 10.0),
        bold=(level == 0),
        color=RGB_BLACK,
    )


def build_front_matter(doc: Document, tables: dict[str, pd.DataFrame]) -> None:
    """Build Title Page, Certificate, Approval Sheet, Declaration, Acknowledgement, Abstract, TOC, LOF, LOT, LOA."""
    lb = tables["rq1_lb"]
    pops = tables["rq2_pops"].set_index("engine")
    ab = tables["rq3_ab"].set_index("config")
    shap = tables["rq3_shap"].set_index("feature_code")
    dm = tables["rq4_dm"].set_index("quadrant")
    sf = tables["rq4_sf"].set_index("source")

    naive_pops = float(lb.iloc[0]["pops_score"])
    full_pops = float(lb.iloc[-1]["pops_score"])
    ext_pops_v1 = float(pops.loc["Degenerate Extreme-Fee (150bps)", "pops_v1"])
    ext_pops_v2 = float(pops.loc["Degenerate Extreme-Fee (150bps)", "pops_score"])
    af_red = float(ab.loc["A+F", "overfitting_reduction_pct"])
    af_ret = float(ab.loc["A+F", "type_c_preservation_pct"])
    afm_pops = float(ab.loc["A+F+M", "pops_score"])
    shap_a = float(shap.loc["A", "shapley_type_b_pct"])
    shap_f = float(shap.loc["F", "shapley_type_b_pct"])
    d2_red = float(dm.loc["D2", "overfitting_reduction_pct"])
    d2_scalp = float(dm.loc["D2", "fpr_type_b_scalpers"]) * 100.0
    d2_grid = float(dm.loc["D2", "fpr_type_b_grid"]) * 100.0
    d4_tpr = float(dm.loc["D4", "tpr_type_c"]) * 100.0
    d4_f1 = float(dm.loc["D4", "f1_score"])
    d4_bal = float(dm.loc["D4", "balanced_accuracy"])
    vae_ks = float(sf.loc["PyTorch TimeSeriesVAE", "ks_distance"])

    # ------------------------------------------------------------------
    # 1. TITLE PAGE (Classic Black-and-White VJTI Format)
    # ------------------------------------------------------------------
    _centered_line(doc, "VEERMATA JIJABAI TECHNOLOGICAL INSTITUTE (VJTI)", size=13.5, bold=True, space_before=12, space_after=2)
    _centered_line(doc, "MUMBAI — 400019, INDIA", size=11.0, bold=True, space_after=18)

    p_rule = doc.add_paragraph()
    p_rule.paragraph_format.space_after = Pt(22)
    _add_thin_rule(p_rule, "000000", sz="8")

    _centered_line(
        doc,
        "THE OVERFITTING BENCHMARK:\nEVALUATING BACKTEST OVERFITTING DETECTION AND SIMULATION FIDELITY ACROSS TRADING PLATFORMS",
        size=17.5,
        bold=True,
        space_before=14,
        space_after=18,
        line_spacing=1.35,
    )

    _centered_line(
        doc,
        "A project report submitted in partial fulfilment of the requirements\nfor the degree of",
        size=12.0,
        italic=True,
        space_before=12,
        space_after=8,
    )
    _centered_line(
        doc,
        "BACHELOR OF TECHNOLOGY\nin\nCOMPUTER ENGINEERING AND INFORMATION TECHNOLOGY",
        size=13.0,
        bold=True,
        space_after=24,
        line_spacing=1.3,
    )

    _centered_line(doc, "Submitted by", size=11.5, italic=True, space_after=8)
    for name, roll in STUDENTS:
        _centered_line(doc, f"{name}  :  {roll}", size=12.5, bold=True, space_after=3)

    _centered_line(doc, "Under the guidance of", size=11.5, italic=True, space_before=24, space_after=6)
    _centered_line(doc, "Dr. Neha Singh", size=14.0, bold=True, space_after=30)

    p_rule2 = doc.add_paragraph()
    p_rule2.paragraph_format.space_after = Pt(14)
    _add_thin_rule(p_rule2, "000000", sz="6")

    _centered_line(
        doc,
        "Department of Computer Engineering and Information Technology\nVeermata Jijabai Technological Institute (VJTI), Mumbai, India\nAcademic Year 2026–27",
        size=12.0,
        bold=True,
        space_after=6,
        line_spacing=1.35,
    )

    # ------------------------------------------------------------------
    # 2. CERTIFICATE PAGE
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "VEERMATA JIJABAI TECHNOLOGICAL INSTITUTE (VJTI)", size=13.5, bold=True, space_before=6, space_after=2)
    _centered_line(doc, "Department of Computer Engineering and Information Technology", size=12.0, bold=True, space_after=14)
    _centered_line(doc, "CERTIFICATE", size=16.0, bold=True, space_before=8, space_after=18)

    add_para(
        doc,
        "This is to certify that the Final Year Project report titled “The Overfitting Benchmark: Evaluating Backtest Overfitting Detection and Simulation Fidelity Across Trading Platforms” is a bonafide record of original engineering work carried out jointly by Rushabh Mehta (231070029), Mohnish Pathak (231070031), Siddhesh Pandey (231070039), and Kartikay Pandey (231080048) under my supervision in partial fulfilment of the requirements for the award of the degree of Bachelor of Technology in Computer Engineering and Information Technology at Veermata Jijabai Technological Institute (VJTI), Mumbai, during the academic year 2026–27.",
        space_after=12,
    )
    add_para(
        doc,
        "The methodology, software architecture, experimental simulations, statistical metrics, and empirical results reported in this work have been verified and have not been submitted elsewhere for the award of any other degree or diploma.",
        space_after=48,
    )

    sig_tbl = doc.add_table(rows=2, cols=3)
    sig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_tbl.autofit = False
    _remove_table_borders(sig_tbl)
    _set_table_fixed_grid(sig_tbl, [2.0, 2.0, 2.0])
    sig_entries = [
        ("__________________________", "Dr. Neha Singh\nProject Guide / Supervisor\nDept. of CE-IT, VJTI Mumbai"),
        ("__________________________", "Dr. V. B. Nikam\nHead of Department\nDept. of CE-IT, VJTI Mumbai"),
        ("__________________________", "Examiner\nExternal / Internal Panel\nVJTI Mumbai"),
    ]
    for j, (line_s, lbl_s) in enumerate(sig_entries):
        for r_i, txt in enumerate((line_s, lbl_s)):
            cell = sig_tbl.rows[r_i].cells[j]
            _set_cell_width_dxa(cell, 2.0)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.25
            add_rich_text(p, txt, font_size=10.5, bold=(r_i == 1), color=RGB_BLACK)

    add_para(doc, "", space_after=36)
    _centered_line(doc, "[ College Seal / Stamp ]", size=11.0, italic=True, color=RGB_MUTED, space_after=28)
    add_para(doc, "Place: Veermata Jijabai Technological Institute, Mumbai", space_after=4)
    add_para(doc, "Date: ___ / 12 / 2026", space_after=6)

    # ------------------------------------------------------------------
    # 3. APPROVAL SHEET
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "APPROVAL SHEET", size=16.0, bold=True, space_before=8, space_after=18)

    add_para(
        doc,
        "This project report titled “The Overfitting Benchmark: Evaluating Backtest Overfitting Detection and Simulation Fidelity Across Trading Platforms”, submitted by the following candidates of the Department of Computer Engineering and Information Technology, Veermata Jijabai Technological Institute (VJTI), Mumbai, is hereby approved for the award of the degree of Bachelor of Technology:",
        space_after=12,
    )

    add_styled_table(
        doc,
        caption="Candidates Submitting This Report",
        headers=["Sr. No.", "Student Name", "Registration / Roll Number", "Department"],
        rows=[[str(i + 1), nm, rl, "CE-IT, VJTI Mumbai"] for i, (nm, rl) in enumerate(STUDENTS)],
        col_widths_in=[0.7, 2.1, 1.7, 1.5],
        font_size=10.5,
        align_cols=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_para(doc, "", space_after=30)
    app_tbl = doc.add_table(rows=2, cols=2)
    app_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    app_tbl.autofit = False
    _remove_table_borders(app_tbl)
    _set_table_fixed_grid(app_tbl, [3.0, 3.0])
    for j, (line_s, lbl_s) in enumerate(
        [
            ("______________________________", "External Examiner\n(Signature with Name and Date)"),
            ("______________________________", "Dr. Neha Singh\nGuide / Supervisor\nDept. of CE-IT, VJTI Mumbai"),
        ]
    ):
        for r_i, txt in enumerate((line_s, lbl_s)):
            cell = app_tbl.rows[r_i].cells[j]
            _set_cell_width_dxa(cell, 3.0)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.25
            add_rich_text(p, txt, font_size=11.0, bold=(r_i == 1), color=RGB_BLACK)

    add_para(doc, "", space_after=30)
    _centered_line(doc, "[ College Seal / Stamp ]", size=11.0, italic=True, color=RGB_MUTED, space_after=18)
    add_para(doc, "Date: ___ / 12 / 2026", space_after=6)

    # ------------------------------------------------------------------
    # 4. DECLARATION
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "DECLARATION", size=16.0, bold=True, space_before=8, space_after=18)

    add_para(
        doc,
        "We hereby declare that the Final Year Project report titled “The Overfitting Benchmark: Evaluating Backtest Overfitting Detection and Simulation Fidelity Across Trading Platforms” is our original work carried out in the Department of Computer Engineering and Information Technology, Veermata Jijabai Technological Institute (VJTI), Mumbai, under the supervision of Dr. Neha Singh.",
        space_after=10,
    )
    add_para(
        doc,
        "We affirm that this report adheres strictly to academic integrity and anti-plagiarism standards. All third-party literature, statistical formulations, software libraries, and public market datasets have been explicitly cited and acknowledged. All quantitative results, tables, and figures presented in this report are generated directly from seeded executions of our benchmark codebase, and causal constraints have been checked through automated unit tests.",
        space_after=24,
    )

    decl_tbl = doc.add_table(rows=len(STUDENTS) + 1, cols=3)
    decl_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    decl_tbl.autofit = False
    _set_table_borders(decl_tbl, HEX_BORDER, sz="4")
    _set_table_fixed_grid(decl_tbl, [2.3, 1.5, 2.2])
    for j, h in enumerate(("Student Name", "Roll Number", "Signature")):
        c = decl_tbl.rows[0].cells[j]
        _set_cell_width_dxa(c, [2.3, 1.5, 2.2][j])
        _set_cell_shading(c, HEX_HDR_GRAY)
        _set_cell_margins(c, 80, 80, 80, 80)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        add_rich_text(p, h, font_size=10.5, bold=True, color=RGB_BLACK)
    for i, (nm, rl) in enumerate(STUDENTS, start=1):
        for j, val in enumerate((nm, rl, "")):
            c = decl_tbl.rows[i].cells[j]
            _set_cell_width_dxa(c, [2.3, 1.5, 2.2][j])
            _set_cell_shading(c, HEX_WHITE)
            _set_cell_margins(c, 130, 130, 80, 80)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            add_rich_text(p, val, font_size=10.5, bold=False, color=RGB_BLACK)

    add_para(doc, "", space_after=18)
    add_para(doc, "Place: Mumbai", space_after=4)
    add_para(doc, "Date: ___ / 12 / 2026", space_after=6)

    # ------------------------------------------------------------------
    # 5. ACKNOWLEDGEMENT
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "ACKNOWLEDGEMENT", size=16.0, bold=True, space_before=8, space_after=18)

    add_para(
        doc,
        "We express our sincere gratitude to our project guide, Dr. Neha Singh, for her guidance, methodological review, and support throughout the design, implementation, and evaluation of this project. Her emphasis on mathematical rigor, reproducible experimental controls, and transparent reporting of limitations shaped every stage of this benchmark.",
        space_after=10,
    )
    add_para(
        doc,
        "We thank Dr. V. B. Nikam, Head of the Department of Computer Engineering and Information Technology, VJTI Mumbai, for providing research facilities and administrative support. We also thank the faculty members and laboratory staff of the department for their constructive feedback during project reviews.",
        space_after=10,
    )
    add_para(
        doc,
        "We gratefully acknowledge Dr. Sachin D. Kore, Director of Veermata Jijabai Technological Institute (VJTI), Mumbai, for supporting undergraduate engineering research across the institute.",
        space_after=10,
    )
    add_para(
        doc,
        "Finally, we thank our families and peers for their steady patience and support throughout our undergraduate studies and the completion of this Final Year Project.",
        space_after=18,
    )
    add_para(doc, "— Rushabh Mehta, Mohnish Pathak, Siddhesh Pandey, and Kartikay Pandey", italic=True)

    # ------------------------------------------------------------------
    # 6. ABSTRACT (Tightened to ~250 words — fits cleanly on 1 single page)
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "ABSTRACT", size=16.0, bold=True, space_before=4, space_after=14)

    add_para(
        doc,
        f"Backtest overfitting occurs when trading strategies exploit historical noise or unrealistic execution assumptions in-sample (IS) and fail out-of-sample (OOS). This project develops The Overfitting Benchmark, a seeded, strictly causal Python framework containing 74 strategies with known ground truth: 20 random baselines (Type A), 20 rule-based overfit strategies (15 IS grid-mined across 432 combinations plus 5 passive limit scalpers), 12 machine learning overfit models (Random Forests, Gradient Boosted Trees, MLPs, and 3 low-turnover memorizing models), 20 low-turnover robust strategies (Type C), and 2 L_{{2}}-regularized ML baselines.",
        space_after=8,
        line_spacing=1.4,
    )
    add_para(
        doc,
        f"We evaluate five platforms (Vectorized Naive, backtrader, backtesting.py, Mid-Fidelity F+L, and Full-Fidelity A+F+L+M) on synthetic L1 microstructure data and real equity and crypto assets (SPY, QQQ, BTC-USD, ETH-USD). To prevent extreme-fee score gaming, we introduce the multiplicatively gated Platform Overfitting Protection Score (POPS_{{v2}}), where Full-Fidelity scores {full_pops:.2f}/100 versus {naive_pops:.2f} for Naive, while a 150 bps extreme-fee simulator drops from {ext_pops_v1:.2f} (additive v1) to {ext_pops_v2:.2f}.",
        space_after=8,
        line_spacing=1.4,
    )
    add_para(
        doc,
        f"A 2^{{4}} = 16 factorial ablation and exact Shapley attribution show that Adverse Selection ({shap_a:.1f}%) and Fill Probability ({shap_f:.1f}%) drive two-thirds of Type B overfitting reduction; A+F achieves the largest 2-module reduction ({af_red:.1f}%, 0.000 PBO, {af_ret:.1f}% Type C OOS retention), while A+F+M leads the POPS_{{v2}} Pareto frontier ({afm_pops:.2f}). On Synthetic L1, a 2×2 Defense Matrix pairing Full-Fidelity with IS-trained PyTorch TimeSeriesVAE (KS = {vae_ks:.3f}) and Block Bootstrap paths shows complementarity: synthetic paths alone (D2) cut overfitting by {d2_red:.1f}% and stop low-turnover ML but miss {d2_scalp:.0f}% of scalpers and {d2_grid:.0f}% of grid rules; Full-Fidelity alone (D3) misses 100% of low-turnover ML (corroborated on SPY and BTC-USD); Combined Defense (D4) reaches 0.0% false positive rate across all overfit groups at {d4_tpr:.0f}% Type C recall (filtering 35% of weaker genuine strategies), with F1 = {d4_f1:.3f} and Balanced Accuracy = {d4_bal:.3f}.",
        space_after=10,
        line_spacing=1.4,
    )
    add_para(
        doc,
        "Backtest Overfitting, Market Microstructure Simulation, Deflated Sharpe Ratio, CSCV PBO, Purged CPCV, Shapley Attribution, PyTorch TimeSeriesVAE, Gated POPS_{{v2}}.",
        bold_prefix="Keywords: ",
        italic=True,
        space_after=4,
        line_spacing=1.3,
    )

    # ------------------------------------------------------------------
    # 7. TABLE OF CONTENTS (Clean Plain Indented Text Format)
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "TABLE OF CONTENTS", size=16.0, bold=True, space_before=4, space_after=10)

    toc_entries: list[tuple[int, str]] = [
        (0, "Front Matter"),
        (1, "Certificate, Approval Sheet, Declaration, Acknowledgement, Abstract"),
        (1, "List of Figures, List of Tables, List of Abbreviations"),
        (0, "Chapter 1: Introduction"),
        (1, "1.1 Background"),
        (2, "1.1.1 The Backtest Overfitting Crisis in Quantitative Finance"),
        (2, "1.1.2 Market Microstructure Fidelity and Machine Learning Overfitting"),
        (1, "1.2 Motivation"),
        (1, "1.3 Problem Statement"),
        (1, "1.4 Scope"),
        (1, "1.5 Report Organization"),
        (1, "1.6 Conclusion"),
        (0, "Chapter 2: Literature Review"),
        (1, "2.1 Technical Background"),
        (2, "2.1.1 Backtesting and Risk-Adjusted Performance Metrics"),
        (2, "2.1.2 Statistical Overfitting Detection: DSR, CSCV PBO, and Purged CPCV"),
        (2, "2.1.3 Order-Book Microstructure Simulation"),
        (2, "2.1.4 Generative Modeling for Financial Time Series"),
        (1, "2.2 Related Work"),
        (2, "2.2.1 The Empirical Overfitting Crisis"),
        (2, "2.2.2 Statistical Corrections and Cross-Validation"),
        (2, "2.2.3 Market Simulation Fidelity and Adverse Selection"),
        (2, "2.2.4 Existing Trading Platforms and Simulators"),
        (2, "2.2.5 Synthetic Data and Generative Validation"),
        (1, "2.3 Research Gap Identification"),
        (0, "Chapter 3: Proposed System"),
        (1, "3.1 Overview of the Benchmark Framework"),
        (1, "3.2 Controlled Ground-Truth Strategy Suite (74 Strategies)"),
        (1, "3.3 Configurable Event-Driven Execution Engine"),
        (1, "3.4 Statistical Overfitting Metrics and Gated POPS_{v2}"),
        (1, "3.5 Generative Synthetic Path Validation and the 2×2 Defense Matrix"),
        (1, "3.6 Evaluation Approach"),
        (1, "3.7 Conclusion"),
        (0, "Chapter 4: System Design and Analysis"),
        (1, "4.1 System Architecture"),
        (1, "4.2 Data Pipeline and Feature Engineering Design"),
        (1, "4.3 Execution Engine and Platform Adapter Design"),
        (1, "4.4 Generative Model Architecture"),
        (1, "4.5 Interactive Quant Audit Workbench Design"),
        (1, "4.6 Design Analysis"),
        (1, "4.7 Conclusion"),
        (0, "Chapter 5: System Implementation"),
        (1, "5.1 Experimental Environment"),
        (1, "5.2 Dataset Construction and Chronological Splits"),
        (1, "5.3 Strategy Suite Implementation and Zero-Lookahead Verification"),
        (1, "5.4 Event-Driven Simulator and Platform Adapters"),
        (1, "5.5 PyTorch TimeSeriesVAE and Block Bootstrap Training"),
        (1, "5.6 Automated Unit Testing and Verification Suite"),
        (1, "5.7 Interactive Workbench Implementation (app.py)"),
        (1, "5.8 Conclusion"),
        (0, "Chapter 6: Results and Discussions"),
        (1, "6.1 RQ1: Platform Comparison Across Synthetic and Real Markets"),
        (1, "6.2 RQ2: Statistical Overfitting Detection and Gated POPS_{v2} Validation"),
        (1, "6.3 RQ3: Full 16-Configuration Factorial Ablation, Shapley Importance, and MVSF"),
        (1, "6.4 RQ4: Machine Learning Overfitting and the 2×2 Defense Matrix"),
        (1, "6.5 Methodological Discussion and Limits of the Evidence"),
        (1, "6.6 Conclusion"),
        (0, "Chapter 7: Summary and Conclusion"),
        (1, "7.1 Summary of the Work"),
        (1, "7.2 Key Findings"),
        (1, "7.3 Limitations"),
        (1, "7.4 Future Work"),
        (1, "7.5 Conclusion"),
        (0, "Chapter 8: References"),
        (0, "Appendix A: Mathematical Notation"),
    ]
    for lvl, title in toc_entries:
        _add_toc_entry(doc, title, level=lvl)

    # ------------------------------------------------------------------
    # 8. LIST OF FIGURES
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "LIST OF FIGURES", size=16.0, bold=True, space_before=4, space_after=12)
    lof_rows = [
        ["Figure 4.1", "End-to-End Overfitting Benchmark System Architecture (4-Stage Causal Pipeline)"],
        ["Figure 4.2", "Event-Driven Order Execution Step Showing Independent Toggles (L, F, A, M)"],
        ["Figure 6.1", "In-Sample vs. Out-of-Sample Sharpe Ratio by Strategy Archetype: Naive vs. Full-Fidelity"],
        ["Figure 6.2", "RQ1 5-Platform Leaderboard Dashboard (CSCV Gap, Platform PBO, DSR, Gated POPS_{v2})"],
        ["Figure 6.3", "External Validity Across Synthetic L1 and Real Equity (SPY, QQQ) and Crypto (BTC-USD, ETH-USD)"],
        ["Figure 6.4", "RQ2 Exact CSCV Logit Distributions (924 Splits) and Purged CPCV vs. Walk-Forward Validation"],
        ["Figure 6.5", "RQ3 Full 2^{4} = 16 Factorial Microstructure Ablation Ranked by Gated POPS_{v2} and Overfit Reduction"],
        ["Figure 6.6", "RQ3 Exact Game-Theoretic Shapley Attribution and Minimum Viable Simulation Fidelity Pareto Frontier"],
        ["Figure 6.7", "Progressive Equity Curve Collapse: Representative Type B Overfit vs. Type C Robust Strategy"],
        ["Figure 6.8", "RQ4 Machine Learning Overfitting Collapse Across Synthetic L1, Real SPY, and Real BTC-USD"],
        ["Figure 6.9", "RQ4 Generative Synthetic Market Path Verification (PyTorch TimeSeriesVAE vs. Block Bootstrap)"],
        ["Figure 6.10", "RQ4 2×2 Defense Matrix Complementarity Heatmap and Overall Detection Performance"],
    ]
    add_styled_table(
        doc,
        caption="",
        headers=["Figure No.", "Figure Title"],
        rows=lof_rows,
        col_widths_in=[1.15, 4.85],
        font_size=9.5,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    # ------------------------------------------------------------------
    # 9. LIST OF TABLES
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "LIST OF TABLES", size=16.0, bold=True, space_before=4, space_after=12)
    lot_rows = [
        ["Table 2.1", "Structured Literature Review Summary Covering All 22 References"],
        ["Table 3.1", "Controlled Ground-Truth Strategy Suite Taxonomy (74 Strategies Across 7 Categories)"],
        ["Table 4.1", "28 Strictly Causal Machine Learning Feature Groups (Zero-Lookahead Discipline)"],
        ["Table 4.2", "PyTorch TimeSeriesVAE Conditional 1D-CNN/GRU Architecture Specification"],
        ["Table 5.1", "Experimental Software and Hardware Environment (Exact Installed Package Versions)"],
        ["Table 5.2", "Dataset Construction, Asset Classes, Bar Counts, and Chronological IS/OOS Splits"],
        ["Table 5.3", "Microstructure Fidelity Toggle Parameters (A, F, L, M) and 5-Platform Configurations"],
        ["Table 5.4", "Generative Model Hyperparameters and Deterministic CPU Training Benchmarks"],
        ["Table 5.5", "Automated Verification Suite Summary (All 12 Passing Pytest Unit Checks)"],
        ["Table 6.1", "RQ1 Synthetic L1 5-Platform Leaderboard Across 60 Strategies"],
        ["Table 6.2", "RQ1 External Validity Across Synthetic L1 and Real Market Tickers (SPY, QQQ, BTC, ETH)"],
        ["Table 6.3", "RQ2 Exact CSCV PBO (S = 12, 924 Splits) and Deflated Sharpe Ratio by Strategy Archetype"],
        ["Table 6.4", "RQ2 Purged and Embargoed CPCV (924 Splits) vs. Rolling Walk-Forward Validation (6 Splits)"],
        ["Table 6.5", "RQ2 Gated POPS_{v2} Validation and Degenerate Extreme-Fee (150 bps) Stress Test"],
        ["Table 6.6", "RQ3 Exact Game-Theoretic Shapley Feature Attribution Across (A, F, L, M)"],
        ["Table 6.7", "RQ3 Complete 2^{4} = 16 Factorial Microstructure Ablation Results Ranked by Gated POPS_{v2}"],
        ["Table 6.8", "RQ4 Generative Stylized Facts Verification (Historical IS vs. PyTorch VAE vs. Block Bootstrap)"],
        ["Table 6.9", "RQ4 Complete 74-Strategy ML and Rule-Based Archetype Breakdown (Synthetic L1)"],
        ["Table 6.10", "RQ4 2×2 Defense Matrix — Microstructure Fidelity vs. Generative Synthetic Market Paths"],
        ["Table 6.11", "RQ4 Real-Market ML Overfitting Validation on SPY and BTC-USD"],
        ["Table A.1", "Appendix A — Complete Mathematical Notation and Symbol Definitions"],
    ]
    add_styled_table(
        doc,
        caption="",
        headers=["Table No.", "Table Title"],
        rows=lot_rows,
        col_widths_in=[1.15, 4.85],
        font_size=9.2,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    # ------------------------------------------------------------------
    # 10. LIST OF ABBREVIATIONS
    # ------------------------------------------------------------------
    doc.add_page_break()
    _centered_line(doc, "LIST OF ABBREVIATIONS", size=16.0, bold=True, space_before=4, space_after=12)
    abbr_rows = [
        ["ACF", "Autocorrelation Function"],
        ["ADV", "Average Daily (or Bar) Trading Volume"],
        ["CPCV", "Combinatorial Purged Cross-Validation"],
        ["CSCV", "Combinatorially Symmetric Cross-Validation"],
        ["DSR", "Deflated Sharpe Ratio"],
        ["ELBO", "Evidence Lower Bound"],
        ["EMA / RSI / BB", "Exponential Moving Average / Relative Strength Index / Bollinger Bands"],
        ["F1", "Harmonic Mean of Precision and Recall"],
        ["FPR", "False Positive Rate (Fraction of Overfit/Noise Strategies Passing)"],
        ["GAN", "Generative Adversarial Network"],
        ["GBT", "Gradient Boosted Trees"],
        ["GRU", "Gated Recurrent Unit"],
        ["HFT / HFTS", "High-Frequency Trading / High-Frequency Trading Simulator"],
        ["IS", "In-Sample (Training / Strategy Selection Window)"],
        ["KS", "Kolmogorov–Smirnov Two-Sample Distributional Distance"],
        ["LOB", "Limit Order Book (L1 Top-of-Book / L3 Order-by-Order)"],
        ["MLP", "Multilayer Perceptron (Feedforward Neural Network)"],
        ["MVSF", "Minimum Viable Simulation Fidelity"],
        ["OHLCV", "Open, High, Low, Close, Volume Market Bar Representation"],
        ["OOS", "Out-of-Sample (Unseen Evaluation / Deployment Window)"],
        ["PBO", "Probability of Backtest Overfitting"],
        ["POPS", "Platform Overfitting Protection Score (Gated POPS_{v2} in [0, 100])"],
        ["PSR", "Probabilistic Sharpe Ratio"],
        ["RF", "Random Forest"],
        ["SR", "Annualized or Per-Period Sharpe Ratio"],
        ["TPR", "True Positive Rate (Fraction of Genuine Type C Strategies Passing)"],
        ["UI", "User Interface (Streamlit + Plotly Quant Audit Workbench)"],
        ["VAE", "Variational Autoencoder (PyTorch TimeSeriesVAE)"],
        ["WFV", "Rolling Walk-Forward Validation"],
    ]
    add_styled_table(
        doc,
        caption="",
        headers=["Abbreviation", "Full Term"],
        rows=abbr_rows,
        col_widths_in=[1.45, 4.55],
        font_size=9.5,
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )
