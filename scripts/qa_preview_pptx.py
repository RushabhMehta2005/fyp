"""Render every slide of FYP_Presentation.pptx to PNG and run automated layout/overflow QA.

Works standalone without LibreOffice by parsing exact python-pptx EMU geometry,
embedded PNGs, tables, rounded rectangles, and wrapped TrueType text metrics.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPTX_PATH = PROJECT_ROOT / "outputs" / "deliverables" / "FYP_Presentation.pptx"
OUT_DIR = Path("/tmp/pptx_qa_slides")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 96.0  # 13.333" x 7.5" -> 1280 x 720 px
EMU_PER_INCH = 914400.0

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_ITAL = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"
FONT_BI = "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"


def _emu_to_px(emu: int | None) -> float:
    return 0.0 if emu is None else (float(emu) / EMU_PER_INCH) * DPI


def _get_font(pt: float, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    # Calibri is ~8% narrower than DejaVu Sans; scale slightly so wrapping matches PowerPoint
    px_size = max(7, int(round(pt * (DPI / 72.0) * 0.94)))
    path = FONT_BI if (bold and italic) else (FONT_BOLD if bold else (FONT_ITAL if italic else FONT_REG))
    try:
        return ImageFont.truetype(path, px_size)
    except Exception:
        return ImageFont.load_default()


def _rgb_tuple(color_obj: Any, default: tuple[int, int, int] = (26, 32, 44)) -> tuple[int, int, int]:
    try:
        rgb = color_obj.rgb
        if rgb is not None:
            return (rgb[0], rgb[1], rgb[2])
    except Exception:
        pass
    return default


def _wrap_paragraph_runs(
    draw: ImageDraw.ImageDraw,
    runs_data: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int]]],
    max_w: float,
) -> list[list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int]]]]:
    """Word-wrap mixed-style runs into visual lines."""
    tokens: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int]]] = []
    for txt, fnt, col in runs_data:
        parts = txt.split("\n")
        for pi, part in enumerate(parts):
            if pi > 0:
                tokens.append(("\n", fnt, col))
            words = part.split(" ")
            for wi, word in enumerate(words):
                piece = word if wi == len(words) - 1 else word + " "
                if piece:
                    tokens.append((piece, fnt, col))

    lines: list[list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int]]]] = [[]]
    cur_w = 0.0
    for piece, fnt, col in tokens:
        if piece == "\n":
            lines.append([])
            cur_w = 0.0
            continue
        w = draw.textlength(piece, font=fnt)
        if lines[-1] and cur_w + w > max_w:
            lines.append([(piece, fnt, col)])
            cur_w = w
        else:
            lines[-1].append((piece, fnt, col))
            cur_w += w
    return lines


def _draw_text_frame(
    draw: ImageDraw.ImageDraw,
    tf: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    slide_idx: int,
    ctx_name: str,
    issues: list[str],
) -> None:
    ml = _emu_to_px(tf.margin_left) if tf.margin_left is not None else 3.0
    mr = _emu_to_px(tf.margin_right) if tf.margin_right is not None else 3.0
    mt = _emu_to_px(tf.margin_top) if tf.margin_top is not None else 2.0
    mb = _emu_to_px(tf.margin_bottom) if tf.margin_bottom is not None else 2.0
    avail_w = max(12.0, w - ml - mr)

    rendered_blocks: list[tuple[list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int]]], float, Any, float]] = []
    total_h = 0.0

    for p in tf.paragraphs:
        runs_data = []
        max_pt = 12.0
        for run in p.runs:
            pt = run.font.size.pt if run.font.size is not None else 12.0
            max_pt = max(max_pt, pt)
            fnt = _get_font(pt, bold=bool(run.font.bold), italic=bool(run.font.italic))
            col = _rgb_tuple(run.font.color)
            runs_data.append((run.text, fnt, col))
        if not runs_data:
            continue
        ls = float(p.line_spacing) if isinstance(p.line_spacing, (int, float)) else 1.15
        line_h = max_pt * (DPI / 72.0) * ls
        sa = (p.space_after.pt * (DPI / 72.0)) if p.space_after is not None else 0.0
        lines = _wrap_paragraph_runs(draw, runs_data, avail_w)
        for li, line in enumerate(lines):
            extra = sa if li == len(lines) - 1 else 0.0
            rendered_blocks.append((line, line_h, p.alignment, extra))
            total_h += line_h + extra

    if total_h > (h - mt - mb) + 8.0 and (h > 14):
        sample_txt = tf.text.replace("\n", " ")[:55]
        issues.append(
            f"Slide {slide_idx:02d} [{ctx_name}] TEXT OVERFLOW: needed {total_h:.0f}px > box {h - mt - mb:.0f}px ('{sample_txt}...')"
        )

    cur_y = y + mt
    if tf.vertical_anchor == MSO_ANCHOR.MIDDLE:
        cur_y = y + max(mt, (h - total_h) / 2.0)
    elif tf.vertical_anchor == MSO_ANCHOR.BOTTOM:
        cur_y = y + max(mt, h - mb - total_h)

    for line, line_h, align, extra in rendered_blocks:
        line_w = sum(draw.textlength(txt, font=fnt) for txt, fnt, _ in line)
        if align == PP_ALIGN.CENTER:
            cur_x = x + ml + max(0.0, (avail_w - line_w) / 2.0)
        elif align == PP_ALIGN.RIGHT:
            cur_x = x + w - mr - line_w
        else:
            cur_x = x + ml
        for txt, fnt, col in line:
            draw.text((cur_x, cur_y), txt, font=fnt, fill=col)
            cur_x += draw.textlength(txt, font=fnt)
        cur_y += line_h + extra


def render_and_audit(pptx_path: Path = PPTX_PATH, out_dir: Path = OUT_DIR) -> tuple[int, list[str]]:
    for old_png in out_dir.glob("slide_*.png"):
        old_png.unlink()
    prs = Presentation(str(pptx_path))
    sw_px = int(round(_emu_to_px(prs.slide_width)))
    sh_px = int(round(_emu_to_px(prs.slide_height)))
    issues: list[str] = []

    for s_idx, slide in enumerate(prs.slides, start=1):
        img = Image.new("RGB", (sw_px, sh_px), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        for shp in slide.shapes:
            x = _emu_to_px(shp.left)
            y = _emu_to_px(shp.top)
            w = _emu_to_px(shp.width)
            h = _emu_to_px(shp.height)

            if x < -2 or y < -2 or (x + w) > sw_px + 3 or (y + h) > sh_px + 3:
                issues.append(f"Slide {s_idx:02d} OUT OF BOUNDS: ({x:.0f},{y:.0f},{w:.0f},{h:.0f})")

            if shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    pic = Image.open(io.BytesIO(shp.image.blob)).convert("RGBA")
                    pic = pic.resize((max(1, int(round(w))), max(1, int(round(h)))), Image.Resampling.LANCZOS)
                    img.paste(pic, (int(round(x)), int(round(y))), pic)
                except Exception as exc:
                    issues.append(f"Slide {s_idx:02d} IMAGE RENDER ERR: {exc}")

            elif shp.shape_type == MSO_SHAPE_TYPE.TABLE:
                tbl = shp.table
                col_ws = [_emu_to_px(c.width) for c in tbl.columns]
                row_hs = [_emu_to_px(r.height) for r in tbl.rows]
                # If python-pptx kept default minimal row heights, distribute total height evenly
                if sum(row_hs) < h * 0.85:
                    row_hs = [h / len(tbl.rows)] * len(tbl.rows)
                cy = y
                for ri, row in enumerate(tbl.rows):
                    cx = x
                    rh = row_hs[ri]
                    for ci, cell in enumerate(row.cells):
                        cw = col_ws[ci]
                        fill_col = (255, 255, 255)
                        try:
                            if cell.fill.type is not None:
                                fill_col = _rgb_tuple(cell.fill.fore_color, (255, 255, 255))
                        except Exception:
                            pass
                        draw.rectangle([cx, cy, cx + cw, cy + rh], fill=fill_col, outline=(203, 213, 224), width=1)
                        _draw_text_frame(draw, cell.text_frame, cx, cy, cw, rh, s_idx, f"Table({ri},{ci})", issues)
                        cx += cw
                    cy += rh

            elif shp.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                fill_col = None
                try:
                    if shp.fill.type is not None:
                        fill_col = _rgb_tuple(shp.fill.fore_color)
                except Exception:
                    pass
                line_col = None
                try:
                    if shp.line.fill.type is not None:
                        line_col = _rgb_tuple(shp.line.color)
                except Exception:
                    pass
                if fill_col or line_col:
                    draw.rectangle([x, y, x + w, y + h], fill=fill_col, outline=line_col, width=1)
                if shp.has_text_frame and shp.text_frame.text.strip():
                    _draw_text_frame(draw, shp.text_frame, x, y, w, h, s_idx, "AutoShape", issues)

            elif shp.has_text_frame:
                _draw_text_frame(draw, shp.text_frame, x, y, w, h, s_idx, "TextBox", issues)

        img.save(out_dir / f"slide_{s_idx:02d}.png")

    return len(prs.slides), issues


if __name__ == "__main__":
    n_slides, qa_issues = render_and_audit()
    print(f"Rendered {n_slides} slide PNG previews to {OUT_DIR}")
    print(f"QA Issues detected: {len(qa_issues)}")
    for item in qa_issues:
        print("  [!]", item)
