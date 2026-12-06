"""Automated QA verification script for outputs/deliverables/FYP_Project_Report.docx."""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCX_PATH = PROJECT_ROOT / "outputs" / "deliverables" / "FYP_Project_Report.docx"
EQ_CACHE_DIR = PROJECT_ROOT / "outputs" / "deliverables" / "_docx_eq_cache"


def run_qa(docx_path: Path = DOCX_PATH) -> tuple[bool, dict[str, object]]:
    doc = Document(str(docx_path))

    # Gather all body paragraph text + all table cell text
    para_texts = [p.text for p in doc.paragraphs]
    table_texts: list[str] = []
    data_tables = 0
    eq_tables = 0
    nan_hits: list[str] = []
    bad_table_fills: list[str] = []

    allowed_fills = {"EDEDED", "FFFFFF", "auto", ""}

    for t_idx, tbl in enumerate(doc.tables):
        if len(tbl.rows) == 1 and len(tbl.columns) == 2 and re.match(r"^\(\d+\.\d+\)$", tbl.rows[0].cells[1].text.strip()):
            eq_tables += 1
        else:
            data_tables += 1
        for row in tbl.rows:
            for cell in row.cells:
                txt = cell.text.strip()
                table_texts.append(txt)
                if re.search(r"\b(?:NaN|nan|null)\b", txt):
                    nan_hits.append(txt[:60])
                tcPr = cell._tc.find(qn("w:tcPr"))
                if tcPr is not None:
                    for shd in tcPr.findall(qn("w:shd")):
                        fill_val = (shd.get(qn("w:fill")) or "").upper()
                        if fill_val and fill_val not in {f.upper() for f in allowed_fills}:
                            bad_table_fills.append(f"Table#{t_idx}: #{fill_val}")

    full_text = "\n".join(para_texts + table_texts)
    body_words = sum(len(t.split()) for t in para_texts)
    table_words = sum(len(t.split()) for t in table_texts)
    total_words = body_words + table_words

    # Check running headers are completely empty across all sections
    non_empty_headers = [
        f"Section {i}: '{p.text.strip()}'"
        for i, sec in enumerate(doc.sections)
        for p in sec.header.paragraphs
        if p.text.strip()
    ]

    # Measure Abstract word count (between ABSTRACT and Keywords: / TABLE OF CONTENTS)
    abs_words = 0
    in_abs = False
    for t in para_texts:
        s = t.strip()
        if s == "ABSTRACT":
            in_abs = True
            continue
        if in_abs:
            if s.startswith("Keywords:") or s == "TABLE OF CONTENTS":
                break
            abs_words += len(s.split())

    # Check embedded media images in docx zip
    with zipfile.ZipFile(docx_path, "r") as zf:
        media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
        invalid_media = [n for n in media_files if zf.getinfo(n).file_size < 500]

    # Check equation PNG widths & resolutions
    eq_pngs = sorted(EQ_CACHE_DIR.glob("eq_3_*.png"))
    eq_issues: list[str] = []
    eq_widths_in: dict[str, float] = {}
    for ep in eq_pngs:
        with Image.open(ep) as im:
            pw, ph = im.size
        w_in = round(pw / 300.0, 2)
        h_in = round(ph / 300.0, 2)
        eq_widths_in[ep.name] = w_in
        if w_in > 5.15:
            eq_issues.append(f"{ep.name}: width {w_in}in > 5.15in ({pw}x{ph}px)")
        if ph < 75:
            eq_issues.append(f"{ep.name}: height {ph}px too small ({w_in}x{h_in}in)")

    # Placeholder scan
    forbidden_patterns = [r"\bTODO\b", r"\bTBD\b", r"\bXXXX\b", r"\bFIXME\b", r"\[INSERT"]
    placeholder_hits: list[str] = []
    for pat in forbidden_patterns:
        for m in re.finditer(pat, full_text, flags=re.IGNORECASE):
            placeholder_hits.append(m.group(0))

    # Banned prose clichés, unverified claims, exclamation marks, missing glyphs, raw markup, Unicode subscripts
    banned_terms = [
        "Crucially",
        "seductive",
        "profound",
        "decisive",
        "catastrophically",
        "stark contrast",
        "underscores",
        "compelling",
        "holistically",
        "prove conclusively",
        "dynamically populated tables",
        "live viva demonstrations",
        "Deutsche Bank",
        "García",
        "Fawcett",
        "!",
        "□",
        "_{",
        "^{",
        "\\$",
    ]
    banned_hits: list[str] = []
    for term in banned_terms:
        if term in full_text or (term.isalpha() and re.search(rf"\b{re.escape(term)}\b", full_text, flags=re.IGNORECASE)):
            banned_hits.append(term)

    # Check for Unicode subscripts/superscripts that render as missing-glyph boxes in Times New Roman
    unicode_sub_re = re.compile(r"[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₔₕₖₗₘₙₚₛₜ]")
    unicode_sub_hits = sorted(set(unicode_sub_re.findall(full_text)))

    # Chapter & Appendix headings in exact order
    expected_chapters = [
        "Chapter 1: Introduction",
        "Chapter 2: Literature Review",
        "Chapter 3: Proposed System",
        "Chapter 4: System Design and Analysis",
        "Chapter 5: System Implementation",
        "Chapter 6: Results and Discussions",
        "Chapter 7: Summary and Conclusion",
        "Chapter 8: References",
        "Appendix A: Mathematical Notation",
    ]
    h1_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 1"]
    chapters_ok = h1_texts == expected_chapters

    # Front-matter sections check
    expected_front = [
        "CERTIFICATE",
        "APPROVAL SHEET",
        "DECLARATION",
        "ACKNOWLEDGEMENT",
        "ABSTRACT",
        "TABLE OF CONTENTS",
        "LIST OF FIGURES",
        "LIST OF TABLES",
        "LIST OF ABBREVIATIONS",
    ]
    missing_front = [f for f in expected_front if f not in full_text]

    # Institutional metadata check
    required_entities = [
        "Rushabh Mehta",
        "231070029",
        "Mohnish Pathak",
        "231070031",
        "Siddhesh Pandey",
        "231070039",
        "Kartikay Pandey",
        "231080048",
        "Dr. Neha Singh",
        "Dr. V. B. Nikam",
        "Dr. Sachin D. Kore",
        "Veermata Jijabai Technological Institute",
    ]
    missing_entities = [e for e in required_entities if e not in full_text]

    fig_captions = [p.text.strip() for p in doc.paragraphs if re.match(r"^Figure \d+\.\d+:", p.text.strip())]
    tbl_captions = [p.text.strip() for p in doc.paragraphs if re.match(r"^Table (?:[A-Z]|\d+)\.\d+:", p.text.strip())]
    est_pages = int(round(10 + (body_words / 240.0) + len(fig_captions) * 0.55 + len(tbl_captions) * 0.45))

    summary = {
        "file_size_kb": round(docx_path.stat().st_size / 1024.0, 1),
        "sections_count": len(doc.sections),
        "body_words": body_words,
        "table_words": table_words,
        "total_words": total_words,
        "abstract_words": abs_words,
        "estimated_pages": est_pages,
        "data_tables": data_tables,
        "equation_tables": eq_tables,
        "total_media_images": len(media_files),
        "invalid_media": invalid_media,
        "figure_captions": len(fig_captions),
        "table_captions": len(tbl_captions),
        "chapters_exact_order": chapters_ok,
        "missing_front_matter": missing_front,
        "missing_entities": missing_entities,
        "placeholder_hits": placeholder_hits,
        "nan_hits": nan_hits,
        "banned_hits": banned_hits,
        "unicode_sub_hits": unicode_sub_hits,
        "bad_table_fills": bad_table_fills[:10],
        "non_empty_headers": non_empty_headers,
        "eq_widths_in": eq_widths_in,
        "eq_issues": eq_issues,
    }

    ok = (
        chapters_ok
        and len(missing_front) == 0
        and len(missing_entities) == 0
        and len(placeholder_hits) == 0
        and len(nan_hits) == 0
        and len(banned_hits) == 0
        and len(unicode_sub_hits) == 0
        and len(bad_table_fills) == 0
        and len(non_empty_headers) == 0
        and len(eq_issues) == 0
        and abs_words <= 300
        and len(invalid_media) == 0
        and len(fig_captions) == 12
        and eq_tables == 13
        and len(media_files) == len(fig_captions) + eq_tables
    )
    return ok, summary


if __name__ == "__main__":
    passed, info = run_qa()
    print("=== FYP_Project_Report.docx AUTOMATED QA SUMMARY ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"OVERALL QA PASSED: {passed}")
    sys.exit(0 if passed else 1)
