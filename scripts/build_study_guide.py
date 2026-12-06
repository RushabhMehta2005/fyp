"""Build printable Viva Study Guide, Speaking Script & Exhaustive Q&A Pack PDFs.

Generates 5 professionally typeset A4 PDFs via WeasyPrint:
  1. outputs/deliverables/Viva_Master_Study_Guide_and_Script.pdf
  2. outputs/deliverables/role_packs/Part1_Mohnish_Pathak_Slides_1-4.pdf
  3. outputs/deliverables/role_packs/Part2_Kartikay_Pandey_Slides_5-8.pdf
  4. outputs/deliverables/role_packs/Part3_Siddhesh_Pandey_Slides_9-11.pdf
  5. outputs/deliverables/role_packs/Part4_Rushabh_Mehta_Slides_12-16_and_Demo.pdf
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from typing import Any

import pypdf
import weasyprint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import OUTPUTS_DIR
from scripts.study_guide_qa import get_cheat_sheet, get_master_qa_categories
from scripts.study_guide_roles import (
    get_glossary_items,
    get_role_packs,
    get_team_playbook,
    load_metrics,
)

DELIVERABLES_DIR = OUTPUTS_DIR / "deliverables"
ROLE_PACKS_DIR = DELIVERABLES_DIR / "role_packs"
DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
ROLE_PACKS_DIR.mkdir(parents=True, exist_ok=True)


def _esc(text: str) -> str:
    return html.escape(str(text))


# ---------------------------------------------------------------------------
# Magazine-Grade A4 Paged-Media CSS
# ---------------------------------------------------------------------------

BASE_CSS = """
@page {
  size: A4 portrait;
  margin: 15mm 14mm 15mm 14mm;
  @top-left {
    content: "The Overfitting Benchmark — VJTI FYP Viva Handbook";
    font-family: "DejaVu Sans", "Liberation Sans", sans-serif;
    font-size: 7.8pt;
    color: #64748B;
    border-bottom: 0.6pt solid #CBD5E0;
    padding-bottom: 3pt;
    margin-bottom: 6pt;
  }
  @top-right {
    content: "CE-IT, VJTI Mumbai (2026–27)";
    font-family: "DejaVu Sans", "Liberation Sans", sans-serif;
    font-size: 7.8pt;
    color: #64748B;
    border-bottom: 0.6pt solid #CBD5E0;
    padding-bottom: 3pt;
    margin-bottom: 6pt;
  }
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "DejaVu Sans", "Liberation Sans", sans-serif;
    font-size: 8.2pt;
    font-weight: bold;
    color: #4A5568;
    border-top: 0.6pt solid #E2E8F0;
    padding-top: 4pt;
    width: 100%;
  }
}

@page :first {
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
}

* { box-sizing: border-box; }

body {
  font-family: "DejaVu Sans", "Liberation Sans", sans-serif;
  font-size: 9.2pt;
  line-height: 1.40;
  color: #1A202C;
  margin: 0;
  padding: 0;
}

.page-break {
  page-break-before: always;
  break-before: page;
}

/* Cover / Header Masthead */
.masthead {
  background: #1B2A4A;
  color: #FFFFFF;
  padding: 18pt 20pt 16pt 20pt;
  border-radius: 6pt;
  border-bottom: 4pt solid #147D7F;
  margin-bottom: 12pt;
}
.masthead .kicker {
  font-size: 8.2pt;
  letter-spacing: 0.8pt;
  text-transform: uppercase;
  color: #81E6D9;
  font-weight: bold;
  margin-bottom: 4pt;
}
.masthead h1 {
  font-size: 18pt;
  line-height: 1.22;
  margin: 0 0 6pt 0;
  color: #FFFFFF;
}
.masthead .sub {
  font-size: 9.8pt;
  color: #CBD5E0;
  margin: 0;
}
.masthead .meta {
  margin-top: 10pt;
  padding-top: 8pt;
  border-top: 0.7pt solid rgba(255,255,255,0.22);
  font-size: 8.5pt;
  color: #E2E8F0;
}

/* Section Headers */
h2.sec-head {
  font-size: 13.5pt;
  color: #1B2A4A;
  border-bottom: 2pt solid #1B2A4A;
  padding-bottom: 4pt;
  margin: 0 0 10pt 0;
  break-after: avoid;
}
h3.sub-head {
  font-size: 10.8pt;
  color: #147D7F;
  margin: 11pt 0 5pt 0;
  text-transform: uppercase;
  letter-spacing: 0.4pt;
  break-after: avoid;
}

/* Cards & Callout Boxes */
.card-blue {
  background: #F4F7FA;
  border: 0.8pt solid #CBD5E0;
  border-left: 3.5pt solid #1B2A4A;
  border-radius: 4pt;
  padding: 8pt 11pt;
  margin-bottom: 8pt;
  break-inside: avoid;
}
.card-script {
  background: #F0FAFA;
  border: 0.8pt solid #B2DFDB;
  border-left: 3.5pt solid #147D7F;
  border-radius: 4pt;
  padding: 8pt 11pt;
  margin: 6pt 0;
  break-inside: avoid;
}
.card-warn {
  background: #FFF8EB;
  border: 0.8pt solid #F6D58E;
  border-left: 3.5pt solid #D97706;
  border-radius: 4pt;
  padding: 6.5pt 10pt;
  margin: 5pt 0 0 0;
  break-inside: avoid;
}
.box-label {
  font-size: 8pt;
  font-weight: bold;
  text-transform: uppercase;
  letter-spacing: 0.5pt;
  margin-bottom: 3pt;
}
.label-navy { color: #1B2A4A; }
.label-teal { color: #147D7F; }
.label-amber { color: #B45309; }

/* Tables */
table.clean {
  width: 100%;
  border-collapse: collapse;
  margin: 5pt 0 8pt 0;
  font-size: 8.2pt;
  line-height: 1.30;
}
table.clean th {
  background: #1B2A4A;
  color: #FFFFFF;
  text-align: left;
  padding: 4.5pt 6.5pt;
  font-weight: bold;
  border: 0.6pt solid #1B2A4A;
}
table.clean td {
  padding: 3.8pt 6.5pt;
  border: 0.6pt solid #CBD5E0;
  vertical-align: top;
}
table.clean tr:nth-child(even) td {
  background: #F8FAFC;
}
table.clean tr {
  break-inside: avoid;
}

/* Role Banner */
.role-banner {
  background: #1B2A4A;
  color: #FFFFFF;
  padding: 12pt 14pt;
  border-radius: 5pt;
  border-left: 5pt solid #147D7F;
  margin-bottom: 10pt;
  break-inside: avoid;
}
.role-banner .role-top {
  font-size: 8pt;
  color: #81E6D9;
  text-transform: uppercase;
  letter-spacing: 0.6pt;
  font-weight: bold;
}
.role-banner .role-name {
  font-size: 15pt;
  font-weight: bold;
  margin: 2pt 0 4pt 0;
}
.role-banner .role-meta {
  font-size: 8.8pt;
  color: #E2E8F0;
}

/* Must-Know Numbers Grid */
.num-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 6pt;
  margin: 6pt 0 10pt 0;
}
.num-pill {
  width: 32%;
  background: #F4F7FA;
  border: 0.7pt solid #CBD5E0;
  border-top: 2.5pt solid #147D7F;
  border-radius: 4pt;
  padding: 6pt 7pt;
  break-inside: avoid;
}
.num-pill .big {
  font-size: 10.5pt;
  font-weight: bold;
  color: #1B2A4A;
  margin-bottom: 2pt;
}
.num-pill .desc {
  font-size: 7.9pt;
  color: #334155;
  line-height: 1.3;
}

/* Slide Script Card */
.slide-card {
  border: 0.9pt solid #CBD5E0;
  border-radius: 5pt;
  padding: 7.5pt 10pt;
  margin-bottom: 7.5pt;
  background: #FFFFFF;
  break-inside: avoid;
}
.slide-hdr {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1pt solid #E2E8F0;
  padding-bottom: 4pt;
  margin-bottom: 6pt;
}
.slide-hdr .stitle {
  font-size: 10.5pt;
  font-weight: bold;
  color: #1B2A4A;
}
.slide-hdr .stime {
  font-size: 8pt;
  font-weight: bold;
  color: #FFFFFF;
  background: #147D7F;
  padding: 1.5pt 6pt;
  border-radius: 3pt;
  white-space: nowrap;
}
.slide-meta-line {
  font-size: 8.6pt;
  margin-bottom: 3pt;
  color: #334155;
}
.slide-meta-line strong { color: #1B2A4A; }

/* Q&A Cards */
.qa-card {
  border: 0.7pt solid #CBD5E0;
  border-left: 3pt solid #1B2A4A;
  border-radius: 4pt;
  padding: 5.8pt 9pt;
  margin-bottom: 5.5pt;
  background: #FFFFFF;
  break-inside: avoid;
}
.qa-q {
  font-weight: bold;
  color: #1B2A4A;
  font-size: 9.2pt;
  margin-bottom: 3pt;
}
.qa-a {
  font-size: 8.9pt;
  color: #1F2937;
  line-height: 1.4;
}
.qa-tag {
  display: inline-block;
  font-size: 7.4pt;
  font-weight: bold;
  padding: 1pt 5pt;
  border-radius: 3pt;
  margin-left: 5pt;
  vertical-align: middle;
}
.tag-own { background: #E6F5F5; color: #0F5E60; border: 0.5pt solid #147D7F; }
.tag-pass { background: #FFF8EB; color: #92400E; border: 0.5pt solid #D97706; }

/* Lists */
ul.tight {
  margin: 4pt 0 8pt 0;
  padding-left: 15pt;
}
ul.tight li {
  margin-bottom: 3.5pt;
  font-size: 9pt;
}

/* 1-Page Desk Cheat Sheet */
.cheat-page {
  page-break-before: always;
  break-before: page;
  font-size: 8.1pt;
  line-height: 1.32;
}
.cheat-banner {
  background: #1B2A4A;
  color: #FFFFFF;
  padding: 7pt 11pt;
  border-radius: 4pt;
  border-bottom: 3pt solid #147D7F;
  margin-bottom: 7pt;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.cheat-banner .ctitle { font-size: 11.4pt; font-weight: bold; }
.cheat-banner .csub { font-size: 8pt; color: #81E6D9; font-weight: bold; white-space: nowrap; }
.cheat-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 6pt;
  margin-bottom: 6pt;
}
.cheat-box {
  width: 49%;
  background: #F4F7FA;
  border: 0.7pt solid #CBD5E0;
  border-top: 2.5pt solid #1B2A4A;
  border-radius: 4pt;
  padding: 5.5pt 7.5pt;
}
.cheat-box h4 {
  margin: 0 0 3pt 0;
  font-size: 8.8pt;
  color: #147D7F;
}
.cheat-box ul {
  margin: 0;
  padding-left: 12pt;
}
.cheat-box li {
  margin-bottom: 2.2pt;
  font-size: 7.7pt;
}
.cheat-two {
  display: flex;
  gap: 6pt;
  margin-bottom: 6pt;
}
.cheat-col {
  width: 49.5%;
  border: 0.7pt solid #CBD5E0;
  border-radius: 4pt;
  padding: 5.5pt 7.5pt;
  background: #FFFFFF;
}
.cheat-col h4 {
  margin: 0 0 3.5pt 0;
  font-size: 8.6pt;
  color: #1B2A4A;
  border-bottom: 0.8pt solid #E2E8F0;
  padding-bottom: 2pt;
}
.cheat-col ul {
  margin: 0;
  padding-left: 12pt;
}
.cheat-col li {
  margin-bottom: 2pt;
  font-size: 7.7pt;
}
.cheat-rules {
  background: #FFF8EB;
  border: 0.8pt solid #F6D58E;
  border-left: 3.5pt solid #D97706;
  border-radius: 4pt;
  padding: 5.5pt 8.5pt;
}
.cheat-rules h4 {
  margin: 0 0 3pt 0;
  font-size: 8.6pt;
  color: #92400E;
}
.cheat-col ul.nolist, .cheat-rules ul.nolist {
  list-style: none;
  padding-left: 2pt;
}
.cheat-rules ul {
  margin: 0;
  padding-left: 2pt;
  list-style: none;
}
.cheat-rules li {
  margin-bottom: 1.8pt;
  font-size: 7.8pt;
}
"""


# ---------------------------------------------------------------------------
# HTML Section Builders
# ---------------------------------------------------------------------------


def _render_section_0(pb: dict[str, Any]) -> str:
    beats_html = "".join(
        f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>" for k, v in pb["story_beats"]
    )
    relay_rows = "".join(
        f"<tr><td><strong>{_esc(r[0])}</strong></td><td><strong>{_esc(r[1])}</strong><br/><span style='color:#64748B;font-size:7.8pt;'>{_esc(r[2])}</span></td>"
        f"<td>{_esc(r[3])}</td><td>{_esc(r[4])}</td><td>{_esc(r[5])}</td></tr>"
        for r in pb["relay_table"]
    )
    contrib_rows = "".join(
        f"<tr><td style='width:28%;'><strong>{_esc(c[0])}</strong></td><td>{_esc(c[1])}</td></tr>"
        for c in pb["contributions"]
    )
    handoff_html = "".join(
        f"<li><strong>{_esc(k)}</strong> {_esc(v)}</li>" for k, v in pb["handoff_protocol"]
    )
    check_html = "".join(f"<li>{_esc(item)}</li>" for item in pb["checklist"])

    return f"""
    <div class="masthead">
      <div class="kicker">B.Tech Final-Year Project Viva Handbook  •  VJTI Mumbai (2026–27)</div>
      <h1>The Overfitting Benchmark: Master Viva Study Guide, Speaking Script &amp; Q&amp;A Pack</h1>
      <p class="sub">Aligned 100% with FYP_Presentation.pptx (16 Main + 5 Backup Slides), FYP_Project_Report.docx &amp; Verified CSV Outputs</p>
      <div class="meta">
        <strong>Team:</strong> Mohnish Pathak (231070031) &nbsp;|&nbsp; Kartikay Pandey (231080048) &nbsp;|&nbsp; Siddhesh Pandey (231070039) &nbsp;|&nbsp; Rushabh Mehta (231070029)<br/>
        <strong>Project Guide:</strong> Dr. Neha Singh &nbsp;|&nbsp; <strong>Department:</strong> Computer Engineering &amp; Information Technology, VJTI Mumbai
      </div>
    </div>

    <h2 class="sec-head">Section 0: Team Playbook &amp; Presentation Overview</h2>

    <div class="card-script">
      <div class="box-label label-teal">The 30-Second Elevator Pitch (Memorize This Core Framing)</div>
      <div>{_esc(pb['elevator_pitch'])}</div>
    </div>

    <div class="card-blue">
      <div class="box-label label-navy">5-Beat Plain-English Story Arc (~12.5 Minutes Total + Live Demo)</div>
      <ul class="tight">{beats_html}</ul>
    </div>

    <h3 class="sub-head">4-Person Presentation Relay Schedule</h3>
    <table class="clean">
      <thead><tr><th>Part</th><th>Speaker &amp; Roll</th><th>Slides</th><th>Target Time</th><th>Core Story Ownership</th></tr></thead>
      <tbody>{relay_rows}</tbody>
    </table>

    <h3 class="sub-head">Individual Contribution Split (Rehearsed Answer for “What Did Each Member Build?”)</h3>
    <table class="clean">
      <thead><tr><th>Team Member</th><th>Primary Technical &amp; Research Ownership</th></tr></thead>
      <tbody>{contrib_rows}</tbody>
    </table>

    <div class="card-blue">
      <div class="box-label label-navy">Team Q&amp;A &amp; Polite Pass-Off Protocol</div>
      <ul class="tight">{handoff_html}</ul>
    </div>

    <div class="card-warn">
      <div class="box-label label-amber">Pre-Viva 5-Minute Logistics Checklist (Do Before Examiners Enter)</div>
      <ul class="tight">{check_html}</ul>
    </div>
    """


def _render_section_1_glossary(glossary: list[tuple[str, str, str]]) -> str:
    rows = "".join(
        f"<tr>"
        f"<td style='width:24%;'><strong>{_esc(term)}</strong></td>"
        f"<td style='width:46%;'>{_esc(expl)}</td>"
        f"<td style='width:30%; color:#334155;'><em>{_esc(analogy)}</em></td>"
        f"</tr>"
        for term, expl, analogy in glossary
    )
    return f"""
    <div class="page-break"></div>
    <h2 class="sec-head">Section 1: Plain-English Concept Glossary (24 Essential Terms)</h2>
    <p style="margin:0 0 8pt 0; font-size:9pt; color:#334155;">
      Every teammate should be able to explain any term below in <strong>one plain sentence</strong> plus a real-world analogy if asked during Q&amp;A.
    </p>
    <table class="clean">
      <thead><tr><th>Concept / Term</th><th>Plain-English Definition</th><th>Real-World Analogy</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    """


def _render_role_pack(role: dict[str, Any], standalone: bool = False) -> str:
    pb_cls = "" if standalone else "page-break"
    pills_html = "".join(
        f"<div class='num-pill'><div class='big'>{_esc(k)}</div><div class='desc'>{_esc(v)}</div></div>"
        for k, v in role["must_know"]
    )

    slides_html = []
    for sl in role["slides"]:
        slides_html.append(
            f"""
            <div class="slide-card">
              <div class="slide-hdr">
                <div class="stitle">Slide {sl['num']}: {_esc(sl['title'])}</div>
                <div class="stime">Target: {_esc(sl['time'])}</div>
              </div>
              <div class="slide-meta-line"><strong>What’s on Screen:</strong> {_esc(sl['on_screen'])}</div>
              <div class="slide-meta-line"><strong>1-Sentence Takeaway (if you blank out):</strong> {_esc(sl['takeaway'])}</div>
              <div class="card-script">
                <div class="box-label label-teal">Speaking Script — Say This Naturally</div>
                <div>“{_esc(sl['script'])}”</div>
              </div>
              <div class="card-warn">
                <div class="box-label label-amber">Watch Out / Do NOT Say</div>
                <div>{_esc(sl['watch_out'])}</div>
              </div>
            </div>
            """
        )

    special_html = ""
    if "demo_script" in role:
        demo_rows = "".join(
            f"<tr><td style='width:28%;'><strong>{_esc(t_step)}</strong></td><td>{_esc(desc)}</td></tr>"
            for t_step, desc in role["demo_script"]
        )
        special_html += f"""
        <h3 class="sub-head">Click-by-Click 2-Minute Live Streamlit Demo Script (http://localhost:8501)</h3>
        <table class="clean">
          <thead><tr><th>Timing &amp; Tab</th><th>Exact Click Sequence &amp; What to Point Out Live</th></tr></thead>
          <tbody>{demo_rows}</tbody>
        </table>
        """

    if "backup_map" in role:
        bk_rows = "".join(
            f"<tr><td style='width:20%;'><strong>{_esc(s_id)}</strong></td><td style='width:30%;'><strong>{_esc(st)}</strong></td><td>{_esc(tp)}</td></tr>"
            for s_id, st, tp in role["backup_map"]
        )
        special_html += f"""
        <h3 class="sub-head">Backup Appendix Slide Jump Map (Slides 17–21 — Q&amp;A On Demand)</h3>
        <table class="clean">
          <thead><tr><th>Jump Key</th><th>Backup Slide Title</th><th>When to Open &amp; Key Talking Points</th></tr></thead>
          <tbody>{bk_rows}</tbody>
        </table>
        """

    qa_html = []
    for idx, (q, a, tag) in enumerate(role["qa"], 1):
        t_cls = "tag-own" if tag.lower().startswith("own") else "tag-pass"
        qa_html.append(
            f"""
            <div class="qa-card">
              <div class="qa-q">Q{idx}. {_esc(q)} <span class="qa-tag {t_cls}">{_esc(tag)}</span></div>
              <div class="qa-a"><strong>A:</strong> {_esc(a)}</div>
            </div>
            """
        )

    standalone_footer = ""
    if standalone:
        standalone_footer = """
        <div class="card-blue" style="margin-top:10pt;">
          <div class="box-label label-navy">Quick Team Pass-Off Reminder</div>
          <div>If pressed on deep math/code outside your slides, give a calm 1-sentence intuition first, then say:
          <em>“At a high level it’s [1-line intuition] — Rushabh / Siddhesh / Kartikay built that exact module, they can walk through the exact details.”</em>
          Stick strictly to our 22 verified references (no unverified external surveys or unofficial bank reports); Harvey et al. = “at least 316 factors”; SPY Reg-ML Full OOS = +0.94.</div>
        </div>
        """

    heading = "" if standalone else f"<h2 class='sec-head'>{_esc(role['section_title'])}</h2>"

    return f"""
    <div class="{pb_cls}"></div>
    {heading}
    <div class="role-banner">
      <div class="role-top">Individual Viva Role Pack  •  The Overfitting Benchmark (VJTI CE-IT 2026–27)</div>
      <div class="role-name">{_esc(role['name'])} ({_esc(role['roll'])}) — {_esc(role['slides_range'])}</div>
      <div class="role-meta">
        <strong>Target Speaking Time:</strong> {_esc(role['duration'])}<br/>
        <strong>Personal Contribution Summary:</strong> {_esc(role['contribution'])}
      </div>
    </div>

    <div class="card-blue">
      <div class="box-label label-navy">Relay Handoff Cues</div>
      <div><strong>Handoff-In:</strong> {_esc(role['handoff_in'])}</div>
      <div style="margin-top:3pt;"><strong>Handoff-Out:</strong> {_esc(role['handoff_out'])}</div>
    </div>

    <h3 class="sub-head">Must-Know Numbers Card (Exact Verified Figures for Your Slides)</h3>
    <div class="num-grid">{pills_html}</div>

    <h3 class="sub-head">Slide-by-Slide Study Notes &amp; Natural Speaking Script</h3>
    {''.join(slides_html)}

    {special_html}

    <h3 class="sub-head">Your Targeted Viva Q&amp;A ({len(role['qa'])} Likely Questions on Your Slides)</h3>
    {''.join(qa_html)}
    {standalone_footer}
    """


def _render_section_6_master_qa(categories: list[dict[str, Any]]) -> str:
    blocks = []
    for cat in categories:
        cards = "".join(
            f"""
            <div class="qa-card">
              <div class="qa-q">{_esc(q)}</div>
              <div class="qa-a"><strong>A:</strong> {_esc(a)}</div>
            </div>
            """
            for q, a in cat["items"]
        )
        blocks.append(f"<h3 class='sub-head'>{_esc(cat['code'])} — {_esc(cat['title'])}</h3>{cards}")

    return f"""
    <div class="page-break"></div>
    <h2 class="sec-head">Section 6: Exhaustive Master Viva Q&amp;A Bank (40 Examiner Questions)</h2>
    <p style="margin:0 0 8pt 0; font-size:9pt; color:#334155;">
      Organized across 6 examiner themes. Every answer leads with plain-English intuition and closes with the exact verified metric from our CSV outputs.
    </p>
    {''.join(blocks)}
    """


def _render_section_7_cheat_sheet(cs: dict[str, Any]) -> str:
    grid_html = []
    for title, bullets in cs["headline_grid"]:
        lis = "".join(f"<li>{_esc(b)}</li>" for b in bullets)
        grid_html.append(f"<div class='cheat-box'><h4>{_esc(title)}</h4><ul>{lis}</ul></div>")

    demo_lis = "".join(f"<li>{_esc(d)}</li>" for d in cs["demo_clicks"])
    bk_lis = "".join(f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>" for k, v in cs["backup_jumps"])
    rule_lis = "".join(f"<li>{_esc(r)}</li>" for r in cs["golden_rules"])

    return f"""
    <div class="cheat-page">
      <div class="cheat-banner">
        <div class="ctitle">1-Page Printable Desk Cheat Sheet — The Overfitting Benchmark</div>
        <div class="csub">VJTI CE-IT VIVA (2026–27)</div>
      </div>

      <div class="cheat-grid">{''.join(grid_html)}</div>

      <div class="cheat-two">
        <div class="cheat-col">
          <h4>2-Minute Live Streamlit Demo Click Sequence (Slide 14)</h4>
          <ul class="nolist">{demo_lis}</ul>
        </div>
        <div class="cheat-col">
          <h4>Backup Appendix Slide Jump Map (Type Number + Enter)</h4>
          <ul>{bk_lis}</ul>
        </div>
      </div>

      <div class="cheat-rules">
        <h4>5 Golden Rules During Examiner Q&amp;A</h4>
        <ul>{rule_lis}</ul>
      </div>
    </div>
    """


def _wrap_html(title: str, body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{_esc(title)}</title>
  <style>{BASE_CSS}</style>
</head>
<body>
{body_html}
</body>
</html>"""


# ---------------------------------------------------------------------------
# PDF Generator & Automated Text Integrity Audit
# ---------------------------------------------------------------------------


def audit_pdf(pdf_path: Path) -> dict[str, Any]:
    reader = pypdf.PdfReader(str(pdf_path))
    pages = len(reader.pages)
    full_text = "\n".join((p.extract_text() or "") for p in reader.pages)

    banned = [
        "Deutsche Bank",
        "65–82%",
        "65-82%",
        "García",
        "Fawcett",
        "+0.95",
        "TODO",
        "TBD",
        "XXXX",
    ]
    # Note: we allow "Never mention Deutsche Bank 42%" in Watch-Out warnings ONLY?
    # Wait: the requirement says: "confirming zero NaN, zero placeholders, zero banned terms ('Deutsche Bank', '65–82%', 'García', 'Fawcett')"!
    # So even inside Watch-Out boxes, we must NOT write those exact banned substrings!
    banned_hits = [b for b in banned if b.lower() in full_text.lower()]
    nan_hits = re.findall(r"\b(?:NaN|nan|null)\b", full_text)
    return {
        "path": str(pdf_path),
        "pages": pages,
        "size_kb": round(pdf_path.stat().st_size / 1024.0, 1),
        "banned_hits": banned_hits,
        "nan_hits": nan_hits,
    }


def build_all_pdfs() -> list[dict[str, Any]]:
    m = load_metrics()
    playbook = get_team_playbook(m)
    glossary = get_glossary_items(m)
    roles = get_role_packs(m)
    qa_cats = get_master_qa_categories(m)
    cheat = get_cheat_sheet(m)

    # 1. Master Handbook PDF
    master_body = "\n".join(
        [
            _render_section_0(playbook),
            _render_section_1_glossary(glossary),
            *[_render_role_pack(r, standalone=False) for r in roles],
            _render_section_6_master_qa(qa_cats),
            _render_section_7_cheat_sheet(cheat),
        ]
    )
    master_pdf = DELIVERABLES_DIR / "Viva_Master_Study_Guide_and_Script.pdf"
    weasyprint.HTML(string=_wrap_html("Viva Master Study Guide & Script", master_body)).write_pdf(str(master_pdf))

    results = [audit_pdf(master_pdf)]

    # 2. Four Standalone Member Role Pack PDFs
    for role in roles:
        rp_body = _render_role_pack(role, standalone=True)
        rp_pdf = ROLE_PACKS_DIR / role["filename"]
        weasyprint.HTML(string=_wrap_html(f"{role['name']} — Viva Role Pack", rp_body)).write_pdf(str(rp_pdf))
        results.append(audit_pdf(rp_pdf))

    return results


if __name__ == "__main__":
    audits = build_all_pdfs()
    print("=== VIVA STUDY GUIDE PDF GENERATION & AUDIT SUMMARY ===")
    all_ok = True
    for a in audits:
        print(
            f"  {Path(a['path']).name:<50} | {a['pages']:>2} pages | {a['size_kb']:>6.1f} KB "
            f"| banned={a['banned_hits']} | nan={a['nan_hits']}"
        )
        if a["banned_hits"] or a["nan_hits"]:
            all_ok = False
    print(f"ALL PDF AUDITS PASSED: {all_ok}")
    sys.exit(0 if all_ok else 1)
