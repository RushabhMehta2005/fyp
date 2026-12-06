"""Master script building the complete VJTI Final Year Project Report (FYP_Project_Report.docx).

Dynamically loads ALL quantitative tables from outputs/tables/*.csv, embeds all
12 crisp 300-DPI figures from outputs/figures/, renders numbered 300-DPI LaTeX
equations, and applies official VJTI CE-IT A4 formatting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TABLES_DIR
from scripts.report_content_1_4 import (
    build_chapter_1,
    build_chapter_2,
    build_chapter_3,
    build_chapter_4,
)
from scripts.report_content_5_8 import (
    build_appendix_a,
    build_chapter_5,
    build_chapter_6,
    build_chapter_7,
    build_chapter_8,
)
from scripts.report_helpers import (
    DELIVERABLES_DIR,
    build_front_matter,
    init_document,
    start_main_body_section,
)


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


def build_report() -> Path:
    tables = load_all_tables()
    doc = init_document()

    # Section 0: Front Matter (suppressed headers/footers)
    build_front_matter(doc, tables)

    # Section 1: Main Body (empty header + centered Arabic PAGE numbers starting at 1)
    start_main_body_section(doc)

    build_chapter_1(doc)
    build_chapter_2(doc)
    build_chapter_3(doc, tables)
    build_chapter_4(doc)
    build_chapter_5(doc, tables)
    build_chapter_6(doc, tables)
    build_chapter_7(doc, tables)
    build_chapter_8(doc)
    build_appendix_a(doc)

    out_path = DELIVERABLES_DIR / "FYP_Project_Report.docx"
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    out = build_report()
    print(f"Successfully generated VJTI FYP Report: {out} ({out.stat().st_size / 1024:.1f} KB)")
