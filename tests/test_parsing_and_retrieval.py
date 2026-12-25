from decimal import Decimal
from pathlib import Path
from fpdf import FPDF

from ecotrace.checks.engine import load_rule_pack, run_compliance_checks
from ecotrace.parsing.pdf_parser import parse_proposal_pdf
from ecotrace.retrieval.hybrid import HybridRuleRetriever
from ecotrace.schemas.core import FindingStatus

STEEL_RULES = load_rule_pack(Path("packs/steel/rules.yaml"))


def _build_sample_steel_pdf(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    def draw_table(headers: list[str], rows: list[list[str]], widths: list[int]) -> None:
        pdf.set_font("Helvetica", "B", 9)
        for h, w in zip(headers, widths):
            pdf.cell(w, 8, h, border=1)
        pdf.ln(8)
        pdf.set_font("Helvetica", "", 9)
        for row in rows:
            for cell, w in zip(row, widths):
                pdf.cell(w, 8, cell, border=1)
            pdf.ln(8)

    # Page 1: Executive Summary (reports EAF-1 PM as 42 mg/Nm3)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Kalinga Integrated Steel Proposal - Executive Summary")
    pdf.ln(12)
    draw_table(
        headers=["Equipment", "Pollutant", "Projected Value", "Unit", "Basis"],
        rows=[
            ["EAF-1", "PM", "42", "mg/Nm3", "stack_emission"],
            ["BF-1", "PM", "48", "mg/Nm3", "stack_emission"],
        ],
        widths=[40, 28, 35, 30, 45],
    )

    # Page 2: Detailed Engineering Table (contradicts EAF-1 PM as 65 mg/Nm3 + ambient PM10 = 106)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Chapter 4 - Detailed Projected Emissions Table")
    pdf.ln(12)
    draw_table(
        headers=["Equipment", "Pollutant", "Projected Value", "Unit", "Basis"],
        rows=[
            ["EAF-1", "PM", "65", "mg/Nm3", "stack_emission"],
            ["Plant Boundary", "PM10", "106", "ug/m3", "24h_avg"],
        ],
        widths=[40, 28, 35, 30, 45],
    )
    pdf.output(str(output_path))


def test_pdf_to_findings_end_to_end(tmp_path: Path):
    pdf_file = tmp_path / "sample_steel_pfr.pdf"
    _build_sample_steel_pdf(pdf_file)

    evidences, facts, pages = parse_proposal_pdf(pdf_file, document_id="steel-demo-01")
    assert len(pages) == 2
    assert len(facts) == 4
    assert len(evidences) == 4

    # Verify coordinate-level provenance was preserved on both pages
    assert evidences[0].page_index == 0
    assert evidences[2].page_index == 1
    assert all(ev.bbox is not None and len(ev.bbox) == 4 for ev in evidences)

    # Run parsed facts straight into deterministic compliance engine
    findings = run_compliance_checks("AUDIT-PDF-01", facts, STEEL_RULES)
    by_status = {f.status: f for f in findings}

    assert FindingStatus.CONFLICT in by_status
    assert FindingStatus.PASS in by_status
    assert FindingStatus.EXCEEDANCE in by_status
    assert by_status[FindingStatus.EXCEEDANCE].exceedance_delta == Decimal("6")


def test_hybrid_retriever_ranks_correct_cpcb_clause():
    retriever = HybridRuleRetriever(STEEL_RULES, use_gemini_embeddings=False)

    eaf_results = retriever.search("Electric Arc Furnace EAF stack PM particulate emission mg/Nm3")
    assert eaf_results[0].rule.rule_id == "CPCB-STEEL-EAF-PM"
    assert eaf_results[0].bm25_rank == 1
    assert eaf_results[0].rrf_score > 0

    ambient_results = retriever.search("Plant Boundary ambient air 24h average PM10 ug/m3 NAAQS")
    assert ambient_results[0].rule.rule_id == "CPCB-NAAQS-PM10-24H"