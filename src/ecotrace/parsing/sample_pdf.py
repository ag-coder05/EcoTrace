from pathlib import Path
from fpdf import FPDF


def build_sample_steel_pdf(output_path: Path) -> Path:
    """Generate a realistic 2-page synthetic Steel Plant PFR PDF with a cross-section conflict."""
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
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        6,
        "Pre-Feasibility Report (PFR) for 0.5 MTPA Steel Melting Shop & Blast Furnace expansion. "
        "Note: Executive Summary Table 1.1 reflects initial startup commissioning estimates.",
    )
    pdf.ln(4)
    draw_table(
        headers=["Equipment", "Pollutant", "Projected Value", "Unit", "Basis"],
        rows=[
            ["EAF-1", "PM", "42", "mg/Nm3", "stack_emission"],
            ["BF-1", "PM", "48", "mg/Nm3", "stack_emission"],
        ],
        widths=[40, 28, 35, 30, 45],
    )

    # Page 2: Chapter 4 Detailed Table (contradicts EAF-1 PM as 65 mg/Nm3 + ambient PM10 = 106)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Chapter 4 - Detailed Engineering Emissions Table")
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        6,
        "Projected full-load stack emissions and cumulative ambient airshed concentrations "
        "(baseline 82 ug/m3 + modeled increment 24 ug/m3 = 106 ug/m3).",
    )
    pdf.ln(4)
    draw_table(
        headers=["Equipment", "Pollutant", "Projected Value", "Unit", "Basis"],
        rows=[
            ["EAF-1", "PM", "65", "mg/Nm3", "stack_emission"],
            ["Plant Boundary", "PM10", "106", "ug/m3", "24h_avg"],
        ],
        widths=[40, 28, 35, 30, 45],
    )
    pdf.ln(6)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        6,
        "Effluent & Thermal Notes: Post-ETP Coke Oven Effluent Phenol is projected at 0.8 mg/L "
        "(effluent_discharge), while Rolling Mill cooling water discharge Temperature is projected "
        "at 45 degC (effluent_discharge) prior to cooling tower installation.",
    )
    pdf.output(str(output_path))
    return output_path