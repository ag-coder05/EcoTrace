from decimal import Decimal, InvalidOperation
import hashlib
from pathlib import Path
import re
from typing import Literal, Optional
import pdfplumber

from ecotrace.schemas.core import Evidence, Fact

HEADER_ALIASES = {
    "equipment": {"equipment", "source", "unit / source", "process unit", "stack / source", "facility unit"},
    "pollutant": {"pollutant", "parameter", "emission parameter", "constituent"},
    "value": {"value", "projected value", "projected", "emission", "concentration", "level"},
    "unit": {"unit", "units"},
    "time_basis": {"basis", "time basis", "averaging period", "measurement basis", "type"},
    "scenario": {"scenario", "operating scenario", "condition", "mode"},
}

QUALIFIER_RE = re.compile(r"^\s*(<=|>=|<|>|=)?\s*([0-9]+(?:\.[0-9]+)?)\s*(.*)$")


def compute_file_hash(pdf_path: str | Path) -> str:
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:16]


def _normalize_header(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _map_columns(header_row: list[Optional[str]]) -> dict[str, int]:
    col_map: dict[str, int] = {}
    for idx, raw_cell in enumerate(header_row):
        norm = _normalize_header(raw_cell)
        for canonical, aliases in HEADER_ALIASES.items():
            if norm in aliases and canonical not in col_map:
                col_map[canonical] = idx
    return col_map


def _parse_measurement(
    raw_value: str,
    explicit_unit: str = "",
) -> tuple[Optional[Decimal], Literal["=", "<", "<=", ">", ">=", "BDL", "ND", "unknown"], str]:
    cleaned = raw_value.strip()
    upper = cleaned.upper()

    if upper in {"BDL", "BELOW DETECTION LIMIT"}:
        return None, "BDL", explicit_unit.strip()
    if upper in {"ND", "NOT DETECTED", "N.D."}:
        return None, "ND", explicit_unit.strip()

    match = QUALIFIER_RE.match(cleaned)
    if not match:
        return None, "=", explicit_unit.strip()

    raw_qual, num_str, trailing_unit = match.groups()
    qualifier: Literal["=", "<", "<=", ">", ">=", "BDL", "ND", "unknown"] = raw_qual or "="  # type: ignore[assignment]
    unit = explicit_unit.strip() or trailing_unit.strip()

    try:
        numeric_val = Decimal(num_str)
    except InvalidOperation:
        numeric_val = None

    return numeric_val, qualifier, unit


def parse_proposal_pdf(
    pdf_path: str | Path,
    document_id: Optional[str] = None,
) -> tuple[list[Evidence], list[Fact], list[str]]:
    """
    Parse a proposal PDF into:
      - Evidence records with page index, cell coordinates, and bounding boxes
      - Deterministically extracted Fact records from recognized emission tables
      - Raw page text snippets (for downstream LLM extraction on non-table prose)
    """
    path = Path(pdf_path)
    doc_id = document_id or f"doc-{compute_file_hash(path)}"

    evidences: list[Evidence] = []
    facts: list[Fact] = []
    page_texts: list[str] = []
    fact_counter = 1

    with pdfplumber.open(path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_texts.append(page.extract_text() or "")
            found_tables = page.find_tables()

            for tbl_idx, table in enumerate(found_tables):
                extracted_rows = table.extract()
                if not extracted_rows or len(extracted_rows) < 2:
                    continue

                col_map = _map_columns(extracted_rows[0])
                if not {"equipment", "pollutant", "value"}.issubset(col_map.keys()):
                    continue

                for row_idx in range(1, len(extracted_rows)):
                    row_vals = extracted_rows[row_idx]
                    if not row_vals or all(not (c or "").strip() for c in row_vals):
                        continue

                    eq_col = col_map["equipment"]
                    pol_col = col_map["pollutant"]
                    val_col = col_map["value"]

                    equipment = (row_vals[eq_col] or "").strip()
                    pollutant = (row_vals[pol_col] or "").strip()
                    raw_val = (row_vals[val_col] or "").strip()
                    if not equipment or not pollutant or not raw_val:
                        continue

                    unit_raw = (row_vals[col_map["unit"]] or "").strip() if "unit" in col_map else ""
                    time_basis = (
                        (row_vals[col_map["time_basis"]] or "").strip()
                        if "time_basis" in col_map
                        else "stack_emission"
                    )
                    scenario = (
                        (row_vals[col_map["scenario"]] or "").strip()
                        if "scenario" in col_map
                        else "normal_operation"
                    ) or "normal_operation"

                    # Capture exact bounding box of the value cell when available
                    cell_bbox = None
                    if row_idx < len(table.rows) and val_col < len(table.rows[row_idx].cells):
                        raw_bbox = table.rows[row_idx].cells[val_col]
                        if raw_bbox is not None:
                            cell_bbox = tuple(round(float(coord), 2) for coord in raw_bbox)

                    numeric_val, qualifier, resolved_unit = _parse_measurement(raw_val, unit_raw)
                    ev_id = f"{doc_id}-p{page_idx + 1}-t{tbl_idx + 1}-r{row_idx}-c{val_col}"
                    row_summary = " | ".join((c or "").strip() for c in row_vals)

                    evidences.append(
                        Evidence(
                            evidence_id=ev_id,
                            document_id=doc_id,
                            page_index=page_idx,
                            printed_page=str(page_idx + 1),
                            bbox=cell_bbox,  # type: ignore[arg-type]
                            extracted_text=row_summary,
                            table_cell=(row_idx, val_col),
                        )
                    )
                    facts.append(
                        Fact(
                            fact_id=f"fact-{fact_counter:03d}",
                            evidence_id=ev_id,
                            equipment_id=equipment,
                            scenario=scenario,
                            pollutant=pollutant,
                            raw_value=raw_val,
                            numeric_value=numeric_val,
                            qualifier=qualifier,
                            unit=resolved_unit,
                            time_basis=time_basis or None,
                            extraction_confidence=1.0,
                        )
                    )
                    fact_counter += 1

    return evidences, facts, page_texts