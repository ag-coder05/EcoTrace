from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


class FindingStatus(str, Enum):
    PASS = "PASS"
    EXCEEDANCE = "EXCEEDANCE"
    CONFLICT = "CONFLICT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    REVIEW_RULE = "REVIEW_RULE"
    INCOMPATIBLE = "INCOMPATIBLE"
    REVIEW_VALUE = "REVIEW_VALUE"


class Evidence(BaseModel):
    evidence_id: str
    document_id: str
    page_index: int  # 0-based PDF page index
    printed_page: Optional[str] = None
    bbox: Optional[tuple[float, float, float, float]] = None  # (x0, top, x1, bottom)
    extracted_text: str
    table_cell: Optional[tuple[int, int]] = None  # (row_idx, col_idx)
    parser_version: str = "pdfplumber-v1"


class Fact(BaseModel):
    fact_id: str
    evidence_id: str
    equipment_id: str
    scenario: str = "normal_operation"
    pollutant: str
    raw_value: str
    numeric_value: Optional[Decimal] = None
    qualifier: Literal["=", "<", "<=", ">", ">=", "BDL", "ND", "unknown"] = "="
    unit: str
    time_basis: Optional[str] = None  # e.g., "stack_instantaneous", "24h_avg"
    reference_conditions: Optional[str] = None  # e.g., "Nm3_dry"
    extraction_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Rule(BaseModel):
    rule_id: str
    revision: str
    industry: str
    equipment_types: list[str]
    pollutant: str
    unit: str
    time_basis: str
    operator: Literal["<=", "<", ">=", ">", "=="]
    threshold: Decimal
    clause_citation: str
    clause_text: str
    verified: bool = True


class Finding(BaseModel):
    finding_id: str
    audit_id: str
    status: FindingStatus
    fact_ids: list[str]
    rule_id: Optional[str] = None
    rule_revision: Optional[str] = None
    measured_value: Optional[Decimal] = None
    threshold_value: Optional[Decimal] = None
    unit: Optional[str] = None
    exceedance_delta: Optional[Decimal] = None
    exceedance_pct: Optional[Decimal] = None
    reason: str
    calculation_trace: Optional[str] = None
    version: int = 1


class ReviewCorrection(BaseModel):
    prior_version: int
    reviewer: str
    corrected_scenario: Optional[str] = None
    corrected_value: Optional[Decimal] = None
    exclude_fact_id: Optional[str] = None
    justification: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))