from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any, Optional
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from ecotrace.agent.workflow import run_audit_workflow
from ecotrace.checks.engine import apply_review_correction, load_rule_pack, run_compliance_checks
from ecotrace.parsing.pdf_parser import compute_file_hash
from ecotrace.parsing.sample_pdf import build_sample_steel_pdf
from ecotrace.schemas.core import Evidence, Fact, Finding, FindingStatus, ReviewCorrection, Rule

load_dotenv()

MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # 4 MB limit for Vercel Functions
REPO_ROOT = Path(__file__).resolve().parents[3]
PACKS_ROOT = REPO_ROOT / "packs"
UI_HTML_PATH = Path(__file__).resolve().parents[1] / "ui" / "index.html"

app = FastAPI(
    title="EcoTrace AI Compliance API",
    version="1.0.0",
    description="Multi-industry environmental proposal screening powered by LangGraph, Hybrid RAG, and deterministic Decimal checks.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory audit store for warm sessions; UI also supports stateless serverless fallback
AUDITS: dict[str, dict[str, Any]] = {}


class ReviewRequest(ReviewCorrection):
    target_fact_id: str
    # Optional serverless cold-start fallback fields sent by the web UI
    fallback_industry: Optional[str] = None
    fallback_facts: Optional[list[Fact]] = None
    fallback_evidences: Optional[list[Evidence]] = None


def _status_counts(findings: list[Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.status.value] = counts.get(f.status.value, 0) + 1
    return counts


def _enrich_findings(record: dict[str, Any]) -> list[dict[str, Any]]:
    facts_by_id: dict[str, Fact] = {f.fact_id: f for f in record["facts"]}
    ev_by_id: dict[str, Evidence] = {e.evidence_id: e for e in record["evidences"]}
    rules_by_id: dict[str, Rule] = {r.rule_id: r for r in record["rules"]}

    enriched = []
    for finding in record["findings"]:
        linked_facts = [
            facts_by_id[fid].model_dump(mode="json")
            for fid in finding.fact_ids
            if fid in facts_by_id
        ]
        linked_evs = [
            ev_by_id[facts_by_id[fid].evidence_id].model_dump(mode="json")
            for fid in finding.fact_ids
            if fid in facts_by_id and facts_by_id[fid].evidence_id in ev_by_id
        ]
        matched_rule = (
            rules_by_id[finding.rule_id].model_dump(mode="json")
            if finding.rule_id and finding.rule_id in rules_by_id
            else None
        )
        enriched.append(
            {
                "finding": finding.model_dump(mode="json"),
                "facts": linked_facts,
                "evidences": linked_evs,
                "rule": matched_rule,
            }
        )
    return enriched


def _serialize_full_audit(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "audit_id": record["audit_id"],
        "filename": record["filename"],
        "file_hash": record["file_hash"],
        "industry": record["industry"],
        "review_date": record["review_date"],
        "created_at": record["created_at"],
        "stage": record["stage"],
        "counts": _status_counts(record["findings"]),
        "critic_passed": record["critic_passed"],
        "critic_warnings": record["critic_warnings"],
        "llm_rejected_quotes": record.get("llm_rejected_quotes", []),
        "retrieval_traces": record["retrieval_traces"],
        "executive_summary": record["executive_summary"],
        "telemetry": record.get("telemetry", {}),
        "items": _enrich_findings(record),
        "all_facts": [f.model_dump(mode="json") for f in record["facts"]],
        "all_evidences": [e.model_dump(mode="json") for e in record["evidences"]],
        "review_history": record["reviews"],
    }


def _store_audit_result(
    audit_id: str,
    filename: str,
    file_hash: str,
    industry: str,
    review_date: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    record = {
        "audit_id": audit_id,
        "filename": filename,
        "file_hash": file_hash,
        "industry": industry,
        "review_date": review_date,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": state["stage"],
        "evidences": state["evidences"],
        "facts": state["facts"],
        "rules": state["rules"],
        "findings": state["findings"],
        "retrieval_traces": state["retrieval_traces"],
        "critic_passed": state["critic_passed"],
        "critic_warnings": state["critic_warnings"],
        "llm_rejected_quotes": state.get("llm_rejected_quotes", []),
        "executive_summary": state["executive_summary"],
        "telemetry": state.get("telemetry", {}),
        "reviews": [],
    }
    AUDITS[audit_id] = record
    return record


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_dashboard() -> HTMLResponse:
    return HTMLResponse(content=UI_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "ecotrace-api", "version": "1.0.0"}


@app.post("/api/audits", status_code=201)
async def create_audit(
    file: UploadFile = File(...),
    industry: str = Form("steel"),
    review_date: str = Form("2026-12-25"),
) -> dict[str, Any]:
    pack_path = PACKS_ROOT / industry / "rules.yaml"
    if not pack_path.exists():
        raise HTTPException(status_code=400, detail=f"Unsupported industry pack: '{industry}'")

    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 4 MB upload limit.")

    audit_id = f"AUD-{uuid.uuid4().hex[:8].upper()}"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        file_hash = compute_file_hash(tmp_path)
        state = run_audit_workflow(
            audit_id=audit_id,
            pdf_path=tmp_path,
            industry=industry,
            pack_path=pack_path,
        )
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    record = _store_audit_result(
        audit_id=audit_id,
        filename=file.filename or "proposal.pdf",
        file_hash=file_hash,
        industry=industry,
        review_date=review_date,
        state=state,
    )
    return _serialize_full_audit(record)


@app.post("/api/audits/sample", status_code=201)
def create_sample_audit(industry: str = "steel", review_date: str = "2026-12-25") -> dict[str, Any]:
    """One-click demo: generates a 2-page synthetic Steel PFR PDF and runs the full LangGraph pipeline."""
    pack_path = PACKS_ROOT / industry / "rules.yaml"
    if not pack_path.exists():
        raise HTTPException(status_code=400, detail=f"Unsupported industry pack: '{industry}'")

    audit_id = f"AUD-{uuid.uuid4().hex[:8].upper()}"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp_path = Path(tmp.name)
        build_sample_steel_pdf(tmp_path)
        file_hash = compute_file_hash(tmp_path)
        state = run_audit_workflow(
            audit_id=audit_id,
            pdf_path=tmp_path,
            industry=industry,
            pack_path=pack_path,
        )
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    record = _store_audit_result(
        audit_id=audit_id,
        filename="kalinga_steel_pfr_sample.pdf",
        file_hash=file_hash,
        industry=industry,
        review_date=review_date,
        state=state,
    )
    return _serialize_full_audit(record)


@app.get("/api/audits/{audit_id}")
def get_audit(audit_id: str) -> dict[str, Any]:
    record = AUDITS.get(audit_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Audit {audit_id} not found.")
    return {
        "audit_id": record["audit_id"],
        "filename": record["filename"],
        "file_hash": record["file_hash"],
        "industry": record["industry"],
        "review_date": record["review_date"],
        "created_at": record["created_at"],
        "stage": record["stage"],
        "counts": _status_counts(record["findings"]),
        "critic_passed": record["critic_passed"],
        "critic_warnings": record["critic_warnings"],
        "retrieval_traces": record["retrieval_traces"],
        "executive_summary": record["executive_summary"],
        "review_count": len(record["reviews"]),
    }


@app.get("/api/audits/{audit_id}/findings")
def get_audit_findings(audit_id: str) -> dict[str, Any]:
    record = AUDITS.get(audit_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Audit {audit_id} not found.")
    return {
        "audit_id": audit_id,
        "stage": record["stage"],
        "counts": _status_counts(record["findings"]),
        "items": _enrich_findings(record),
    }


@app.post("/api/audits/{audit_id}/findings/{finding_id}/reviews")
def review_finding(audit_id: str, finding_id: str, req: ReviewRequest) -> dict[str, Any]:
    """Apply a human reviewer correction with optimistic concurrency and rerun affected checks."""
    record = AUDITS.get(audit_id)

    # Serverless cold-start recovery if UI provides the audit snapshot
    if not record and req.fallback_facts and req.fallback_industry:
        pack_path = PACKS_ROOT / req.fallback_industry / "rules.yaml"
        if pack_path.exists():
            rules = load_rule_pack(pack_path)
            findings = [
                f.model_copy(update={"version": req.prior_version})
                for f in run_compliance_checks(audit_id, req.fallback_facts, rules)
            ]
            record = {
                "audit_id": audit_id,
                "filename": "recovered_session.pdf",
                "file_hash": "recovered",
                "industry": req.fallback_industry,
                "review_date": "2026-12-25",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "stage": "REVIEW",
                "evidences": req.fallback_evidences or [],
                "facts": req.fallback_facts,
                "rules": rules,
                "findings": findings,
                "retrieval_traces": {},
                "critic_passed": True,
                "critic_warnings": [],
                "llm_rejected_quotes": [],
                "executive_summary": "",
                "reviews": [],
            }
            AUDITS[audit_id] = record

    if not record:
        raise HTTPException(status_code=404, detail=f"Audit {audit_id} not found.")

    target = next((f for f in record["findings"] if f.finding_id == finding_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Finding {finding_id} not found.")

    if target.version != req.prior_version:
        raise HTTPException(
            status_code=409,
            detail=f"Version conflict: expected {target.version}, got {req.prior_version}.",
        )

    if req.target_fact_id not in target.fact_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Fact {req.target_fact_id} does not belong to finding {finding_id}.",
        )

    next_version = target.version + 1
    updated_facts = apply_review_correction(record["facts"], req.target_fact_id, req)
    rerun_findings = [
        f.model_copy(update={"version": next_version})
        for f in run_compliance_checks(audit_id, updated_facts, record["rules"])
    ]

    record["facts"] = updated_facts
    record["findings"] = rerun_findings
    record["stage"] = "REVIEWED"
    record["reviews"].append(
        {
            "finding_id": finding_id,
            "target_fact_id": req.target_fact_id,
            "new_version": next_version,
            "reviewer": req.reviewer,
            "corrected_scenario": req.corrected_scenario,
            "corrected_value": str(req.corrected_value) if req.corrected_value is not None else None,
            "justification": req.justification,
            "timestamp": req.timestamp.isoformat(),
        }
    )

    return _serialize_full_audit(record)


@app.get("/api/audits/{audit_id}/report")
def export_audit_report(audit_id: str) -> dict[str, Any]:
    """Export reproducible JSON audit report, always including an unresolved_items section."""
    record = AUDITS.get(audit_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Audit {audit_id} not found.")

    if record["stage"] == "REVIEWED":
        record["stage"] = "EXPORTED"

    definitive_statuses = {FindingStatus.PASS, FindingStatus.EXCEEDANCE}
    unresolved = [
        f.model_dump(mode="json")
        for f in record["findings"]
        if f.status not in definitive_statuses
    ]

    return {
        "audit_id": record["audit_id"],
        "filename": record["filename"],
        "file_hash": record["file_hash"],
        "industry": record["industry"],
        "review_date": record["review_date"],
        "stage": record["stage"],
        "critic_passed": record["critic_passed"],
        "counts": _status_counts(record["findings"]),
        "executive_summary": record["executive_summary"],
        "telemetry": record.get("telemetry", {}),
        "findings": _enrich_findings(record),
        "unresolved_items": unresolved,
        "review_history": record["reviews"],
    }