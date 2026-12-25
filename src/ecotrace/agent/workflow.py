import os
from pathlib import Path
import time
from typing import Any, Literal, TypedDict
from langgraph.graph import END, START, StateGraph

from ecotrace.checks.engine import load_rule_pack, run_compliance_checks
from ecotrace.parsing.llm_extractor import extract_prose_facts_with_llm
from ecotrace.parsing.pdf_parser import parse_proposal_pdf
from ecotrace.retrieval.hybrid import HybridRuleRetriever
from ecotrace.schemas.core import Evidence, Fact, Finding, FindingStatus, Rule

REPO_ROOT = Path(__file__).resolve().parents[3]

# Published standard API rates (USD per 1M tokens: input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}
DEFAULT_PRICING_PER_1M = (0.30, 2.50)


def _estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, DEFAULT_PRICING_PER_1M)
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


def _copy_telemetry(state: "AuditState") -> dict[str, Any]:
    base = dict(state.get("telemetry") or {})
    base["stage_latencies_ms"] = dict(base.get("stage_latencies_ms") or {})
    return base


class AuditState(TypedDict):
    audit_id: str
    industry: str
    pdf_path: str
    pack_path: str
    evidences: list[Evidence]
    facts: list[Fact]
    page_texts: list[str]
    llm_rejected_quotes: list[str]
    rules: list[Rule]
    retrieval_traces: dict[str, list[dict[str, Any]]]
    findings: list[Finding]
    critic_warnings: list[str]
    critic_passed: bool
    retries: int
    executive_summary: str
    telemetry: dict[str, Any]
    stage: str


def _extract_facts_node(state: AuditState) -> dict[str, Any]:
    t0 = time.perf_counter()
    doc_id = f"doc-{state['audit_id']}"
    evidences, facts, page_texts = parse_proposal_pdf(
        state["pdf_path"],
        document_id=doc_id,
    )
    prose_evs, prose_facts, rejected, prose_usage = extract_prose_facts_with_llm(
        page_texts=page_texts,
        document_id=doc_id,
        existing_facts=facts,
        industry=state["industry"],
    )

    telemetry = _copy_telemetry(state)
    telemetry["stage_latencies_ms"]["extract_facts"] = round((time.perf_counter() - t0) * 1000, 2)
    telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + prose_usage["input_tokens"]
    telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + prose_usage["output_tokens"]
    telemetry["llm_calls"] = telemetry.get("llm_calls", 0) + prose_usage["llm_calls"]
    telemetry["table_facts_count"] = len(facts)
    telemetry["prose_proposed_count"] = prose_usage["proposed_count"]
    telemetry["prose_accepted_count"] = prose_usage["accepted_count"]
    telemetry["prose_rejected_count"] = prose_usage["rejected_count"]

    return {
        "evidences": evidences + prose_evs,
        "facts": facts + prose_facts,
        "page_texts": page_texts,
        "llm_rejected_quotes": rejected,
        "telemetry": telemetry,
        "stage": "EXTRACTED",
    }


def _retrieve_rules_node(state: AuditState) -> dict[str, Any]:
    t0 = time.perf_counter()
    rules = load_rule_pack(state["pack_path"])
    retriever = HybridRuleRetriever(
        rules,
        collection_name=f"rules_{state['industry']}",
    )

    traces: dict[str, list[dict[str, Any]]] = {}
    seen_queries: set[tuple[str, str, str]] = set()
    for fact in state["facts"]:
        q_key = (fact.equipment_id, fact.pollutant, fact.time_basis or "")
        if q_key in seen_queries:
            continue
        seen_queries.add(q_key)

        query = f"{state['industry']} {fact.equipment_id} {fact.pollutant} {fact.unit} {fact.time_basis or ''}"
        hits = retriever.search(query, top_k=3)
        traces[f"{fact.equipment_id} | {fact.pollutant}"] = [
            {
                "rule_id": h.rule.rule_id,
                "rrf_score": h.rrf_score,
                "bm25_rank": h.bm25_rank,
                "dense_rank": h.dense_rank,
                "embedding_backend": h.embedding_backend,
            }
            for h in hits
        ]

    telemetry = _copy_telemetry(state)
    telemetry["stage_latencies_ms"]["retrieve_rules"] = round((time.perf_counter() - t0) * 1000, 2)
    telemetry["embedding_backend"] = retriever.embedding_backend

    return {
        "rules": rules,
        "retrieval_traces": traces,
        "telemetry": telemetry,
        "stage": "MATCHED",
    }


def _run_checks_node(state: AuditState) -> dict[str, Any]:
    t0 = time.perf_counter()
    findings = run_compliance_checks(
        audit_id=state["audit_id"],
        facts=state["facts"],
        rules=state["rules"],
    )
    telemetry = _copy_telemetry(state)
    telemetry["stage_latencies_ms"]["run_checks"] = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "findings": findings,
        "telemetry": telemetry,
        "stage": "CHECKED",
    }


def _build_deterministic_summary(audit_id: str, industry: str, findings: list[Finding]) -> str:
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.status.value] = counts.get(f.status.value, 0) + 1
    parts = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    return (
        f"Audit {audit_id} ({industry} pack) evaluated {len(findings)} compliance group(s) "
        f"({parts or 'no findings'}). All PASS/EXCEEDANCE verdicts are backed by Decimal "
        "arithmetic and source cell coordinates; CONFLICTS require reviewer resolution."
    )


def _extract_llm_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return " ".join(p.strip() for p in parts if p.strip())
    return str(content).strip()


def _generate_executive_summary(
    audit_id: str,
    industry: str,
    findings: list[Finding],
) -> tuple[str, dict[str, int]]:
    fallback = _build_deterministic_summary(audit_id, industry, findings)
    usage = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or os.getenv("ECOTRACE_ENABLE_LLM", "true").lower() != "true":
        return fallback, usage

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
        bullet_lines = "\n".join(
            f"- [{f.status.value}] {f.finding_id}: {f.reason} (trace: {f.calculation_trace or 'N/A'})"
            for f in findings
        )
        prompt = (
            "You are an environmental compliance assistant summarizing verified screening results "
            "for a Pollution Control Board officer. Write a crisp 3-sentence executive summary "
            "strictly from the verified findings below. Do not invent numbers, rules, or pass verdicts.\n\n"
            f"Audit ID: {audit_id} | Industry: {industry}\n{bullet_lines}"
        )
        response = llm.invoke(prompt)
        usage_meta = getattr(response, "usage_metadata", None) or {}
        usage["input_tokens"] = int(usage_meta.get("input_tokens", 0) or 0)
        usage["output_tokens"] = int(usage_meta.get("output_tokens", 0) or 0)
        usage["llm_calls"] = 1
        text = _extract_llm_text(response.content)
        return text or fallback, usage
    except Exception:
        return fallback, usage


def _critic_verify_node(state: AuditState) -> dict[str, Any]:
    """Verify every definitive finding has evidence links, rule IDs, traces, and no hidden conflict."""
    t0 = time.perf_counter()
    evidence_ids = {e.evidence_id for e in state["evidences"]}
    facts_by_id = {f.fact_id: f for f in state["facts"]}
    warnings: list[str] = []

    for finding in state["findings"]:
        if not finding.fact_ids:
            warnings.append(f"{finding.finding_id}: missing linked fact_ids.")
        for fid in finding.fact_ids:
            fact = facts_by_id.get(fid)
            if not fact or fact.evidence_id not in evidence_ids:
                warnings.append(f"{finding.finding_id}: fact {fid} has broken evidence link.")

        if finding.status in {FindingStatus.PASS, FindingStatus.EXCEEDANCE}:
            if not finding.rule_id or not finding.calculation_trace:
                warnings.append(f"{finding.finding_id}: definitive verdict missing rule_id or calculation_trace.")

        if finding.status == FindingStatus.PASS:
            distinct_vals = {
                facts_by_id[fid].numeric_value
                for fid in finding.fact_ids
                if fid in facts_by_id and facts_by_id[fid].numeric_value is not None
            }
            if len(distinct_vals) > 1:
                warnings.append(f"{finding.finding_id}: false reassurance detected (conflicting values marked PASS).")

    passed = len(warnings) == 0
    retries = state["retries"] if passed else state["retries"] + 1
    summary, summary_usage = _generate_executive_summary(
        state["audit_id"], state["industry"], state["findings"]
    )

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    telemetry = _copy_telemetry(state)
    telemetry["stage_latencies_ms"]["critic_verify"] = round((time.perf_counter() - t0) * 1000, 2)
    telemetry["model"] = model_name
    telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + summary_usage["input_tokens"]
    telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + summary_usage["output_tokens"]
    telemetry["total_tokens"] = telemetry["input_tokens"] + telemetry["output_tokens"]
    telemetry["llm_calls"] = telemetry.get("llm_calls", 0) + summary_usage["llm_calls"]
    telemetry["estimated_cost_usd"] = _estimate_cost_usd(
        model_name, telemetry["input_tokens"], telemetry["output_tokens"]
    )

    return {
        "critic_warnings": warnings,
        "critic_passed": passed,
        "retries": retries,
        "executive_summary": summary,
        "telemetry": telemetry,
        "stage": "REVIEW",
    }


def _route_after_critic(state: AuditState) -> Literal["run_checks", "__end__"]:
    if not state["critic_passed"] and state["retries"] <= 1:
        return "run_checks"
    return END


def build_audit_graph():
    graph = StateGraph(AuditState)
    graph.add_node("extract_facts", _extract_facts_node)
    graph.add_node("retrieve_rules", _retrieve_rules_node)
    graph.add_node("run_checks", _run_checks_node)
    graph.add_node("critic_verify", _critic_verify_node)

    graph.add_edge(START, "extract_facts")
    graph.add_edge("extract_facts", "retrieve_rules")
    graph.add_edge("retrieve_rules", "run_checks")
    graph.add_edge("run_checks", "critic_verify")
    graph.add_conditional_edges(
        "critic_verify",
        _route_after_critic,
        {"run_checks": "run_checks", END: END},
    )
    return graph.compile()


AUDIT_GRAPH = build_audit_graph()


def run_audit_workflow(
    audit_id: str,
    pdf_path: str | Path,
    industry: str = "steel",
    pack_path: str | Path | None = None,
) -> AuditState:
    resolved_pack = Path(pack_path) if pack_path else REPO_ROOT / "packs" / industry / "rules.yaml"
    t0 = time.perf_counter()
    initial_state: AuditState = {
        "audit_id": audit_id,
        "industry": industry,
        "pdf_path": str(pdf_path),
        "pack_path": str(resolved_pack),
        "evidences": [],
        "facts": [],
        "page_texts": [],
        "llm_rejected_quotes": [],
        "rules": [],
        "retrieval_traces": {},
        "findings": [],
        "critic_warnings": [],
        "critic_passed": False,
        "retries": 0,
        "executive_summary": "",
        "telemetry": {"stage_latencies_ms": {}, "input_tokens": 0, "output_tokens": 0, "llm_calls": 0},
        "stage": "RECEIVED",
    }
    final_state = AUDIT_GRAPH.invoke(initial_state)
    final_state["telemetry"]["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return final_state