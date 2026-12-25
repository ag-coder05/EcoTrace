from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Optional
import yaml

from ecotrace.schemas.core import (
    Fact,
    Finding,
    FindingStatus,
    ReviewCorrection,
    Rule,
)


def load_rule_pack(pack_path: str | Path) -> list[Rule]:
    """Load and validate an industry YAML rule pack into typed Rule objects."""
    data = yaml.safe_load(Path(pack_path).read_text(encoding="utf-8"))
    return [Rule(**item) for item in data.get("rules", [])]


def normalize_unit(unit: str) -> str:
    """Normalize equivalent unit spellings without crossing incompatible media."""
    cleaned = unit.strip().replace("³", "3").replace("µ", "u").replace("μ", "u")
    aliases = {
        "mg/nm3": "mg/Nm3",
        "ug/m3": "ug/m3",
        "mg/m3": "mg/m3",
        "mg/l": "mg/L",
        "°c": "degC",
        "degc": "degC",
        "deg c": "degC",
        "c": "degC",
    }
    return aliases.get(cleaned.lower(), cleaned)


def _match_rules(equipment_id: str, pollutant: str, time_basis: Optional[str], rules: list[Rule]) -> list[Rule]:
    """Find candidate rules matching equipment and pollutant (narrowed by time_basis if needed)."""
    eq_norm = equipment_id.strip().lower()
    pol_norm = pollutant.strip().lower()

    candidates = [
        r for r in rules
        if r.pollutant.strip().lower() == pol_norm
        and any(alias.strip().lower() == eq_norm for alias in r.equipment_types)
    ]

    if len(candidates) > 1 and time_basis:
        tb_norm = time_basis.strip().lower()
        narrowed = [r for r in candidates if r.time_basis.strip().lower() == tb_norm]
        if narrowed:
            return narrowed

    return candidates


def _compare_decimal(value: Decimal, operator: str, threshold: Decimal) -> bool:
    ops = {
        "<=": value <= threshold,
        "<": value < threshold,
        ">=": value >= threshold,
        ">": value > threshold,
        "==": value == threshold,
    }
    return ops[operator]


def evaluate_fact_group(
    audit_id: str,
    group_index: int,
    facts: list[Fact],
    rules: list[Rule],
) -> Finding:
    """
    Evaluate a comparable group of facts in strict deterministic order:
    INSUFFICIENT_EVIDENCE -> CONFLICT -> REVIEW_RULE -> INCOMPATIBLE -> REVIEW_VALUE -> compare
    """
    finding_id = f"{audit_id}-F{group_index:03d}"
    fact_ids = [f.fact_id for f in facts]

    # 1. Evidence check
    for f in facts:
        if not f.evidence_id.strip():
            return Finding(
                finding_id=finding_id,
                audit_id=audit_id,
                status=FindingStatus.INSUFFICIENT_EVIDENCE,
                fact_ids=fact_ids,
                reason=f"Fact {f.fact_id} has no linked evidence coordinate.",
            )
        if f.numeric_value is None and f.qualifier == "=":
            return Finding(
                finding_id=finding_id,
                audit_id=audit_id,
                status=FindingStatus.INSUFFICIENT_EVIDENCE,
                fact_ids=fact_ids,
                reason=f"Fact {f.fact_id} ('{f.raw_value}') has no parseable numeric value.",
            )

    # 2. Conflict check BEFORE selecting any preferred value
    distinct_values = {f.numeric_value for f in facts if f.numeric_value is not None}
    if len(distinct_values) > 1:
        summary = ", ".join(f"{f.raw_value} {f.unit} ({f.evidence_id})" for f in facts)
        return Finding(
            finding_id=finding_id,
            audit_id=audit_id,
            status=FindingStatus.CONFLICT,
            fact_ids=fact_ids,
            reason=(
                f"Conflicting values reported for {facts[0].equipment_id} / "
                f"{facts[0].pollutant} under scenario '{facts[0].scenario}': {summary}. "
                "Human review required before any pass/fail verdict."
            ),
        )

    rep = facts[0]

    # 3. Rule applicability check
    matched = _match_rules(rep.equipment_id, rep.pollutant, rep.time_basis, rules)
    if len(matched) != 1 or not matched[0].verified:
        return Finding(
            finding_id=finding_id,
            audit_id=audit_id,
            status=FindingStatus.REVIEW_RULE,
            fact_ids=fact_ids,
            reason=(
                f"Expected 1 verified rule for {rep.equipment_id} / {rep.pollutant}, "
                f"found {len(matched)}."
            ),
        )
    rule = matched[0]

    # 4. Measurement basis & unit compatibility check
    if not rep.time_basis or rep.time_basis.strip().lower() != rule.time_basis.strip().lower():
        return Finding(
            finding_id=finding_id,
            audit_id=audit_id,
            status=FindingStatus.INCOMPATIBLE,
            fact_ids=fact_ids,
            rule_id=rule.rule_id,
            rule_revision=rule.revision,
            reason=(
                f"Incompatible time/measurement basis: fact has '{rep.time_basis}', "
                f"rule {rule.rule_id} requires '{rule.time_basis}'."
            ),
        )

    fact_unit = normalize_unit(rep.unit)
    rule_unit = normalize_unit(rule.unit)
    if fact_unit != rule_unit:
        return Finding(
            finding_id=finding_id,
            audit_id=audit_id,
            status=FindingStatus.INCOMPATIBLE,
            fact_ids=fact_ids,
            rule_id=rule.rule_id,
            rule_revision=rule.revision,
            reason=(
                f"Incompatible units: fact is in '{fact_unit}', "
                f"rule {rule.rule_id} requires '{rule_unit}'."
            ),
        )

    # 5. Qualifier check (e.g., BDL, ND, <, >)
    if rep.qualifier != "=":
        return Finding(
            finding_id=finding_id,
            audit_id=audit_id,
            status=FindingStatus.REVIEW_VALUE,
            fact_ids=fact_ids,
            rule_id=rule.rule_id,
            rule_revision=rule.revision,
            unit=rule_unit,
            reason=(
                f"Unsupported qualifier '{rep.qualifier}' on value '{rep.raw_value}' "
                "requires reviewer verification."
            ),
        )

    # 6. Deterministic Decimal comparison
    assert rep.numeric_value is not None
    passed = _compare_decimal(rep.numeric_value, rule.operator, rule.threshold)
    delta = rep.numeric_value - rule.threshold

    pct: Optional[Decimal] = None
    if rule.threshold != Decimal("0"):
        pct = ((delta / rule.threshold) * Decimal("100")).quantize(Decimal("0.01"))

    if passed:
        status = FindingStatus.PASS
        trace = f"{rep.numeric_value} {fact_unit} {rule.operator} {rule.threshold} {rule_unit} -> PASS"
        reason = f"Within verified limit ({rule.clause_citation})."
    else:
        status = FindingStatus.EXCEEDANCE
        pct_str = f" (+{pct}%)" if pct is not None else ""
        trace = (
            f"{rep.numeric_value} {fact_unit} fails {rule.operator} {rule.threshold} {rule_unit}; "
            f"delta = {delta:+} {rule_unit}{pct_str}"
        )
        reason = f"Exceeds verified limit ({rule.clause_citation}) by {delta} {rule_unit}{pct_str}."

    return Finding(
        finding_id=finding_id,
        audit_id=audit_id,
        status=status,
        fact_ids=fact_ids,
        rule_id=rule.rule_id,
        rule_revision=rule.revision,
        measured_value=rep.numeric_value,
        threshold_value=rule.threshold,
        unit=rule_unit,
        exceedance_delta=delta,
        exceedance_pct=pct,
        reason=reason,
        calculation_trace=trace,
    )


def run_compliance_checks(audit_id: str, facts: list[Fact], rules: list[Rule]) -> list[Finding]:
    """Group facts by context key (equipment + pollutant + scenario) and evaluate each group."""
    groups: dict[tuple[str, str, str], list[Fact]] = defaultdict(list)
    for fact in facts:
        key = (
            fact.equipment_id.strip().lower(),
            fact.pollutant.strip().lower(),
            fact.scenario.strip().lower(),
        )
        groups[key].append(fact)

    findings: list[Finding] = []
    for idx, (_, group_facts) in enumerate(groups.items(), start=1):
        findings.append(evaluate_fact_group(audit_id, idx, group_facts, rules))
    return findings


def apply_review_correction(
    facts: list[Fact],
    target_fact_id: str,
    correction: ReviewCorrection,
) -> list[Fact]:
    """Return a new fact list with a human reviewer's correction applied (preserving immutability)."""
    updated: list[Fact] = []
    for fact in facts:
        if correction.exclude_fact_id and fact.fact_id == correction.exclude_fact_id:
            continue
        if fact.fact_id == target_fact_id:
            updates = {}
            if correction.corrected_scenario is not None:
                updates["scenario"] = correction.corrected_scenario
            if correction.corrected_value is not None:
                updates["numeric_value"] = correction.corrected_value
                updates["raw_value"] = str(correction.corrected_value)
            updated.append(fact.model_copy(update=updates))
        else:
            updated.append(fact)
    return updated