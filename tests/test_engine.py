from decimal import Decimal
from pathlib import Path

from ecotrace.checks.engine import (
    apply_review_correction,
    load_rule_pack,
    run_compliance_checks,
)
from ecotrace.schemas.core import Fact, FindingStatus, ReviewCorrection, Rule

STEEL_RULES = load_rule_pack(Path("packs/steel/rules.yaml"))


def test_conflict_then_reviewer_resolution_to_exceedance():
    """Two sections report 42 and 65 mg/Nm3 for EAF-1 under normal_operation -> CONFLICT.
    Reviewer reclassifies 42 to 'startup' -> 65 exceeds 50 by +15 mg/Nm3 (+30.00%)."""
    facts = [
        Fact(
            fact_id="fact-1",
            evidence_id="ev-p04-summary",
            equipment_id="EAF-1",
            scenario="normal_operation",
            pollutant="PM",
            raw_value="42",
            numeric_value=Decimal("42"),
            unit="mg/Nm³",
            time_basis="stack_emission",
        ),
        Fact(
            fact_id="fact-2",
            evidence_id="ev-p58-table4",
            equipment_id="EAF-1",
            scenario="normal_operation",
            pollutant="PM",
            raw_value="65",
            numeric_value=Decimal("65"),
            unit="mg/Nm3",
            time_basis="stack_emission",
        ),
    ]

    initial = run_compliance_checks("AUDIT-001", facts, STEEL_RULES)
    assert len(initial) == 1
    assert initial[0].status == FindingStatus.CONFLICT
    assert set(initial[0].fact_ids) == {"fact-1", "fact-2"}

    # Reviewer inspects both pages and reclassifies fact-1 to startup scenario
    correction = ReviewCorrection(
        prior_version=1,
        reviewer="officer_odisha_spcb",
        corrected_scenario="startup",
        justification="Page 4 summary figure refers to startup phase, not normal full load.",
    )
    revised_facts = apply_review_correction(facts, "fact-1", correction)
    rerun = run_compliance_checks("AUDIT-001", revised_facts, STEEL_RULES)

    by_fact = {f.fact_ids[0]: f for f in rerun}
    assert by_fact["fact-1"].status == FindingStatus.PASS
    assert by_fact["fact-2"].status == FindingStatus.EXCEEDANCE
    assert by_fact["fact-2"].exceedance_delta == Decimal("15")
    assert by_fact["fact-2"].exceedance_pct == Decimal("30.00")


def test_boundary_equality_passes():
    facts = [
        Fact(
            fact_id="fact-eq",
            evidence_id="ev-p12",
            equipment_id="EAF-1",
            pollutant="PM",
            raw_value="50",
            numeric_value=Decimal("50"),
            unit="mg/Nm3",
            time_basis="stack_emission",
        )
    ]
    findings = run_compliance_checks("AUDIT-002", facts, STEEL_RULES)
    assert findings[0].status == FindingStatus.PASS
    assert findings[0].exceedance_delta == Decimal("0")


def test_incompatible_unit_and_basis():
    facts = [
        Fact(
            fact_id="fact-bad-unit",
            evidence_id="ev-p19",
            equipment_id="EAF-1",
            pollutant="PM",
            raw_value="45",
            numeric_value=Decimal("45"),
            unit="ug/m3",
            time_basis="stack_emission",
        )
    ]
    findings = run_compliance_checks("AUDIT-003", facts, STEEL_RULES)
    assert findings[0].status == FindingStatus.INCOMPATIBLE


def test_unsupported_qualifier_flags_review_value():
    facts = [
        Fact(
            fact_id="fact-bdl",
            evidence_id="ev-p22",
            equipment_id="EAF-1",
            pollutant="PM",
            raw_value="BDL",
            numeric_value=None,
            qualifier="BDL",
            unit="mg/Nm3",
            time_basis="stack_emission",
        )
    ]
    findings = run_compliance_checks("AUDIT-004", facts, STEEL_RULES)
    assert findings[0].status == FindingStatus.REVIEW_VALUE


def test_insufficient_evidence_when_numeric_missing():
    facts = [
        Fact(
            fact_id="fact-empty",
            evidence_id="ev-p25",
            equipment_id="EAF-1",
            pollutant="PM",
            raw_value="not reported",
            numeric_value=None,
            qualifier="=",
            unit="mg/Nm3",
            time_basis="stack_emission",
        )
    ]
    findings = run_compliance_checks("AUDIT-005", facts, STEEL_RULES)
    assert findings[0].status == FindingStatus.INSUFFICIENT_EVIDENCE


def test_zero_threshold_omits_percentage():
    zero_rule = Rule(
        rule_id="TEST-ZERO",
        revision="v1",
        industry="steel",
        equipment_types=["EAF-1"],
        pollutant="Cyanide",
        unit="mg/L",
        time_basis="effluent_grab",
        operator="<=",
        threshold=Decimal("0"),
        clause_citation="Synthetic Zero-Discharge Rule",
        clause_text="Zero discharge allowed.",
        verified=True,
    )
    facts = [
        Fact(
            fact_id="fact-zero",
            evidence_id="ev-p30",
            equipment_id="EAF-1",
            pollutant="Cyanide",
            raw_value="0.5",
            numeric_value=Decimal("0.5"),
            unit="mg/L",
            time_basis="effluent_grab",
        )
    ]
    findings = run_compliance_checks("AUDIT-006", facts, [zero_rule])
    assert findings[0].status == FindingStatus.EXCEEDANCE
    assert findings[0].exceedance_delta == Decimal("0.5")
    assert findings[0].exceedance_pct is None