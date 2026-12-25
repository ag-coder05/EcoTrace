from decimal import Decimal
from ecotrace.parsing.llm_extractor import ProposedProseFact, validate_and_build_prose_facts


def test_accepts_verbatim_grounded_prose_and_blocks_hallucination():
    pages = [
        "Page 1 overview text.",
        "Post-ETP Coke Oven Effluent Phenol is projected at 0.8 mg/L (effluent_discharge).",
    ]
    proposals = [
        ProposedProseFact(
            page_number=2,
            equipment_id="Coke Oven Effluent",
            pollutant="Phenol",
            raw_value="0.8",
            unit="mg/L",
            time_basis="effluent_discharge",
            source_quote="Coke Oven Effluent Phenol is projected at 0.8 mg/L",
        ),
        ProposedProseFact(
            page_number=2,
            equipment_id="EAF-1",
            pollutant="SO2",
            raw_value="120",
            unit="mg/Nm3",
            time_basis="stack_emission",
            source_quote="EAF-1 SO2 was measured at 120 mg/Nm3",  # Hallucinated quote!
        ),
    ]

    evs, facts, rejected = validate_and_build_prose_facts(
        proposals=proposals,
        page_texts=pages,
        document_id="doc-test",
        existing_facts=[],
    )

    assert len(facts) == 1
    assert facts[0].pollutant == "Phenol"
    assert facts[0].numeric_value == Decimal("0.8")
    assert len(evs) == 1
    assert len(rejected) == 1
    assert "ungrounded" in rejected[0].lower()