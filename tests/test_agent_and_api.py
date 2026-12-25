from fastapi.testclient import TestClient

from ecotrace.api.main import app

client = TestClient(app)


def test_sample_audit_review_and_export_flow(monkeypatch):
    # Keep CI/unit tests deterministic without external API calls
    monkeypatch.setenv("ECOTRACE_ENABLE_LLM", "false")

    # 1. Trigger one-click sample Steel PFR audit via LangGraph workflow
    create_resp = client.post("/api/audits/sample")
    assert create_resp.status_code == 201
    audit_id = create_resp.json()["audit_id"]
    assert create_resp.json()["counts"]["CONFLICT"] == 1
    assert create_resp.json()["counts"]["EXCEEDANCE"] == 1
    assert create_resp.json()["counts"]["PASS"] == 1

    # 2. Fetch enriched findings with evidence coordinates & rules
    findings_resp = client.get(f"/api/audits/{audit_id}/findings")
    assert findings_resp.status_code == 200
    items = findings_resp.json()["items"]
    conflict_item = next(i for i in items if i["finding"]["status"] == "CONFLICT")
    conflict_finding_id = conflict_item["finding"]["finding_id"]
    page1_fact_id = conflict_item["facts"][0]["fact_id"]
    assert len(conflict_item["evidences"]) == 2

    # 3. Verify optimistic concurrency rejects stale version (409)
    stale_resp = client.post(
        f"/api/audits/{audit_id}/findings/{conflict_finding_id}/reviews",
        json={
            "target_fact_id": page1_fact_id,
            "prior_version": 99,
            "reviewer": "spcb_reviewer",
            "corrected_scenario": "startup",
            "justification": "Testing stale version rejection.",
        },
    )
    assert stale_resp.status_code == 409

    # 4. Resolve conflict by reclassifying page 1 summary figure to 'startup'
    review_resp = client.post(
        f"/api/audits/{audit_id}/findings/{conflict_finding_id}/reviews",
        json={
            "target_fact_id": page1_fact_id,
            "prior_version": 1,
            "reviewer": "spcb_reviewer",
            "corrected_scenario": "startup",
            "justification": "Executive summary figure applies to startup commissioning, not full load.",
        },
    )
    assert review_resp.status_code == 200
    updated_counts = review_resp.json()["counts"]
    assert updated_counts.get("CONFLICT", 0) == 0
    assert updated_counts["EXCEEDANCE"] == 2
    assert updated_counts["PASS"] == 2

    # 5. Export final reproducible report (must include unresolved_items even when empty)
    report_resp = client.get(f"/api/audits/{audit_id}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    assert report["stage"] == "EXPORTED"
    assert report["unresolved_items"] == []
    assert len(report["review_history"]) == 1