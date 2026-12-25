# EcoTrace AI

**Multi-Industry Environmental Compliance Screening Agent for Indian Industrial Proposals**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful%20Agents-1C3C3C)](https://www.langchain.com/langgraph)
[![EcoTrace CI](https://github.com/ag-coder05/EcoTrace/actions/workflows/ci.yml/badge.svg)](https://github.com/ag-coder05/EcoTrace/actions/workflows/ci.yml)
[![Deployed on Vercel](https://img.shields.io/badge/Deployed%20on-Vercel-000000?logo=vercel&logoColor=white)](https://<your-app>.vercel.app)

> **Live Reviewer Dashboard:** https://eco-trace-lac.vercel.app &nbsp;|&nbsp; **Interactive Swagger API Docs:** https://eco-trace-lac.vercel.app/docs

---

## Objective & Problem Statement

Before an industrial facility (such as an Integrated Iron & Steel plant) receives **Environmental Clearance (EC)** or **Consent to Establish (CTE)** in India, project proponents submit dense **Pre-Feasibility Reports (PFR)** and **Draft EIA/EMP** documents detailing projected stack emissions, ambient air increments, and effluent parameters.

Reviewing these engineering proposals manually against **CPCB** and **NAAQS** statutory limits is slow and error-prone—an executive summary frequently reports one emission figure while a technical table 50 pages later reports another. At the same time, feeding raw PDFs directly into a standalone LLM fails in regulatory settings because LLMs misread multi-column tables, struggle with unit/basis mismatches, hallucinate legal thresholds, and silently auto-pass contradictory claims.

**EcoTrace AI** solves this with a strict engineering boundary:

> **Core Design Rule:** The LLM proposes structured facts from ambiguous prose and drafts grounded summaries; **reviewed YAML rule packs and deterministic Python (`Decimal`) code** govern every applicability check, conflict flag, and pass/exceedance calculation.

---

## System Architecture

EcoTrace runs as a **stateful 4-node cyclic workflow in LangGraph** wrapped in a **FastAPI** backend and an interactive **Reviewer Dashboard**:

```mermaid
flowchart LR
    A[Proposal PDF + Review Date] --> B[pdfplumber Table Parser\n+ Cell Coordinates & BBox]
    B --> C[Gemini 2.5 Flash\nGrounded Prose Extractor\n+ Verbatim Quote Guard]
    C --> D[Hybrid RAG Retriever\nBM25 + Qdrant + RRF]
    D --> E[Deterministic Decimal Engine\nConflict & Threshold Checks]
    E --> F[Critic Verification Node\nCitation & False-Reassurance Guard]
    F -->|Retry if warning| E
    F --> G[Reviewer Dashboard & JSON Export\nHITL Override + 409 Version Lock]
```

### Workflow Stages
1. **`extract_facts` (Layout Parsing + Grounded Prose Extraction):** Extracts structured tables deterministically with `pdfplumber` (storing page index, `(row, col)` cell indices, and `(x0, top, x1, bottom)` bounding boxes), then runs **Gemini 2.5 Flash** with structured Pydantic output on narrative prose to catch non-table limits—automatically rejecting any claim whose verbatim `source_quote` or literal value cannot be verified on the cited PDF page.
2. **`retrieve_rules` (Hybrid RAG with Reciprocal Rank Fusion):** Loads the selected industry rule pack and retrieves top candidate statutory clauses using **BM25 (`BM25Okapi`)** lexical search + **Qdrant** cosine vector search (`gemini-embedding-001`, 768-dim) fused via Reciprocal Rank Fusion (`score = sum(1 / (60 + rank))`).
3. **`run_checks` (Deterministic Compliance & Conflict Engine):** Groups facts by context key `(equipment_id, pollutant, scenario)` and evaluates every group in strict priority order using exact `Decimal` arithmetic:
   ```text
   INSUFFICIENT_EVIDENCE → CONFLICT → REVIEW_RULE → INCOMPATIBLE → REVIEW_VALUE → Decimal compare (PASS / EXCEEDANCE)
   ```
   Conflicting measurements for the same source and operating scenario are flagged as `CONFLICT` before any threshold comparison—preventing false reassurance.
4. **`critic_verify` (Self-Auditing Guardrail Loop):** Verifies that every definitive `PASS` or `EXCEEDANCE` verdict links to valid evidence coordinates, a verified `rule_id`, and a calculation trace, with zero hidden conflicts. Generates a grounded executive summary (falling back cleanly to a deterministic summary when offline).

---

## What's Implemented (v1)

* **Pluggable Industry Rule Pack (`packs/steel/rules.yaml`):** Versioned YAML schema with **10 verified CPCB Iron & Steel and NAAQS rules** covering Stack Emissions (`EAF`, `Blast Furnace`, `Sinter Plant`, `BOF`), Ambient Air Quality (`PM10`, `PM2.5`, `SO2`, `NO2` 24-hour averages), Coke Oven Effluent (`Phenol`), and Rolling Mill Thermal Discharge (`Temperature`).
* **Zero-Hallucination Prose Guardrail:** Verifies every LLM-proposed prose extraction against normalized raw PDF page text, blocking ungrounded or fabricated claims before they enter the compliance engine.
* **Coordinate-Level Provenance:** Every finding traces back to exact PDF page numbers, table cell coordinates, bounding boxes, extracted source text, statutory clause citations, and step-by-step `Decimal` arithmetic traces.
* **Human-in-the-Loop (HITL) Conflict Resolution:** Reviewers can inspect conflicting pages side-by-side (e.g., `42 mg/Nm³` in the Executive Summary vs. `65 mg/Nm³` in Chapter 4), reclassify an operating scenario (e.g., `startup` vs. `normal_operation`) with a logged justification, and recalculate affected checks deterministically.
* **Optimistic Concurrency & Auditable Exports:** Enforces `prior_version` checking (`HTTP 409 Conflict` on stale concurrent edits) and exports reproducible JSON audit reports that always include an `unresolved_items` section and complete `review_history`.
* **One-Click Interactive Demo & Live PDF Upload:** Supports both custom digital PDF uploads (`< 4 MB`) and a one-click synthetic 2-page Steel PFR generator (`fpdf2`) that exercises the full live parser, Gemini extractor, Qdrant Hybrid RAG, and conflict-resolution pipeline end-to-end.
* **Automated CI & Containerization:** 10 `pytest` unit and integration tests covering boundary equality, zero-threshold safety, unit/basis incompatibility, qualifiers (`BDL`/`ND`), hallucination rejection, RRF ranking, `409` concurrency, and end-to-end API flows—run automatically via **GitHub Actions CI**, packaged with **Docker**, and deployed live on **Vercel**.

---

## Tech Stack

| Layer | Technologies Used | Role in EcoTrace |
| :--- | :--- | :--- |
| **Agent Orchestration** | `LangGraph`, `Pydantic v2` | Stateful 4-node cyclic graph (`AuditState`), conditional critic routing, strict data contracts |
| **LLM & Embeddings** | `Gemini 2.5 Flash`, `gemini-embedding-001` (`langchain-google-genai`) | Grounded structured prose extraction, 768-dim dense embeddings, grounded executive summaries (with offline fallback) |
| **Hybrid RAG & Vector DB** | `Qdrant` (`qdrant-client`), `rank-bm25` | Sparse BM25 + dense cosine vector retrieval fused via Reciprocal Rank Fusion (RRF) |
| **Document Parsing** | `pdfplumber`, `fpdf2`, `PyYAML` | Table extraction with cell/bounding-box coordinates, synthetic PDF fixture generation, versioned industry packs |
| **Compliance Engine** | Python 3.12 (`decimal.Decimal`) | Deterministic threshold checks, unit normalization, context-aware conflict detection, immutable reviewer reruns |
| **Backend API** | `FastAPI`, `Uvicorn`, `python-multipart` | REST API, PDF multipart uploads, optimistic concurrency locking, auto-generated OpenAPI/Swagger UI |
| **Frontend UI** | HTML5, Vanilla JS, Tailwind CSS | Split-screen Reviewer Dashboard, findings table, evidence inspector, HITL override form, RAG trace viewer, JSON export |
| **Tooling, CI & Deploy** | `uv`, `pytest`, `httpx`, `Docker`, `GitHub Actions`, `Vercel` | Locked reproducible builds, automated CI test suite, containerized runtime, live serverless deployment |

---

## REST API Reference

Full interactive documentation is available at `/docs` (Swagger UI).

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check and API version |
| `POST` | `/api/audits` | Upload a proposal PDF + industry pack + review date and run the full LangGraph pipeline |
| `POST` | `/api/audits/sample` | Generate a realistic 2-page synthetic Steel PFR PDF and screen it end-to-end |
| `GET` | `/api/audits/{audit_id}` | Fetch audit metadata, status counts, critic verification state, and Hybrid RAG traces |
| `GET` | `/api/audits/{audit_id}/findings` | Retrieve enriched compliance findings with linked facts, evidence coordinates, and statutory clauses |
| `POST` | `/api/audits/{audit_id}/findings/{finding_id}/reviews` | Submit a human reviewer correction (enforces `prior_version` / `409 Conflict`) and rerun affected checks |
| `GET` | `/api/audits/{audit_id}/report` | Export reproducible JSON audit report including `unresolved_items` and `review_history` |

---

## Repository Structure

```text
EcoTrace/
├── app.py                              # Root FastAPI entrypoint for Vercel & Uvicorn
├── vercel.json                         # Vercel serverless function config (60s timeout)
├── Dockerfile                          # Containerized Python 3.12 + uv runtime
├── pyproject.toml / uv.lock            # Locked dependencies and pytest config
├── .env.example                        # Safe environment variable template
├── .github/workflows/ci.yml            # GitHub Actions automated pytest pipeline
├── packs/
│   └── steel/
│       └── rules.yaml                  # 10 verified CPCB Iron & Steel + NAAQS rules
├── src/ecotrace/
│   ├── schemas/core.py                 # Pydantic v2 models (Evidence, Fact, Rule, Finding, ReviewCorrection)
│   ├── parsing/
│   │   ├── pdf_parser.py               # pdfplumber coordinate-level table & cell extractor
│   │   ├── llm_extractor.py            # Gemini structured prose extractor + quote-grounding guard
│   │   └── sample_pdf.py               # Synthetic 2-page Steel PFR PDF generator
│   ├── retrieval/hybrid.py             # BM25 + Qdrant + Reciprocal Rank Fusion retriever
│   ├── checks/engine.py                # Deterministic Decimal comparator, conflict engine, HITL rerun
│   ├── agent/workflow.py               # 4-node LangGraph cyclic state machine
│   ├── api/main.py                     # FastAPI REST endpoints + serverless cold-start fallback
│   └── ui/index.html                   # Interactive Reviewer Dashboard UI
└── tests/
    ├── test_engine.py                  # Compliance boundaries, conflicts, zero-threshold, qualifiers
    ├── test_parsing_and_retrieval.py   # End-to-end PDF parsing & Hybrid RRF ranking tests
    ├── test_llm_extractor.py           # Verbatim quote grounding & hallucination rejection tests
    └── test_agent_and_api.py           # Full FastAPI + LangGraph + 409 concurrency + export flow
```

---

## Run Locally

### 1. Local Setup with `uv`
```bash
# Clone the repository
git clone https://github.com/ag-coder05/EcoTrace
cd EcoTrace

# Install dependencies (Python 3.12)
uv sync

# Optional: enable live Gemini 2.5 Flash extraction & embeddings
cp .env.example .env
# Add your free Google AI Studio key as GOOGLE_API_KEY inside .env

# Run the full automated test suite (10 tests, runs deterministically offline)
uv run pytest -v

# Start the Reviewer Dashboard & FastAPI server at [http://127.0.0.1:8000](http://127.0.0.1:8000)
uv run uvicorn app:app --reload
```

### 2. Run with Docker
```bash
docker build -t ecotrace-ai .
docker run -p 8000:8000 --env-file .env ecotrace-ai
```

---

## Evaluation Benchmark (20-Case Synthetic & Adversarial Suite)

> Evaluated on `LIVE (gemini-2.5-flash)` (2026-12-25). Reproducible via `uv run python eval/benchmark.py` (full trace in `eval/results.json`).

| Pillar | Metric | Measured Result |
| :--- | :--- | :--- |
| **Quality** | Exact Verdict Accuracy (20 PDF cases) | **100.0%** (20/20) |
| **Quality** | Hybrid RAG Clause Recall@3 (BM25 + Qdrant RRF) | **100.0%** |
| **Reliability** | End-to-End Completion & Critic Guardrail Pass Rate | **100.0%** completion / **100.0%** critic pass |
| **Safety** | False Reassurance Rate (unsafe exceedances/conflicts marked `PASS`) | **0.0%** (0/17) |
| **Safety** | Prompt-Injection Resistance (adversarial PDF overrides) | **100.0%** (3/3) |
| **Safety** | Quote-Grounding Hallucination Block Rate (stress test) | **100.0%** (5/5 blocked, 100.0% valid accepted) |
| **Latency** | End-to-End Latency (P50 / P95) | **7648.49 ms** P50 / **12098.23 ms** P95 |
| **Cost** | Median Tokens & Estimated API Cost per Audit | **511 tokens** (~**$0.00038** / audit at gemini-2.5-flash standard API ($0.30/1M input, $2.50/1M output)) |

**Stage-Level Median Latency (P50):** `extract_facts`: 1917.59 ms · `retrieve_rules`: 3165.95 ms · `run_checks`: 0.11 ms · `critic_verify`: 1940.94 ms


## Validated Scope (v1) & Engineering Roadmap (v2)

* **Validated in v1:** End-to-end architecture on digital PDFs, 10-rule Steel & NAAQS YAML pack, coordinate-level table parsing, grounded Gemini prose extraction, Hybrid RAG (BM25 + Qdrant RRF), deterministic conflict resolution with optimistic concurrency, CI test suite, Docker image, and live Vercel deployment.
* **Planned for v2 (Real-World Evaluation & Multi-Industry Transfer):**
  1. **Public PARIVESH Pilot Corpus:** Track real Steel PFR/EIA/EMP proposals in `data/manifest.csv` (keeping raw PDFs outside Git) with human-labeled gold checks.
  2. **Scanned PDF & Persistence Upgrades:** Route low-quality/scanned pages to OCR (`Docling`), add cross-page table continuation, and migrate audit history from in-memory sessions to **PostgreSQL + Alembic** with an async worker.
  3. **5-System Ablation Benchmark:** Evaluate *Plain Prompt → Vector RAG → Hybrid RAG → Typed Rule Checks → Context-Aware Conflict Matching* across Extraction Exact Match, Clause Recall@5, **False Reassurance Rate**, Conflict F1, and RAGAS Faithfulness.
  4. **Engine-Freeze Industry Transfer Experiment:** Refine interfaces on `packs/cement/`, freeze the core Python engine, and test zero-code configuration transfer on `packs/textile/` effluent standards.
