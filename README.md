# EcoTrace AI — Multi-Industry Environmental Compliance Screening Agent

**Live Demo:** https://eco-trace-lac.vercel.app  |  **Swagger API Docs:** https://eco-trace-lac.vercel.app/docs

EcoTrace AI is a stateful multi-agent workflow for screening industrial project proposals (PFR / Draft EIA PDFs) against statutory Indian **CPCB** and **NAAQS** environmental limits.

> **Core Design Rule:** The LLM proposes structured facts from ambiguous prose and verifies quotes; **reviewed YAML rule packs and deterministic Python (`Decimal`) code** control every compliance calculation and conflict verdict.

## Architecture

```mermaid
flowchart LR
    A[Proposal PDF + Date] --> B[pdfplumber Table Parser\n+ Cell Coordinates]
    B --> C[Gemini 2.5 Flash\nGrounded Prose Extractor]
    C --> D[Hybrid RAG Retriever\nBM25 + Qdrant + RRF]
    D --> E[Deterministic Decimal Engine\nConflict & Threshold Checks]
    E --> F[Critic Verification Node\nCitation & False-Reassurance Guard]
    F -->|Retry if warning| E
    F --> G[Reviewer Dashboard & JSON Export\nOptimistic Concurrency Override]