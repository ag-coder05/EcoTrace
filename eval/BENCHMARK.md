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
