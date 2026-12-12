# Are the Campaigns Working? — Campaign Allocation Agent & Evaluator

A **deterministic-first, hybrid-LLM** marketing budget allocation agent and independent 500-case auditor built for the **HackerRank Orchestrate · December 2026** challenge.

Given 500 client marketing requests across 30 campaigns, 8 SQLite reporting databases, campaign briefs, and 88 creative media assets, the system decides **which ads to fund**, **where to run them**, and **how much budget to allocate**—strictly respecting `as_of` historical cutoffs, secondary metric guardrails, A/B test evidence, and spending caps.

---

## Core Design Philosophy

1. **Deterministic Critical Path:** All data filtering, `as_of` cutoff enforcement, metric pooling, secondary-limit checks, budget allocation, and `source_id` citations are computed **100% deterministically** in Python. No LLM ever touches financial math, eligibility, or budget numbers.
2. **Bounded Hybrid LLM (`gemini-3.1-flash-lite` / `gemini-3.8-flash`):** LLMs are used *only* for:
   - One-time multimodal indexing of creative assets (`dataset/media/`) into [`code/cache/media_index.json`](./code/cache/media_index.json).
   - Grounded qualitative synthesis (`creative_recommendations_json`, `comparisons_json`, and `rationale`), which is then verified and locked by [`code/verifier.py`](./code/verifier.py).
3. **Zero-Key Offline Fallback:** If `GEMINI_API_KEY` / `GOOGLE_API_KEY` is unset, the entire pipeline runs **100% deterministically offline** with `0` API calls and `$0.00` cost.
4. **3D Rate Limiting:** [`code/llm_client.py`](./code/llm_client.py) enforces per-model sliding-window limits across **RPM**, **input TPM**, and **RPD** with automatic 429 exponential backoff and model fallback.

---

## Architecture

```mermaid
flowchart TD
    D["dataset/ (8 SQLite DBs, briefs, media, requests)"] --> DL["data_loader.py (as_of cutoff & report authority)"]
    D --> RP["request_parser.py (overrides, cohorts, test params)"]
    DL --> ME["metrics_engine.py (raw pooling, <=/>= limits, A/B & test feasibility)"]
    RP --> ME
    ME --> AL["allocator.py (greedy whole-USD per-dollar efficiency)"]
    D --> MC["tools/media_cache.py (one-time media_index.json)"]
    AL --> SY["synthesizer.py (grounded creative, A/B, rationale)"]
    MC --> SY
    LLM["llm_client.py (3D RateLimiter + Gemini / offline fallback)"] <--> SY
    LLM <--> MC
    SY --> VF["verifier.py (hard immutability lock & source_id validation)"]
    AL --> VF
    ME --> VF
    VF --> OUT["output.csv + code/traces/*.json + usage_report.md"]
    OUT --> EV["evaluation/main.py (independent 500-case SQLite audit)"]
    D --> EV
    EV --> RPT["code/evaluation/evaluation.md"]
```

### Module-by-Module Breakdown

| Component | Responsibility |
| --- | --- |
| [`code/config.py`](./code/config.py) | Central paths, model names (`PRIMARY_FAST_MODEL = "gemini-3.1-flash-lite"`, `FALLBACK_STRONG_MODEL = "gemini-3.8-flash"`), per-1M token pricing, 3D rate limits, and `OUTPUT_COLUMNS`. |
| [`code/data_loader.py`](./code/data_loader.py) | Loads all 8 SQLite databases and `dataset/campaign_briefs/*.md`. Enforces `as_of` cutoffs across `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`, and dual-date `ad_limits` (`reported_on <= as_of` and `effective_on <= as_of`). Resolves duplicate `outcome_reports` per `(delivery_id, event)` by preferring authoritative `"Final"` / `"Signed review"` reports over `"Dashboard placeholder"` / `"Provisional"` / `"partial export"` rows. |
| [`code/request_parser.py`](./code/request_parser.py) | Extracts per-ad signed contribution overrides, explicit provisional-snapshot permissions, fixed partially-adjudicated cohort totals, full-budget reservation rules, and proposed A/B test cost/timing parameters from request text. |
| [`code/metrics_engine.py`](./code/metrics_engine.py) | Pools raw spend, qualifying outcomes, and secondary numerators/denominators across multi-delivery `(scope_id, ad_id)` pairs and A/B arms *before* dividing. Handles both `<=` and `>=` secondary operators, strict `0` vs `null` (`pending` / `unavailable` / `partial_window`) semantics, worst-case partially-adjudicated cohort checks, A/B comparison findings, and test feasibility (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`). |
| [`code/allocator.py`](./code/allocator.py) | Greedily allocates remaining budget in whole-USD integers by per-dollar objective efficiency (`-cost_per_outcome`, `net_value / spend_usd`, `qualifying_outcomes / spend_usd`), enforcing `eligible == 1`, `ad_source == 'campaign'`, `meets_limit == True`, `net_value > 0`, scope caps, and `ad_limits` caps. |
| [`code/tools/media_cache.py`](./code/tools/media_cache.py) | Pre-indexes unique creative assets from `dataset/media/` into [`code/cache/media_index.json`](./code/cache/media_index.json) (and logs usage stats in [`code/cache/media_usage_stats.json`](./code/cache/media_usage_stats.json)). |
| [`code/llm_client.py`](./code/llm_client.py) | Thread-safe `RateLimiter` (RPM + inter-request spacing, 60s input TPM calibrated by API `prompt_token_count`, and RPD caps), `UsageTracker` for `usage_report.md`, `.env` loading via `python-dotenv`, and automatic offline fallback. |
| [`code/synthesizer.py`](./code/synthesizer.py) | Produces grounded `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, and `rationale` using deterministic decision packets, media summaries, video segment timestamps, and optional LLM narrative polishing. |
| [`code/verifier.py`](./code/verifier.py) | Hard immutability gate that locks all numeric allocations, `unallocated_budget_usd`, and `decision_metrics_json` to deterministic values and verifies every cited `source_id` against `as_of`. |
| [`code/csv_writer.py`](./code/csv_writer.py) | Serializes verified rows into `output.csv` at the repository root with the exact 8-column contract. |
| [`code/main.py`](./code/main.py) | End-to-end runner processing `dataset/marketing_requests.csv` -> `output.csv`, per-case JSON traces in `code/traces/`, and [`code/evaluation/usage_report.md`](./code/evaluation/usage_report.md). |
| [`code/evaluation/main.py`](./code/evaluation/main.py) | Independent 500-case evaluator that audits **Evidence**, **Reasoning**, and **Decision** checks directly against the SQLite databases and writes [`code/evaluation/evaluation.md`](./code/evaluation/evaluation.md). |
| [`code/tests/test_edge_cases.py`](./code/tests/test_edge_cases.py) & [`code/benchmark_sample.py`](./code/benchmark_sample.py) | Unit/stress test suite (13 tests covering dual-date `ad_limits`, authority ranking, `>=` operators, `0` vs `null`, fixed cohorts, A/B confounding, rate limiting, and full 500-case CSV contract) and 37-case sample benchmark against `dataset/sample_output.csv`. |

---

## Repository Structure

```text
.
├── code/
│   ├── README.md                  # Concise module reference
│   ├── requirements.txt           # Optional dependencies (google-genai, pillow)
│   ├── config.py                  # Paths, model IDs, pricing, 3D rate limits
│   ├── data_loader.py             # SQLite + brief loader & as_of cutoff enforcement
│   ├── request_parser.py          # Request constraint & override parser
│   ├── metrics_engine.py          # Pooled metrics, secondary limits, A/B & test feasibility
│   ├── allocator.py               # Constrained whole-USD greedy allocator
│   ├── llm_client.py              # Bounded Gemini client + 3D RateLimiter + offline fallback
│   ├── synthesizer.py             # Creative, comparison, citation & rationale synthesis
│   ├── verifier.py                # Hard immutability & source_id verifier
│   ├── csv_writer.py              # Output CSV writer
│   ├── main.py                    # Full 500-case pipeline entrypoint
│   ├── benchmark_sample.py        # 37-case sample benchmark
│   ├── cache/
│   │   ├── media_index.json       # Pre-indexed creative asset summaries
│   │   └── media_usage_stats.json # Media cache token/call telemetry
│   ├── evaluation/
│   │   ├── main.py                # Independent 500-case SQLite evaluator
│   │   ├── evaluation.md          # 500-case audit verdicts (500 PASS / 0 FAIL)
│   │   └── usage_report.md        # Token usage and estimated USD cost report
│   ├── tests/
│   │   └── test_edge_cases.py     # Edge-case, rate-limiter, and 500-case contract tests
│   ├── tools/
│   │   └── media_cache.py         # Multimodal media cache builder
│   └── traces/                    # Per-case structured JSON execution traces (500 files)
├── dataset/                       # Challenge inputs (CSVs, briefs, 8 SQLite DBs, media/)
├── output.csv                     # Generated 500-row campaign allocation output (local)
├── problem_statement.md           # Official challenge specification
└── AGENTS.md                      # Workspace rules & logging instructions
```

---

## Setup & Reproduction

### 1. Install Dependencies (Python 3.11+)

```bash
pip install -r code/requirements.txt
```

*(Optional)* To enable bounded Gemini multimodal indexing and narrative polishing, set `GEMINI_API_KEY` in your environment or a local `.env` file at the repository root. If unset, the pipeline runs **100% deterministically offline** with zero API calls.

```bash
# Optional:
export GEMINI_API_KEY="your-key"
```

### 2. Run Tests & Sample Benchmark

```bash
# 13 unit, edge-case, rate-limiter, and 500-case contract tests
python code/tests/test_edge_cases.py

# 37-case sample benchmark against dataset/sample_output.csv
python code/benchmark_sample.py
```

### 3. Run the Full 500-Case Pipeline

```bash
# Generates output.csv (repo root), code/traces/*.json, and code/evaluation/usage_report.md
python code/main.py
```

### 4. Run the Independent Evaluator

```bash
# Audits all 500 cases against SQLite and writes code/evaluation/evaluation.md
python code/evaluation/main.py
```

---

## Verification & Results

- **Independent Evaluator ([`code/evaluation/evaluation.md`](./code/evaluation/evaluation.md)):** `500 / 500` **PASS** (`0` FAIL) across all Evidence, Reasoning, and Decision checks.
- **Model Usage & Cost ([`code/evaluation/usage_report.md`](./code/evaluation/usage_report.md)):**
  - Model: `google / gemini-3.1-flash-lite`
  - Calls: `123` | Input tokens: `172,639` | Output tokens: `51,288` | Total tokens: `223,927` (`447.85` avg/request)
  - Estimated total cost: `$0.037779` (`$0.000076` avg/request)
- **Rate Limits Configured ([`code/config.py`](./code/config.py)):**
  - `gemini-3.1-flash-lite`: `14` RPM, `250,000` input TPM, `500` RPD
  - `gemini-3.8-flash`: `5` RPM, `250,000` input TPM, `20` RPD

---

## Nondeterminism & Reproducibility

- **Offline Mode (`GEMINI_API_KEY` unset):** **100% deterministic** across runs (`0` LLM calls). All allocations, metrics, comparisons, creative recommendations, citations, and rationales are reproducible bit-for-bit.
- **Hybrid Mode (`GEMINI_API_KEY` set):** LLM calls are bounded to one-time media indexing (`code/cache/media_index.json`) and optional narrative phrasing in `rationale`. [`code/verifier.py`](./code/verifier.py) enforces hard immutability so all allocations, budgets, metrics, and `source_id` citations remain deterministically locked regardless of LLM phrasing variance.
