# Campaign Allocation Agent & Evaluator (`code/`)

A **deterministic-first, hybrid-LLM** marketing budget allocation agent and independent 500-case auditor for the **HackerRank Orchestrate · December 2026** challenge (*Are the Campaigns Working?*).

## Architecture

1. **Configuration & Path Resolution ([`./config.py`](./config.py))**
   - Resolves `CODE_DIR` via `Path(__file__).resolve().parent` and `REPO_ROOT` as its parent, so the package runs identically from `code/` or any extracted directory placed beside `dataset/`.
   - Configures `PRIMARY_FAST_MODEL = "gemini-3.1-flash-lite"`, `FALLBACK_STRONG_MODEL = "gemini-3.8-flash"`, per-1M token pricing, and 3D rate limits.
2. **Deterministic Data & Cutoff Layer ([`./data_loader.py`](./data_loader.py))**
   - Loads all 8 SQLite databases and campaign briefs from `../dataset/`.
   - Strictly enforces `as_of` cutoffs across `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`, and dual-date `ad_limits` (`reported_on <= as_of` and `effective_on <= as_of`).
   - Resolves duplicate `outcome_reports` per `(delivery_id, event)` by preferring authoritative `"Final"` / `"Signed review"` reports over `"Dashboard placeholder"` / `"Provisional"` / `"partial export"` rows.
3. **Deterministic Request Parser ([`./request_parser.py`](./request_parser.py))**
   - Extracts per-ad signed contribution overrides, explicit provisional-snapshot rules, fixed partially-adjudicated cohort bounds, shared ad caps, full-budget reservation rules, and proposed A/B test cost/timing parameters.
4. **Deterministic Metrics & A/B Engine ([`./metrics_engine.py`](./metrics_engine.py))**
   - Pools raw spend, qualifying outcomes, and secondary numerators/denominators across multi-delivery `(scope_id, ad_id)` pairs and A/B arms *before* dividing.
   - Parses signed per-order contribution terms from active `ad_limits.reason` when `objective == "net_value"` (precedence: question override -> active `ad_limit` -> `outcome_value_usd` -> `0.0`).
   - Handles `<=` and `>=` secondary operators, `0` vs `null` (`pending` / `unavailable` / `partial_window`) semantics, fixed-cohort worst-case bounds, completed A/B comparisons (`comparisons_json`), and proposed test feasibility (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`).
5. **Constrained Budget Allocator ([`./allocator.py`](./allocator.py))**
   - Greedily allocates remaining budget in whole-USD integers by per-dollar objective efficiency, strictly enforcing `eligible == 1`, `ad_source == 'campaign'`, `meets_limit == True`, `net_value > 0`, scope caps, `ad_limits` caps, and shared ad caps.
6. **Media Cache & Bounded Hybrid Synthesizer ([`./tools/media_cache.py`](./tools/media_cache.py), [`./llm_client.py`](./llm_client.py), [`./synthesizer.py`](./synthesizer.py))**
   - Pre-indexes all 88 individual assets from `../dataset/media/` into [`./cache/media_index.json`](./cache/media_index.json) (recording indexing telemetry in [`./cache/media_usage_stats.json`](./cache/media_usage_stats.json)).
   - [`./llm_client.py`](./llm_client.py) enforces per-model **RPM**, **input TPM**, and **RPD** rate limits and falls back automatically to 100% deterministic offline synthesis when `GEMINI_API_KEY` is unset.
   - [`./synthesizer.py`](./synthesizer.py) grounds creative recommendations, comparisons, evidence citations, and rationale (including deterministic fixed-cohort bounds when applicable).
7. **Hard Immutability Verifier & Independent Evaluator ([`./verifier.py`](./verifier.py), [`./csv_writer.py`](./csv_writer.py), [`./evaluation/main.py`](./evaluation/main.py))**
   - [`./verifier.py`](./verifier.py) locks all numeric allocations, `unallocated_budget_usd`, and `decision_metrics_json` to deterministic outputs and validates every cited `source_id` against `as_of`.
   - [`./evaluation/main.py`](./evaluation/main.py) independently queries all 8 SQLite databases to audit Evidence, Reasoning, and Decision across all 500 cases and writes [`./evaluation/evaluation.md`](./evaluation/evaluation.md).

## Setup & Reproduction

Run commands from the repository root (where `dataset/` lives) with this folder placed beside `dataset/` (e.g., `code/` or any extracted folder name):

```bash
# 1. Install optional dependencies (Python 3.11+; deterministic offline mode needs stdlib only)
pip install -r code/requirements.txt

# 2. Optional: configure Gemini API key using the template in .env.example
# cp code/.env.example .env   # then set GEMINI_API_KEY (or export GEMINI_API_KEY="...")

# 3. Run unit, edge-case, rate-limiter, and output.csv contract tests
python code/tests/test_edge_cases.py

# 4. Run the 37-case sample benchmark against dataset/sample_output.csv
python code/benchmark_sample.py

# 5. Generate ../output.csv, traces/*.json, and evaluation/usage_report.md
python code/main.py

# 6. Run the independent 500-case SQLite evaluator -> evaluation/evaluation.md
python code/evaluation/main.py
```

*(If extracted into a directory with another name such as `clean_check/`, replace `code/` with that directory name in the commands above—or run `python main.py` and `python evaluation/main.py` from inside the extracted directory.)*

## Artifacts & Reports

- Dependencies & env template: [`./requirements.txt`](./requirements.txt), [`./.env.example`](./.env.example)
- Pipeline & benchmark runners: [`./main.py`](./main.py), [`./benchmark_sample.py`](./benchmark_sample.py), [`./tests/test_edge_cases.py`](./tests/test_edge_cases.py)
- Pre-cached media index & stats: [`./cache/media_index.json`](./cache/media_index.json), [`./cache/media_usage_stats.json`](./cache/media_usage_stats.json)
- Evaluation & token usage reports: [`./evaluation/evaluation.md`](./evaluation/evaluation.md), [`./evaluation/usage_report.md`](./evaluation/usage_report.md)
- Per-case execution traces: `traces/case_*.json` (500 files)

## Nondeterminism & Reproducibility

- **Offline Mode (`GEMINI_API_KEY` unset):** **100% deterministic** across runs (`0` API calls, `$0.00` cost). All allocations, metrics, comparisons, creative recommendations, citations, and rationales reproduce bit-for-bit.
- **Hybrid Mode (`GEMINI_API_KEY` set):** API usage is bounded to one-time media indexing ([`./cache/media_index.json`](./cache/media_index.json)) and optional grounded JSON phrasing in [`./synthesizer.py`](./synthesizer.py). [`./verifier.py`](./verifier.py) locks all allocations, budgets, metrics, and `source_id` citations deterministically regardless of LLM phrasing variance.
