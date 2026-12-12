# Campaign Allocation Agent & Evaluator (`code/`)

A deterministic-first, production-oriented agent and independent evaluator for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

## Architecture

1. **Deterministic Data & Cutoff Layer (`data_loader.py`)**
   - Loads all 8 SQLite databases and `dataset/campaign_briefs/*.md` into memory.
   - Enforces `as_of` cutoff strictly across `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`, and dual-date `ad_limits` (`reported_on <= as_of` AND `effective_on <= as_of`).
   - Resolves multiple `outcome_reports` per `(delivery_id, event)` by preferring authoritative `"Final"` / `"Signed review"` reports over `"Dashboard placeholder"` / `"Provisional"` / `"partial export"` rows.
2. **Deterministic Request Parser (`request_parser.py`)**
   - Extracts per-ad signed contribution terms, explicit snapshot instructions, fixed partially-adjudicated cohort rules, full-budget reservation rules, and proposed test cost/timing parameters.
3. **Deterministic Metrics & A/B Engine (`metrics_engine.py`)**
   - Pools raw spend, qualifying outcomes, and secondary numerators/denominators across multi-delivery `(scope_id, ad_id)` pairs and A/B arms before dividing.
   - Supports both `<=` and `>=` secondary operators, strict `0` vs `null` (`pending` / `unavailable` / `partial_window`) semantics, worst-case partially-adjudicated cohort checks, and test feasibility (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`).
4. **Constrained Budget Allocator (`allocator.py`)**
   - Allocates greedily by per-dollar objective efficiency (`-cost_per_outcome`, `net_value / spend_usd`, `qualifying_outcomes / spend_usd`) in whole-USD integers, enforcing `eligible == 1`, `ad_source == 'campaign'`, `meets_limit == True`, `net_value > 0`, scope caps, and `ad_limits` caps.
5. **Media Cache & Bounded Hybrid Synthesizer (`tools/media_cache.py`, `llm_client.py`, `synthesizer.py`)**
   - Pre-indexes all 88 unique assets in `dataset/media/` once into `code/cache/media_index.json`.
   - Uses `gemini-3.1-flash-lite` (with `gemini-3.8-flash` fallback) when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is set, and falls back deterministically offline with zero API calls when unset.
6. **Hard Immutability Verifier (`verifier.py`) & Independent Evaluator (`evaluation/main.py`)**
   - Locks all numeric allocations, unallocated budget, and `decision_metrics_json` values from the deterministic engine, validates every `source_id` against `as_of`, and writes per-case traces to `code/traces/`.
   - `evaluation/main.py` independently audits all 500 cases across Evidence, Reasoning, and Decision checks, writing `code/evaluation/evaluation.md`.

## Setup & Reproduction

```bash
# From repository root (Python 3.11+):
pip install -r code/requirements.txt

# Optional: set GEMINI_API_KEY for multimodal/narrative synthesis (runs 100% deterministically offline if unset)
# export GEMINI_API_KEY="your-key"

# 1. Run unit tests & 37-case sample benchmark
python code/tests/test_edge_cases.py
python code/benchmark_sample.py

# 2. Generate output.csv (at repo root), code/traces/, and code/evaluation/usage_report.md
python code/main.py

# 3. Run the 500-case evaluator -> code/evaluation/evaluation.md
python code/evaluation/main.py
```

## Nondeterminism & Reproducibility

- When `GEMINI_API_KEY` is unset, the entire pipeline is **100% deterministic** across runs (`0` LLM calls).
- When `GEMINI_API_KEY` is set, LLM calls are bounded to one-time media indexing (`code/cache/media_index.json`) and optional narrative polishing of `rationale`; `verifier.py` guarantees all allocations, budgets, metrics, and `source_id`s remain deterministically locked.
