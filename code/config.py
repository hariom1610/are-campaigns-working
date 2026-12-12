"""Central configuration for the Campaign Allocation Agent & Evaluator."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CODE_DIR = Path(__file__).resolve().parent
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

MEDIA_INDEX_PATH = CACHE_DIR / "media_index.json"
MEDIA_USAGE_STATS_PATH = CACHE_DIR / "media_usage_stats.json"
DEFAULT_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"
EVALUATION_MD_PATH = EVAL_DIR / "evaluation.md"
USAGE_REPORT_MD_PATH = EVAL_DIR / "usage_report.md"

# Model configuration (hybrid bounded LLM usage)
PRIMARY_FAST_MODEL = "gemini-3.1-flash-lite"
FALLBACK_STRONG_MODEL = "gemini-3.8-flash"

# Estimated USD per 1M tokens for usage_report.md
MODEL_PRICING_PER_1M = {
    "gemini-3.1-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.8-flash": {"input": 1.25, "output": 5.00},
}

# Per-model rate limits: Requests/min (RPM), Input Tokens/min (TPM), Requests/day (RPD)
MODEL_RATE_LIMITS = {
    "gemini-3.1-flash-lite": {"rpm": 14, "tpm": 250_000, "rpd": 500},
    "gemini-3.8-flash": {"rpm": 5, "tpm": 250_000, "rpd": 20},
}

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
