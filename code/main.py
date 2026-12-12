"""Main entry point: runs the campaign allocation agent across dataset/marketing_requests.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from allocator import allocate_budget
from config import (
    DEFAULT_OUTPUT_CSV,
    DEFAULT_REQUESTS_CSV,
    EVAL_DIR,
    TRACES_DIR,
    USAGE_REPORT_MD_PATH,
)
from csv_writer import write_output_csv
from data_loader import DatasetStore
from llm_client import BoundedLLMClient, UsageTracker
from metrics_engine import evaluate_candidates
from request_parser import parse_request
from synthesizer import synthesize_qualitative_fields
from tools.media_cache import build_media_index
from verifier import verify_and_lock_row


def run_pipeline(
    requests_csv: Path = DEFAULT_REQUESTS_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
) -> list[dict]:
    store = DatasetStore.load()
    tracker = UsageTracker()
    media_index = build_media_index(force=False, tracker=tracker)
    llm = BoundedLLMClient(tracker=tracker)

    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    with open(requests_csv, newline="", encoding="utf-8") as f:
        requests = list(csv.DictReader(f))

    output_rows: list[dict] = []
    for raw_row in requests:
        req = parse_request(raw_row)
        candidates, _ = evaluate_candidates(store, req)
        allocations, unallocated = allocate_budget(candidates, req)
        creative_recs, comparisons, evidence_refs, rationale = synthesize_qualitative_fields(
            store, req, candidates, allocations, unallocated, media_index, llm=llm
        )

        verified_row = verify_and_lock_row(
            store=store,
            req=req,
            candidates=candidates,
            det_allocations=allocations,
            det_unallocated=unallocated,
            creative_recs=creative_recs,
            comparisons=comparisons,
            evidence_refs=evidence_refs,
            rationale=rationale,
        )
        output_rows.append(verified_row)

        # Save per-case structured trace for evaluator & code.zip
        trace_payload = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "budget_usd": req.budget_usd,
            "objective": req.objective,
            "secondary_metric": req.secondary_metric,
            "secondary_operator": req.secondary_operator,
            "secondary_limit_pct": req.secondary_limit_pct,
            "parsed_overrides": {
                "per_ad_contribution_usd": req.per_ad_contribution_usd,
                "allow_provisional_snapshot": req.allow_provisional_snapshot,
                "fixed_cohort_total": req.fixed_cohort_total,
                "require_worst_case": req.require_worst_case,
                "is_full_budget_reservation": req.is_full_budget_reservation,
                "test_arm_cost_usd": req.test_arm_cost_usd,
                "test_setup_fee_usd": req.test_setup_fee_usd,
            },
            "allocations": allocations,
            "unallocated_budget_usd": verified_row["unallocated_budget_usd"],
            "decision_metrics": json.loads(verified_row["decision_metrics_json"]),
            "creative_recommendations": json.loads(verified_row["creative_recommendations_json"]),
            "comparisons": json.loads(verified_row["comparisons_json"]),
            "evidence_refs": json.loads(verified_row["evidence_refs_json"]),
            "rationale": verified_row["rationale"],
        }
        (TRACES_DIR / f"{req.case_id}.json").write_text(
            json.dumps(trace_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    write_output_csv(output_rows, output_csv)
    USAGE_REPORT_MD_PATH.write_text(
        tracker.render_markdown(len(output_rows)),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Generated {len(output_rows)} rows -> {output_csv}")
    print(f"Saved {len(output_rows)} traces -> {TRACES_DIR}")
    print(f"Saved usage report -> {USAGE_REPORT_MD_PATH}")
    return output_rows


if __name__ == "__main__":
    run_pipeline()
