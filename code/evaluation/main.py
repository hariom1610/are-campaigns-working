"""Independent 500-case evaluator auditing Evidence, Reasoning, and Decision."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import (
    DEFAULT_OUTPUT_CSV,
    DEFAULT_REQUESTS_CSV,
    EVALUATION_MD_PATH,
    OUTPUT_COLUMNS,
    TRACES_DIR,
)
from data_loader import DatasetStore
from metrics_engine import compute_test_feasibility, evaluate_candidates
from request_parser import parse_request
from verifier import _is_valid_source_id


def evaluate_case(
    store: DatasetStore, req_row: dict[str, str], out_row: dict[str, str]
) -> tuple[str, list[str]]:
    """Audit one scored case across Evidence, Reasoning, and Decision."""
    req = parse_request(req_row)
    failures: list[str] = []

    # Parse JSON cells
    try:
        allocs = json.loads(out_row["allocations_json"])
        unalloc = float(out_row["unallocated_budget_usd"])
        dec_metrics = json.loads(out_row["decision_metrics_json"])
        creative_recs = json.loads(out_row["creative_recommendations_json"])
        comparisons = json.loads(out_row["comparisons_json"])
        evidence_refs = json.loads(out_row["evidence_refs_json"])
    except Exception as exc:
        return "FAIL", [f"Invalid JSON in output.csv: {exc}"]

    # Trace existence check
    trace_path = TRACES_DIR / f"{req.case_id}.json"
    if not trace_path.exists():
        failures.append(f"Missing trace file {trace_path.name}")

    # 1. Evidence Audit: valid source_ids & no future leakage
    for ref in evidence_refs:
        sid = ref.get("source_id", "")
        if not _is_valid_source_id(store, req, sid):
            failures.append(f"Evidence source_id {sid!r} missing or post-cutoff")

    # 2. Reasoning Audit: independently recompute metrics
    expected_cands, _ = evaluate_candidates(store, req)
    cand_map = {(c.ad_id, c.scope_id): c for c in expected_cands}

    for dm in dec_metrics:
        key = (dm["ad_variant_id"], dm["scope"]["scope_id"])
        exp = cand_map.get(key)
        if not exp:
            failures.append(f"Unexpected decision_metric for {key}")
            continue
        if dm["primary"]["value"] != exp.primary_value or dm["primary"]["status"] != exp.primary_status:
            failures.append(f"Primary metric mismatch for {key}: {dm['primary']} vs {exp.primary_value}/{exp.primary_status}")
        if dm["secondary"]["value"] != exp.secondary_value or dm["secondary"]["meets_limit"] != exp.meets_limit:
            failures.append(f"Secondary metric mismatch for {key}: {dm['secondary']} vs {exp.secondary_value}/{exp.meets_limit}")

    # Test feasibility check
    exp_feas = compute_test_feasibility(req, unalloc)
    for comp in comparisons:
        if comp.get("status") == "proposed" and exp_feas:
            for fk, fv in exp_feas.items():
                if comp.get(fk) != fv:
                    failures.append(f"Proposed test {fk} mismatch: {comp.get(fk)} vs {fv}")

    # Creative source_id check
    for cr in creative_recs:
        sid = cr.get("source_id")
        if sid and not _is_valid_source_id(store, req, sid):
            failures.append(f"Creative rec source_id {sid!r} invalid/post-cutoff")

    # 3. Decision Audit: budget conservation, eligibility, caps, secondary limit, net_value > 0
    alloc_sum = sum(float(a["allocation_usd"]) for a in allocs)
    if not math.isclose(alloc_sum + unalloc, req.budget_usd, abs_tol=1e-6):
        failures.append(f"Budget mismatch: {alloc_sum} + {unalloc} != {req.budget_usd}")

    scope_totals: dict[str, float] = defaultdict(float)
    for a in allocs:
        ad_id = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        amt = float(a["allocation_usd"])
        scope_totals[sid] += amt

        cand = cand_map.get((ad_id, sid))
        if not cand:
            failures.append(f"Funded unknown/invalid pair {(ad_id, sid)}")
            continue
        if not cand.eligible:
            failures.append(f"Funded ineligible scope {sid}")
        ad_meta = store.ads_by_id.get(ad_id)
        if not ad_meta or ad_meta["ad_source"] != "campaign":
            failures.append(f"Funded non-campaign/peer ad {ad_id}")
        if cand.meets_limit is not True:
            failures.append(f"Funded placement failing/pending secondary limit: {(ad_id, sid)} meets_limit={cand.meets_limit}")
        if req.objective == "net_value" and (cand.primary_value is None or cand.primary_value <= 0):
            failures.append(f"Funded non-positive net_value placement {(ad_id, sid)}: {cand.primary_value}")
        if cand.effective_cap_usd is not None and amt > cand.effective_cap_usd + 1e-6:
            failures.append(f"Allocation ${amt} exceeds effective cap ${cand.effective_cap_usd} for {(ad_id, sid)}")

    for sid, tot in scope_totals.items():
        sc = store.scopes_by_id.get(sid)
        if sc and sc["max_spend_usd"] is not None and tot > float(sc["max_spend_usd"]) + 1e-6:
            failures.append(f"Scope {sid} total ${tot} exceeds max_spend_usd ${sc['max_spend_usd']}")

    verdict = "PASS" if not failures else "FAIL"
    return verdict, failures


def run_evaluation(
    requests_csv: Path = DEFAULT_REQUESTS_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    report_path: Path = EVALUATION_MD_PATH,
) -> tuple[int, int]:
    store = DatasetStore.load()
    with open(requests_csv, newline="", encoding="utf-8") as f:
        reqs = list(csv.DictReader(f))
    with open(output_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_COLUMNS, f"Header mismatch: {reader.fieldnames}"
        outs = {r["case_id"]: r for r in reader}

    assert len(outs) == len(reqs), f"Row count mismatch: {len(outs)} != {len(reqs)}"

    pass_cnt = 0
    fail_cnt = 0
    rows_md = []

    for r in reqs:
        cid = r["case_id"]
        verdict, reasons = evaluate_case(store, r, outs[cid])
        if verdict == "PASS":
            pass_cnt += 1
            note = "All Evidence, Reasoning, and Decision checks passed."
        else:
            fail_cnt += 1
            note = "; ".join(reasons)
        rows_md.append(f"| {cid} | {r['campaign_id']} | {verdict} | {note} |")

    md = [
        "# Evaluation Report",
        "",
        f"- **Total cases evaluated:** {len(reqs)}",
        f"- **PASS:** {pass_cnt}",
        f"- **FAIL:** {fail_cnt}",
        "",
        "| case_id | campaign_id | Verdict | Notes |",
        "| --- | --- | --- | --- |",
        *rows_md,
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Evaluation complete: PASS={pass_cnt}, FAIL={fail_cnt} -> {report_path}")
    return pass_cnt, fail_cnt


if __name__ == "__main__":
    run_evaluation()
