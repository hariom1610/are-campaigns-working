"""Benchmark deterministic core against all 37 worked examples in sample_output.csv."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from allocator import allocate_budget
from config import DATASET_DIR
from data_loader import DatasetStore
from metrics_engine import evaluate_candidates
from request_parser import parse_request
from verifier import build_decision_metrics_json


def main():
    store = DatasetStore.load()
    with open(DATASET_DIR / "sample_marketing_requests.csv", newline="", encoding="utf-8") as f:
        sreqs = list(csv.DictReader(f))
    with open(DATASET_DIR / "sample_output.csv", newline="", encoding="utf-8") as f:
        souts = {r["case_id"]: r for r in csv.DictReader(f)}

    alloc_matches = 0
    unalloc_matches = 0
    mismatches = []

    for row in sreqs:
        cid = row["case_id"]
        req = parse_request(row)
        cands, _ = evaluate_candidates(store, req)
        allocs, unalloc = allocate_budget(cands, req)

        exp_allocs = json.loads(souts[cid]["allocations_json"])
        exp_unalloc = float(souts[cid]["unallocated_budget_usd"])

        got_set = {(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in allocs}
        exp_set = {(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in exp_allocs}

        a_ok = got_set == exp_set
        u_ok = abs(float(unalloc) - exp_unalloc) < 1e-6
        if a_ok:
            alloc_matches += 1
        if u_ok:
            unalloc_matches += 1
        if not (a_ok and u_ok):
            mismatches.append((cid, got_set, exp_set, unalloc, exp_unalloc))

    print(f"Sample Benchmark: {len(sreqs)} cases")
    print(f"  Allocations exact match: {alloc_matches}/{len(sreqs)}")
    print(f"  Unallocated exact match: {unalloc_matches}/{len(sreqs)}")
    for cid, g, e, gu, eu in mismatches:
        print(f"  MISMATCH {cid}: got={g} (unalloc={gu}) vs exp={e} (unalloc={eu})")


if __name__ == "__main__":
    main()
