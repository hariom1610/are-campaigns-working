"""Hard immutability verifier for output rows before CSV/trace emission."""

from __future__ import annotations

import json
import math
from typing import Any

from data_loader import DatasetStore
from metrics_engine import CandidateMetrics
from request_parser import ParsedRequest


def build_decision_metrics_json(candidates: list[CandidateMetrics]) -> list[dict[str, Any]]:
    """Build deterministic decision_metrics_json strictly from CandidateMetrics."""
    out = []
    for c in candidates:
        if not c.eligible:
            continue
        sec_obj: dict[str, Any] = {
            "name": c.secondary_name,
            "value": c.secondary_value,
            "unit": c.secondary_unit,
            "status": c.secondary_status,
            "operator": c.secondary_operator,
            "limit": c.secondary_limit,
            "meets_limit": c.meets_limit,
        }
        if c.best_case_pct is not None and c.worst_case_pct is not None:
            sec_obj["best_case_pct"] = c.best_case_pct
            sec_obj["worst_case_pct"] = c.worst_case_pct
            if c.max_tolerable_additional is not None:
                sec_obj["max_tolerable_additional"] = c.max_tolerable_additional

        out.append(
            {
                "ad_variant_id": c.ad_id,
                "scope": {"scope_id": c.scope_id},
                "spend_usd": c.spend_usd,
                "qualifying_outcomes": c.qualifying_outcomes,
                "primary": {
                    "name": c.primary_name,
                    "value": c.primary_value,
                    "unit": c.primary_unit,
                    "status": c.primary_status,
                },
                "secondary": sec_obj,
            }
        )
    return out


def verify_and_lock_row(
    store: DatasetStore,
    req: ParsedRequest,
    candidates: list[CandidateMetrics],
    det_allocations: list[dict[str, Any]],
    det_unallocated: int | float,
    creative_recs: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    evidence_refs: list[dict[str, str]],
    rationale: str,
) -> dict[str, Any]:
    """
    Lock all numeric allocations, unallocated_budget_usd, and decision_metrics_json
    to deterministic outputs, validate evidence_refs against as_of, and return CSV-ready row.
    """
    # 1. Budget conservation check
    alloc_sum = sum(a["allocation_usd"] for a in det_allocations)
    assert math.isclose(alloc_sum + det_unallocated, req.budget_usd, abs_tol=1e-6), (
        f"{req.case_id}: budget mismatch {alloc_sum} + {det_unallocated} != {req.budget_usd}"
    )

    # 2. Filter evidence_refs to valid known source_ids
    valid_refs = []
    seen_ids = set()
    for ref in evidence_refs:
        sid = ref.get("source_id", "")
        if not sid or sid in seen_ids:
            continue
        if _is_valid_source_id(store, req, sid):
            seen_ids.add(sid)
            valid_refs.append({"source_id": sid, "detail": ref.get("detail", "")})

    # Ensure at least case_id is cited
    if req.case_id not in seen_ids:
        valid_refs.insert(
            0,
            {
                "source_id": req.case_id,
                "detail": f"Objective {req.objective}, budget ${req.budget_usd}, cutoff {req.as_of}, limit {req.secondary_operator} {req.secondary_limit_pct}%.",
            },
        )

    # 3. Validate creative_recommendations source_ids against as_of
    locked_creative_recs: list[dict[str, Any]] = []
    for cr in creative_recs:
        if not isinstance(cr, dict):
            continue
        cr_copy = dict(cr)
        sid = str(cr_copy.get("source_id") or "")
        if not _is_valid_source_id(store, req, sid):
            ad_vid = str(cr_copy.get("ad_variant_id") or "")
            cr_copy["source_id"] = ad_vid if _is_valid_source_id(store, req, ad_vid) else req.case_id
        locked_creative_recs.append(cr_copy)

    dec_metrics = build_decision_metrics_json(candidates)

    return {
        "case_id": req.case_id,
        "allocations_json": json.dumps(det_allocations, separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": (
            int(det_unallocated)
            if float(det_unallocated).is_integer()
            else round(float(det_unallocated), 2)
        ),
        "decision_metrics_json": json.dumps(dec_metrics, separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(
            locked_creative_recs, separators=(",", ":"), ensure_ascii=False
        ),
        "comparisons_json": json.dumps(comparisons, separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(valid_refs, separators=(",", ":"), ensure_ascii=False),
        "rationale": rationale.replace("\n", " ").strip(),
    }


def _is_valid_source_id(store: DatasetStore, req: ParsedRequest, sid: str) -> bool:
    if sid == req.case_id or sid == req.campaign_id:
        return True
    if sid in store.scopes_by_id:
        return True
    if sid in store.ads_by_id:
        return True
    if sid in store.deliveries_by_id:
        return store.deliveries_by_id[sid]["delivery_date"] <= req.as_of
    if sid.startswith("outcome-report_"):
        for reps in store.outcomes_by_delivery.values():
            for r in reps:
                if r["report_id"] == sid:
                    return r["reported_on"] <= req.as_of
    if sid.startswith("secondary-report_"):
        for reps in store.secondary_by_delivery.values():
            for r in reps:
                if r["report_id"] == sid:
                    return r["reported_on"] <= req.as_of
    if sid.startswith("ad-limit_"):
        for reps in store.ad_limits_by_key.values():
            for r in reps:
                if r["limit_id"] == sid:
                    return r["reported_on"] <= req.as_of
    if sid in store.ab_tests_by_id:
        return any(r["reported_on"] <= req.as_of for r in store.ab_tests_by_id[sid])
    if sid.startswith("video-segment_"):
        for reps in store.video_segments_by_delivery.values():
            for r in reps:
                if r["segment_report_id"] == sid:
                    return r["reported_on"] <= req.as_of
    return False
