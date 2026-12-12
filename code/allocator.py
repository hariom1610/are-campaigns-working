"""Deterministic constrained budget allocator."""

from __future__ import annotations

import math
from typing import Any

from metrics_engine import CandidateMetrics, safety_margin
from request_parser import ParsedRequest


def allocate_budget(
    candidates: list[CandidateMetrics], req: ParsedRequest
) -> tuple[list[dict[str, Any]], int | float]:
    """
    Allocate req.budget_usd greedily by per-dollar objective efficiency,
    strictly respecting eligibility, secondary limit (meets_limit == True),
    scope caps, ad_limits caps, net_value > 0, and whole-USD flooring.
    """
    eligible_passing = [
        c
        for c in candidates
        if c.eligible
        and c.meets_limit is True
        and c.primary_status in ("confirmed", "projected")
        and c.primary_value is not None
        and c.efficiency_score is not None
        and (req.objective != "net_value" or c.primary_value > 0)
        and (c.effective_cap_usd is None or c.effective_cap_usd >= 1.0)
    ]

    # Sort by efficiency_score DESC, safety_margin DESC, outcomes DESC, (scope_id, ad_id) ASC
    eligible_passing.sort(
        key=lambda c: (
            -round(c.efficiency_score or 0.0, 9),
            -round(
                safety_margin(c.secondary_value or 0.0, c.secondary_operator, c.secondary_limit),
                6,
            ),
            -(c.qualifying_outcomes or 0),
            c.scope_id,
            c.ad_id,
        )
    )

    total_budget = int(math.floor(req.budget_usd))
    remaining_budget = total_budget
    allocations: list[dict[str, Any]] = []

    if req.is_full_budget_reservation:
        if eligible_passing:
            best = eligible_passing[0]
            cap = best.effective_cap_usd if best.effective_cap_usd is not None else total_budget
            if cap >= total_budget and total_budget > 0:
                allocations.append(
                    {
                        "ad_variant_id": best.ad_id,
                        "scope": {"scope_id": best.scope_id},
                        "allocation_usd": total_budget,
                    }
                )
                remaining_budget = 0
        return allocations, remaining_budget

    # Track remaining scope-level cap across all ads in the same scope
    remaining_scope_cap: dict[str, float] = {}
    for c in candidates:
        if c.scope_max_spend_usd is not None:
            remaining_scope_cap[c.scope_id] = float(math.floor(c.scope_max_spend_usd))

    # Track question-embedded shared ad caps (e.g. ad_135 and ad_136 together <= $110)
    remaining_shared_caps: list[list[Any]] = [
        [set(ad_ids), float(math.floor(cap))] for ad_ids, cap in req.shared_ad_caps
    ]

    for c in eligible_passing:
        if remaining_budget <= 0:
            break

        cap = float(remaining_budget)
        if c.effective_cap_usd is not None:
            cap = min(cap, c.effective_cap_usd)
        if c.scope_id in remaining_scope_cap:
            cap = min(cap, remaining_scope_cap[c.scope_id])
        for ad_set, rem_shared in remaining_shared_caps:
            if c.ad_id in ad_set:
                cap = min(cap, rem_shared)

        alloc_amt = int(math.floor(cap))
        if alloc_amt <= 0:
            continue

        allocations.append(
            {
                "ad_variant_id": c.ad_id,
                "scope": {"scope_id": c.scope_id},
                "allocation_usd": alloc_amt,
            }
        )
        remaining_budget -= alloc_amt
        if c.scope_id in remaining_scope_cap:
            remaining_scope_cap[c.scope_id] -= alloc_amt
        for shared_entry in remaining_shared_caps:
            if c.ad_id in shared_entry[0]:
                shared_entry[1] -= alloc_amt

    return allocations, remaining_budget
