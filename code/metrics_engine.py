"""Deterministic metrics, pooling, A/B analysis, and test feasibility engine."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from data_loader import DatasetStore, is_partial_window_definition
from request_parser import ParsedRequest


_AD_LIMIT_CONTRIB_RE = re.compile(
    r"contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
    re.IGNORECASE,
)


def check_operator(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def safety_margin(value: float, operator: str, limit: float) -> float:
    """Positive means strictly inside limit; larger is safer."""
    if operator == "<=":
        return limit - value
    if operator == ">=":
        return value - limit
    return 0.0


@dataclass
class CandidateMetrics:
    ad_id: str
    scope_id: str
    eligible: bool
    scope_max_spend_usd: float | None
    ad_limit_max_spend_usd: float | None
    ad_limit_remaining_capacity: int | None
    effective_cap_usd: float | None

    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary_name: str
    primary_value: float | None
    primary_unit: str
    primary_status: str  # confirmed | pending | unavailable | partial_window | projected

    secondary_name: str
    secondary_value: float | None
    secondary_unit: str
    secondary_status: str
    secondary_operator: str
    secondary_limit: float
    meets_limit: bool | None

    efficiency_score: float | None  # For ranking: higher is better
    best_case_pct: float | None = None
    worst_case_pct: float | None = None
    max_tolerable_additional: int | None = None
    evidence_ids: list[dict[str, str]] = field(default_factory=list)


def evaluate_candidates(
    store: DatasetStore, req: ParsedRequest
) -> tuple[list[CandidateMetrics], list[dict[str, str]]]:
    """Evaluate all (scope_id, ad_id) pairs for a case_id strictly as of req.as_of."""
    scopes = store.scopes_by_case.get(req.campaign_id)  # fallback unused
    case_scopes = store.scopes_by_case.get(req.case_id, [])
    extra_evidence: list[dict[str, str]] = []
    candidates: list[CandidateMetrics] = []

    for scope in case_scopes:
        sid = scope["scope_id"]
        eligible = bool(scope["eligible"])
        deliveries = store.deliveries_by_scope.get(sid, [])

        # Group deliveries by ad_id
        by_ad: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in deliveries:
            # Skip peer ads for client allocation, though record if needed
            ad_meta = store.ads_by_id.get(d["ad_id"])
            if ad_meta and ad_meta["ad_source"] == "peer":
                continue
            by_ad[d["ad_id"]].append(d)

        for ad_id, ad_deliveries in sorted(by_ad.items()):
            ad_deliveries = [d for d in ad_deliveries if d["delivery_date"] <= req.as_of]
            if not ad_deliveries:
                continue

            total_spend = sum(float(d["spend_usd"]) for d in ad_deliveries)
            d_ids = [d["delivery_id"] for d in ad_deliveries]
            ev_refs: list[dict[str, str]] = []

            # 1. Pool outcome reports
            out_reports = []
            out_missing = False
            out_pending = False
            out_partial = False
            total_outcomes = 0

            for d in ad_deliveries:
                rep = store.get_outcome_report(
                    d["delivery_id"],
                    req.success_event,
                    req.as_of,
                    allow_provisional_snapshot=req.allow_provisional_snapshot,
                )
                if rep is None:
                    out_missing = True
                else:
                    out_reports.append(rep)
                    if is_partial_window_definition(rep.get("measurement_definition")):
                        out_partial = True
                    if rep["count"] is None:
                        out_pending = True
                    else:
                        total_outcomes += int(rep["count"])
                    ev_refs.append(
                        {
                            "source_id": rep["report_id"],
                            "detail": f"{scope.get('region') or scope['country']} qualifying outcome report for {ad_id} (reported {rep['reported_on']})",
                        }
                    )

            if out_missing and not out_reports:
                q_outcomes: int | None = None
                p_status = "unavailable"
            elif out_pending:
                q_outcomes = None
                p_status = "pending"
            elif out_partial:
                q_outcomes = total_outcomes
                p_status = "partial_window"
            else:
                q_outcomes = total_outcomes
                p_status = "confirmed"

            # Resolve active ad_limits early (reported_on <= as_of AND effective_on <= as_of)
            ad_lim = store.get_ad_limit(sid, ad_id, req.as_of)

            # 2. Compute primary metric
            p_unit = "USD" if req.objective in ("cost_per_outcome", "net_value") else "count"
            p_val: float | None = None
            eff_score: float | None = None

            if q_outcomes is not None:
                if req.objective == "cost_per_outcome":
                    if q_outcomes == 0:
                        p_val = None
                        p_status = "unavailable"
                    else:
                        p_val = round(total_spend / q_outcomes, 2)
                        eff_score = -(total_spend / q_outcomes)  # higher = lower CPO
                elif req.objective == "max_confirmed_outcomes":
                    p_val = int(q_outcomes)
                    if total_spend > 0:
                        eff_score = q_outcomes / total_spend
                elif req.objective == "net_value":
                    ad_lim_contrib: float | None = None
                    if ad_lim and ad_lim.get("reason"):
                        contrib_m = _AD_LIMIT_CONTRIB_RE.search(ad_lim["reason"])
                        if contrib_m:
                            ad_lim_contrib = float(contrib_m.group(1))
                    if ad_id in req.per_ad_contribution_usd:
                        unit_val = req.per_ad_contribution_usd[ad_id]
                    elif ad_lim_contrib is not None:
                        unit_val = ad_lim_contrib
                    elif req.outcome_value_usd is not None:
                        unit_val = req.outcome_value_usd
                    else:
                        unit_val = 0.0
                    net_unit = unit_val - req.incentive_cost_usd
                    if req.is_full_budget_reservation and total_spend > 0:
                        proj_outcomes = math.floor(req.budget_usd * (q_outcomes / total_spend))
                        p_val = round(proj_outcomes * net_unit - req.budget_usd, 2)
                        p_status = "projected"
                        eff_score = p_val / req.budget_usd if req.budget_usd > 0 else 0.0
                    else:
                        p_val = round(q_outcomes * net_unit - total_spend, 2)
                        if total_spend > 0:
                            eff_score = (q_outcomes * net_unit - total_spend) / total_spend

            # 3. Pool secondary reports
            sec_reports = []
            sec_missing = False
            sec_pending = False
            tot_num = 0
            tot_den = 0

            for d in ad_deliveries:
                srep = store.get_secondary_report(d["delivery_id"], req.secondary_metric, req.as_of)
                if srep is None:
                    sec_missing = True
                else:
                    sec_reports.append(srep)
                    if srep["numerator"] is None or srep["denominator"] is None:
                        sec_pending = True
                    else:
                        tot_num += int(srep["numerator"])
                        tot_den += int(srep["denominator"])
                    if srep["numerator"] is None:
                        exp_str = f" Expected {srep['settles_on']}." if srep.get("settles_on") else ""
                        detail = f"{req.secondary_metric} is pending.{exp_str}"
                    else:
                        detail = f"{req.secondary_metric} was {srep['numerator']} of {srep['denominator']} over {srep['window_days']} days."
                    ev_refs.append({"source_id": srep["report_id"], "detail": detail})

            best_case_pct = None
            worst_case_pct = None
            max_tolerable = None

            if sec_missing and not sec_reports:
                s_val: float | None = None
                s_status = "unavailable"
                meets: bool | None = None
            elif (
                sec_pending
                and req.fixed_cohort_total
                and req.fixed_cohort_unresolved is not None
                and req.fixed_cohort_adjudicated_events is not None
                and req.require_worst_case
                and any(r.get("denominator") == req.fixed_cohort_total for r in sec_reports)
            ):
                adj_events = req.fixed_cohort_adjudicated_events
                total = req.fixed_cohort_total
                unresolved = req.fixed_cohort_unresolved
                best_case_pct = round((adj_events / total) * 100.0, 2)
                worst_case_pct = round(((adj_events + unresolved) / total) * 100.0, 2)
                s_val = worst_case_pct
                s_status = "confirmed"
                meets = check_operator(worst_case_pct, req.secondary_operator, req.secondary_limit_pct)
                max_allowed_events = math.floor((req.secondary_limit_pct / 100.0) * total)
                max_tolerable = max(0, max_allowed_events - adj_events)
            elif sec_pending:
                s_val = None
                s_status = "pending"
                meets = None
            elif tot_den == 0:
                s_val = None
                s_status = "unavailable"
                meets = None
            else:
                # Check fixed partially-adjudicated cohort override
                if (
                    req.fixed_cohort_total
                    and req.fixed_cohort_unresolved is not None
                    and req.require_worst_case
                    and tot_den == req.fixed_cohort_adjudicated
                ):
                    best_case_pct = round((tot_num / req.fixed_cohort_total) * 100.0, 2)
                    worst_case_pct = round(
                        ((tot_num + req.fixed_cohort_unresolved) / req.fixed_cohort_total) * 100.0,
                        2,
                    )
                    s_val = worst_case_pct
                    s_status = "confirmed"
                    meets = check_operator(worst_case_pct, req.secondary_operator, req.secondary_limit_pct)
                    max_allowed_events = math.floor(
                        (req.secondary_limit_pct / 100.0) * req.fixed_cohort_total
                    )
                    max_tolerable = max(0, max_allowed_events - tot_num)
                else:
                    raw_pct = (tot_num / tot_den) * 100.0
                    s_val = 0.0 if tot_num == 0 else round(raw_pct, 2)
                    s_status = "confirmed"
                    meets = check_operator(raw_pct, req.secondary_operator, req.secondary_limit_pct)

            # 4. Resolve ad_limits caps and citations (active limit already fetched above)
            lim_spend = ad_lim["max_spend_usd"] if ad_lim else None
            lim_cap = ad_lim["remaining_capacity"] if ad_lim else None
            if ad_lim:
                ev_refs.append(
                    {
                        "source_id": ad_lim["limit_id"],
                        "detail": ad_lim["reason"],
                    }
                )

            cap_parts = []
            if scope["max_spend_usd"] is not None:
                cap_parts.append(float(scope["max_spend_usd"]))
            if lim_spend is not None:
                cap_parts.append(float(lim_spend))
            if lim_cap is not None and p_val and req.objective == "cost_per_outcome" and p_val > 0:
                cap_parts.append(float(math.floor(lim_cap * (total_spend / q_outcomes))))
            elif lim_cap is not None and lim_cap == 0:
                cap_parts.append(0.0)

            eff_cap = min(cap_parts) if cap_parts else None
            if eff_cap is not None:
                eff_cap = float(math.floor(eff_cap))

            candidates.append(
                CandidateMetrics(
                    ad_id=ad_id,
                    scope_id=sid,
                    eligible=eligible,
                    scope_max_spend_usd=scope["max_spend_usd"],
                    ad_limit_max_spend_usd=lim_spend,
                    ad_limit_remaining_capacity=lim_cap,
                    effective_cap_usd=eff_cap,
                    delivery_ids=d_ids,
                    spend_usd=round(total_spend, 2),
                    qualifying_outcomes=q_outcomes,
                    primary_name=req.objective,
                    primary_value=p_val,
                    primary_unit=p_unit,
                    primary_status=p_status,
                    secondary_name=req.secondary_metric,
                    secondary_value=s_val,
                    secondary_unit="percent",
                    secondary_status=s_status,
                    secondary_operator=req.secondary_operator,
                    secondary_limit=req.secondary_limit_pct,
                    meets_limit=meets,
                    efficiency_score=eff_score,
                    best_case_pct=best_case_pct,
                    worst_case_pct=worst_case_pct,
                    max_tolerable_additional=max_tolerable,
                    evidence_ids=ev_refs,
                )
            )

    return candidates, extra_evidence


def analyze_ab_tests(
    store: DatasetStore, req: ParsedRequest
) -> list[dict[str, Any]]:
    """Analyze completed ab_tests for this case_id by pooling deliveries per arm."""
    tests = store.get_ab_tests_for_case(req.case_id, req.as_of)
    analyzed: list[dict[str, Any]] = []

    for test in tests:
        comp_id = test["comparison_id"]
        rows = test["rows"]
        arms_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            arms_map[r["arm_id"]].append(r)

        arm_ids = sorted(arms_map.keys())
        arm_summaries = []
        changed_texts = {r["changed_element"] for r in rows}
        held_texts = {r["held_fixed"] for r in rows}

        for arm_id in arm_ids:
            d_ids = [r["delivery_id"] for r in arms_map[arm_id]]
            spend = 0.0
            outcomes = 0
            out_pending = False
            sec_num = 0
            sec_den = 0
            sec_pending = False
            ad_ids = set()

            for did in d_ids:
                d = store.deliveries_by_id.get(did)
                if not d:
                    continue
                spend += float(d["spend_usd"])
                ad_ids.add(d["ad_id"])
                orep = store.get_outcome_report(
                    did, req.success_event, req.as_of, req.allow_provisional_snapshot
                )
                if orep is None or orep["count"] is None:
                    out_pending = True
                else:
                    outcomes += int(orep["count"])

                srep = store.get_secondary_report(did, req.secondary_metric, req.as_of)
                if srep is None or srep["numerator"] is None or srep["denominator"] is None:
                    sec_pending = True
                else:
                    sec_num += int(srep["numerator"])
                    sec_den += int(srep["denominator"])

            cpo = round(spend / outcomes, 2) if (not out_pending and outcomes > 0) else None
            sec_pct = round((sec_num / sec_den) * 100.0, 2) if (not sec_pending and sec_den > 0) else None
            meets = (
                check_operator(sec_pct, req.secondary_operator, req.secondary_limit_pct)
                if sec_pct is not None
                else None
            )
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted(ad_ids),
                    "delivery_ids": d_ids,
                    "spend_usd": round(spend, 2),
                    "outcomes": None if out_pending else outcomes,
                    "cpo": cpo,
                    "sec_num": None if sec_pending else sec_num,
                    "sec_den": None if sec_pending else sec_den,
                    "sec_pct": sec_pct,
                    "meets_limit": meets,
                }
            )

        # Build deterministic finding
        parts = []
        for a in arm_summaries:
            cpo_s = f"${a['cpo']}" if a["cpo"] is not None else "pending/N/A"
            sec_s = (
                f"{a['sec_pct']}% ({a['sec_num']}/{a['sec_den']}, {'PASS' if a['meets_limit'] else 'FAIL'})"
                if a["sec_pct"] is not None
                else "pending"
            )
            d_str = "+".join(a["delivery_ids"])
            parts.append(
                f"{a['arm_id']} ({','.join(a['ad_ids'])}, {d_str}): ${a['spend_usd']} spend, {a['outcomes']} outcomes (CPO {cpo_s}), {req.secondary_metric} {sec_s}"
            )

        # Check confounding if multiple changed elements or multiple ad differences
        confound_note = ""
        if len(changed_texts) > 1 or any("multiple" in c.lower() or "and" in c.lower() for c in changed_texts):
            confound_note = " Note: if multiple creative elements varied together, credit the full ad for rollout and isolate one variable in a follow-up test."

        analyzed.append(
            {
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arm_ids,
                "varied": [next(iter(changed_texts))[:220]] if changed_texts else ["creative variant"],
                "held_fixed": [next(iter(held_texts))[:220]] if held_texts else ["audience, placement, offer"],
                "finding": "; ".join(parts) + "." + confound_note,
            }
        )

    return analyzed


def compute_test_feasibility(
    req: ParsedRequest, unallocated_budget_usd: float
) -> dict[str, Any]:
    """Compute deterministic cost & deadline feasibility for a proposed A/B test."""
    result: dict[str, Any] = {}
    if req.test_arm_cost_usd is not None:
        est_cost = round(2.0 * req.test_arm_cost_usd + req.test_setup_fee_usd, 2)
        result["estimated_cost_usd"] = int(est_cost) if est_cost.is_integer() else est_cost
        result["available_for_test_usd"] = (
            int(unallocated_budget_usd)
            if float(unallocated_budget_usd).is_integer()
            else round(unallocated_budget_usd, 2)
        )
        result["fits_budget"] = unallocated_budget_usd >= est_cost - 1e-9

    if req.test_target_date and req.test_delivery_days is not None:
        rep_days = req.test_reporting_days or 0
        start_dt = datetime.strptime(req.as_of, "%Y-%m-%d")
        settle_dt = start_dt + timedelta(days=req.test_delivery_days + rep_days)
        target_dt = datetime.strptime(req.test_target_date, "%Y-%m-%d")
        result["fits_deadline"] = settle_dt <= target_dt

    return result
