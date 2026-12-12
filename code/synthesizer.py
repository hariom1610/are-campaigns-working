"""Grounded synthesizer for creative recommendations, comparisons, evidence refs, and rationale."""

from __future__ import annotations

from typing import Any

from data_loader import DatasetStore
from llm_client import BoundedLLMClient
from metrics_engine import CandidateMetrics, analyze_ab_tests, compute_test_feasibility
from request_parser import ParsedRequest


def _ms_to_ts(ms: int) -> str:
    sec = ms // 1000
    return f"{sec // 60:02d}:{sec % 60:02d}"


def synthesize_qualitative_fields(
    store: DatasetStore,
    req: ParsedRequest,
    candidates: list[CandidateMetrics],
    allocations: list[dict[str, Any]],
    unallocated: int | float,
    media_index: dict[str, Any],
    llm: BoundedLLMClient | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]], str]:
    """Build creative_recommendations_json, comparisons_json, evidence_refs_json, and rationale."""
    evidence_refs: list[dict[str, str]] = []
    creative_recs: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = analyze_ab_tests(store, req)

    # 1. Collect candidate evidence_refs & scope/delivery refs
    eligible_scopes = {
        s["scope_id"]: s for s in store.scopes_by_case.get(req.case_id, []) if s["eligible"]
    }
    for sid, s in eligible_scopes.items():
        cap_str = f"Spend cap ${int(s['max_spend_usd']) if float(s['max_spend_usd']).is_integer() else s['max_spend_usd']}." if s["max_spend_usd"] is not None else "No scope cap."
        evidence_refs.append(
            {
                "source_id": sid,
                "detail": f"Eligible placement in {s.get('region') or s['country']} ({s['channel']}). {cap_str}",
            }
        )

    for c in candidates:
        evidence_refs.extend(c.evidence_ids)
        for did in c.delivery_ids:
            d = store.deliveries_by_id[did]
            if d["delivery_date"] <= req.as_of:
                evidence_refs.append(
                    {
                        "source_id": did,
                        "detail": f"{c.ad_id} ran in {eligible_scopes.get(c.scope_id, {}).get('region') or c.scope_id} on {d['delivery_date']} and spent ${d['spend_usd']}.",
                    }
                )

    for comp in comparisons:
        cid = comp.get("comparison_id")
        if cid:
            evidence_refs.append(
                {"source_id": cid, "detail": f"Completed comparison {cid} across {','.join(comp['arms'])}."}
            )

    # Explicit peer delivery refs if mentioned in question
    for did in req.explicit_delivery_ids:
        d = store.deliveries_by_id.get(did)
        if d and d["delivery_date"] <= req.as_of:
            evidence_refs.append(
                {
                    "source_id": did,
                    "detail": f"Referenced delivery {did} ({d['ad_id']}) on {d['delivery_date']}, spend ${d['spend_usd']}, {d['impressions']} impressions, {d['clicks']} clicks.",
                }
            )

    # 2. Creative recommendations (video segments, copy/CTA, media index)
    if req.needs_creative_rec:
        best_vid_seg = None
        best_vid_ad = None
        for c in candidates:
            if not c.eligible:
                continue
            for did in c.delivery_ids:
                segs = store.get_video_segments(did, req.as_of)
                if segs:
                    # Pick segment with highest CTA clicks (or highest retention)
                    top_seg = max(segs, key=lambda s: (s.get("cta_clicks") or 0, s.get("playbacks_at_end") or 0))
                    if best_vid_seg is None or (top_seg.get("cta_clicks") or 0) > (best_vid_seg.get("cta_clicks") or 0):
                        best_vid_seg = top_seg
                        best_vid_ad = c.ad_id

        if best_vid_seg and best_vid_ad:
            ts_range = f"{_ms_to_ts(best_vid_seg['segment_start_ms'])}–{_ms_to_ts(best_vid_seg['segment_end_ms'])}"
            ad_meta = store.ads_by_id.get(best_vid_ad, {})
            media_desc = media_index.get(ad_meta.get("media_path", ""), {}).get("visual_summary", "key product/CTA scene")
            creative_recs.append(
                {
                    "ad_variant_id": best_vid_ad,
                    "element": "video opening",
                    "reference": ts_range,
                    "proposed_change": f"Lead with the high-engagement segment at {ts_range} ({media_desc}).",
                    "reason": f"Segment {best_vid_seg['segment_report_id']} recorded {best_vid_seg.get('cta_clicks', 0)} CTA clicks across {best_vid_seg['playbacks_at_start']} starts.",
                    "source_id": best_vid_seg["segment_report_id"],
                }
            )
            evidence_refs.append(
                {
                    "source_id": best_vid_seg["segment_report_id"],
                    "detail": f"Video segment {ts_range} had {best_vid_seg.get('cta_clicks', 0)} CTA clicks.",
                }
            )
        else:
            # Anchor creative recommendation on top eligible or explicit ad
            target_ad = (
                allocations[0]["ad_variant_id"]
                if allocations
                else (req.explicit_ad_ids[0] if req.explicit_ad_ids else (candidates[0].ad_id if candidates else None))
            )
            if target_ad and target_ad in store.ads_by_id:
                ad_meta = store.ads_by_id[target_ad]
                media_desc = media_index.get(ad_meta.get("media_path", ""), {}).get("visual_summary", "creative asset")
                copy_snip = (ad_meta.get("ad_copy") or "")[:90]
                creative_recs.append(
                    {
                        "ad_variant_id": target_ad,
                        "element": "copy and visual hook",
                        "reference": copy_snip or ad_meta.get("media_path", ""),
                        "proposed_change": f"Test a clearer upfront value/eligibility cue aligned with CTA '{ad_meta.get('cta', '')}' and visual ({media_desc}).",
                        "reason": "Isolating a single creative change while holding audience and placement fixed verifies whether it improves primary outcomes within the secondary limit.",
                        "source_id": target_ad,
                    }
                )
                evidence_refs.append({"source_id": target_ad, "detail": f"Creative copy/CTA and media for {target_ad}."})

    # 3. Proposed A/B comparison if requested or test parameters given
    feas = compute_test_feasibility(req, unallocated)
    if req.needs_comparison and (not comparisons or req.test_arm_cost_usd is not None or req.needs_creative_rec):
        prop_comp: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current control", "isolated creative/copy variant"],
            "varied": ["single isolated creative/copy element"],
            "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm"],
            "decision_rule": (
                f"Switch only if the variant improves {req.objective} and keeps "
                f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% after both arms settle."
            ),
        }
        prop_comp.update(feas)
        comparisons.append(prop_comp)

    # 4. Build concise deterministic rationale
    if allocations:
        alloc_desc = ", ".join(
            f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}"
            for a in allocations
        )
        rationale = (
            f"Allocate {alloc_desc} (unallocated: ${unallocated}) based on confirmed evidence as of {req.as_of}, "
            f"optimizing {req.objective} while keeping {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
        )
    else:
        rationale = (
            f"Leave all ${req.budget_usd} unallocated as of {req.as_of}: no eligible placement has confirmed "
            f"positive performance within the {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% limit."
        )

    if feas:
        if "fits_budget" in feas:
            rationale += f" Proposed test costs ${feas['estimated_cost_usd']} vs ${feas['available_for_test_usd']} available (fits_budget={feas['fits_budget']})."
        if "fits_deadline" in feas:
            rationale += f" Timeline fits_deadline={feas['fits_deadline']}."

    # Optional bounded LLM polish for rationale only (numeric allocations/metrics remain locked)
    if llm and llm.enabled and req.needs_creative_rec:
        prompt = (
            f"Rewrite this marketing budget rationale in 2 concise, factual sentences without changing any numbers or IDs:\n"
            f"Question: {req.question}\nDraft: {rationale}"
        )
        polished = llm.generate_text(prompt, use_strong=False)
        if polished and len(polished) < 500:
            rationale = polished

    return creative_recs, comparisons, evidence_refs, rationale
