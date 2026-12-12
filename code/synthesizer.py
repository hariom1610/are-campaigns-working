"""Grounded synthesizer for creative recommendations, comparisons, evidence refs, and rationale."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from data_loader import DatasetStore
from llm_client import BoundedLLMClient
from metrics_engine import CandidateMetrics, analyze_ab_tests, compute_test_feasibility
from request_parser import ParsedRequest
from tools.media_cache import split_media_paths


def _ms_to_ts(ms: int) -> str:
    sec = ms // 1000
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _lookup_media_summary(media_path: str | None, media_index: dict[str, Any]) -> str:
    """Look up and join visual summaries across all split paths for an ad."""
    paths = split_media_paths(media_path)
    if not paths:
        return "creative asset"
    summaries: list[str] = []
    for i, p in enumerate(paths):
        entry = media_index.get(p) or {}
        vis = (entry.get("visual_summary") or entry.get("slug_summary") or "").strip()
        if vis:
            summaries.append(f"[Slide {i + 1}] {vis}" if len(paths) > 1 else vis)
    return " ".join(summaries) if summaries else "creative asset"


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _build_decision_packet(
    store: DatasetStore,
    req: ParsedRequest,
    candidates: list[CandidateMetrics],
    allocations: list[dict[str, Any]],
    unallocated: int | float,
    analyzed_comparisons: list[dict[str, Any]],
    feas: dict[str, Any],
    media_index: dict[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    """Build a frozen, grounded DecisionPacket and valid source_id allowlist for LLM synthesis."""
    valid_source_ids: set[str] = {req.case_id, req.campaign_id}
    cand_summaries: list[dict[str, Any]] = []
    ad_ids_of_interest: list[str] = []
    seen_ads: set[str] = set()

    for c in candidates:
        valid_source_ids.add(c.scope_id)
        valid_source_ids.add(c.ad_id)
        for did in c.delivery_ids:
            valid_source_ids.add(did)
        for ev in c.evidence_ids:
            if ev.get("source_id"):
                valid_source_ids.add(ev["source_id"])
        if c.ad_id not in seen_ads:
            seen_ads.add(c.ad_id)
            ad_ids_of_interest.append(c.ad_id)
        if c.eligible:
            cand_summaries.append(
                {
                    "ad_id": c.ad_id,
                    "scope_id": c.scope_id,
                    "spend_usd": c.spend_usd,
                    "qualifying_outcomes": c.qualifying_outcomes,
                    "primary_value": c.primary_value,
                    "primary_status": c.primary_status,
                    "secondary_value": c.secondary_value,
                    "secondary_status": c.secondary_status,
                    "meets_limit": c.meets_limit,
                    "best_case_pct": c.best_case_pct,
                    "worst_case_pct": c.worst_case_pct,
                    "max_tolerable_additional": c.max_tolerable_additional,
                }
            )

    for aid in req.explicit_ad_ids:
        if aid in store.ads_by_id and aid not in seen_ads:
            seen_ads.add(aid)
            ad_ids_of_interest.append(aid)
            valid_source_ids.add(aid)

    ads_context: list[dict[str, Any]] = []
    for aid in ad_ids_of_interest[:6]:
        ad_meta = store.ads_by_id.get(aid, {})
        segs_out: list[dict[str, Any]] = []
        for c in candidates:
            if c.ad_id != aid:
                continue
            for did in c.delivery_ids:
                for seg in store.get_video_segments(did, req.as_of):
                    valid_source_ids.add(seg["segment_report_id"])
                    segs_out.append(
                        {
                            "segment_report_id": seg["segment_report_id"],
                            "ts_range": f"{_ms_to_ts(seg['segment_start_ms'])}–{_ms_to_ts(seg['segment_end_ms'])}",
                            "playbacks_at_start": seg.get("playbacks_at_start"),
                            "playbacks_at_end": seg.get("playbacks_at_end"),
                            "cta_clicks": seg.get("cta_clicks"),
                        }
                    )
        ads_context.append(
            {
                "ad_id": aid,
                "brand": ad_meta.get("brand"),
                "ad_copy": ad_meta.get("ad_copy"),
                "cta": ad_meta.get("cta"),
                "visual_summary": _lookup_media_summary(ad_meta.get("media_path"), media_index),
                "video_segments": segs_out[:6],
            }
        )

    for comp in analyzed_comparisons:
        if comp.get("comparison_id"):
            valid_source_ids.add(comp["comparison_id"])

    packet = {
        "case_id": req.case_id,
        "as_of": req.as_of,
        "budget_usd": req.budget_usd,
        "objective": req.objective,
        "secondary_metric": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        "question": req.question,
        "locked_allocations": allocations,
        "locked_unallocated_usd": unallocated,
        "eligible_candidates": cand_summaries,
        "ads_and_media": ads_context,
        "completed_ab_tests": analyzed_comparisons,
        "test_feasibility": feas,
        "valid_source_ids": sorted(valid_source_ids),
    }
    return packet, valid_source_ids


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
        cap_str = (
            f"Spend cap ${int(s['max_spend_usd']) if float(s['max_spend_usd']).is_integer() else s['max_spend_usd']}."
            if s["max_spend_usd"] is not None
            else "No scope cap."
        )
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

    for did in req.explicit_delivery_ids:
        d = store.deliveries_by_id.get(did)
        if d and d["delivery_date"] <= req.as_of:
            evidence_refs.append(
                {
                    "source_id": did,
                    "detail": f"Referenced delivery {did} ({d['ad_id']}) on {d['delivery_date']}, spend ${d['spend_usd']}, {d['impressions']} impressions, {d['clicks']} clicks.",
                }
            )

    feas = compute_test_feasibility(req, unallocated)

    # 2. Deterministic fallback baseline for creative_recs, proposed_comparison, and rationale
    best_vid_seg = None
    best_vid_ad = None
    if req.needs_creative_rec:
        for c in candidates:
            if not c.eligible:
                continue
            for did in c.delivery_ids:
                segs = store.get_video_segments(did, req.as_of)
                if segs:
                    top_seg = max(segs, key=lambda s: (s.get("cta_clicks") or 0, s.get("playbacks_at_end") or 0))
                    if best_vid_seg is None or (top_seg.get("cta_clicks") or 0) > (best_vid_seg.get("cta_clicks") or 0):
                        best_vid_seg = top_seg
                        best_vid_ad = c.ad_id
                        evidence_refs.append(
                            {
                                "source_id": top_seg["segment_report_id"],
                                "detail": f"Video segment {_ms_to_ts(top_seg['segment_start_ms'])}–{_ms_to_ts(top_seg['segment_end_ms'])} had {top_seg.get('cta_clicks', 0)} CTA clicks.",
                            }
                        )

    if allocations:
        alloc_desc = ", ".join(
            f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}"
            for a in allocations
        )
        det_rationale = (
            f"Allocate {alloc_desc} (unallocated: ${unallocated}) based on confirmed evidence as of {req.as_of}, "
            f"optimizing {req.objective} while keeping {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
        )
    else:
        det_rationale = (
            f"Leave all ${req.budget_usd} unallocated as of {req.as_of}: no eligible placement has confirmed "
            f"positive performance within the {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% limit."
        )
    if feas:
        if "fits_budget" in feas:
            det_rationale += f" Proposed test costs ${feas['estimated_cost_usd']} vs ${feas['available_for_test_usd']} available (fits_budget={feas['fits_budget']})."
        if "fits_deadline" in feas:
            det_rationale += f" Timeline fits_deadline={feas['fits_deadline']}."

    rationale = det_rationale
    llm_handled_creative = False
    llm_handled_comparison = False

    # 3. Single bounded grounded Gemini JSON call when qualitative synthesis is requested
    need_proposed_comp = req.needs_comparison and (
        not comparisons or req.test_arm_cost_usd is not None or req.needs_creative_rec
    )
    if llm and llm.enabled and (req.needs_creative_rec or need_proposed_comp):
        packet, valid_source_ids = _build_decision_packet(
            store, req, candidates, allocations, unallocated, comparisons, feas, media_index
        )
        prompt = (
            "You are a senior performance marketing analyst. Using ONLY the frozen DecisionPacket JSON below, "
            "return a single JSON object with keys:\n"
            '1. "creative_recommendations": '
            + (
                "array of 1-2 concrete recommendations grounded in the ad_copy, cta, visual_summary, or video_segments. "
                'Each item MUST have: "ad_variant_id", "element", "reference" (exact timestamp/copy/visual detail), '
                '"proposed_change" (specific to this ad and question, never generic), "reason", and "source_id" (MUST be in valid_source_ids).'
                if req.needs_creative_rec
                else "empty array []."
            )
            + '\n2. "proposed_comparison": '
            + (
                'object with "arms" (array of 2 specific arm descriptions), "varied" (array of 1-2 specific elements), '
                '"held_fixed" (array of held-constant factors), and "decision_rule" (specific rule citing the objective and secondary limit).'
                if need_proposed_comp
                else "null."
            )
            + '\n3. "rationale": 2-3 concise factual sentences answering every sub-question in question, '
            "citing ONLY exact numbers, bounds, dates, and IDs from DecisionPacket.\n\n"
            f"DecisionPacket:\n{json.dumps(packet, ensure_ascii=False)}"
        )
        raw = llm.generate_text(prompt, use_strong=False, response_mime_type="application/json")
        if raw:
            try:
                parsed = json.loads(_strip_json_fences(raw))
                if isinstance(parsed, dict):
                    if req.needs_creative_rec and isinstance(parsed.get("creative_recommendations"), list):
                        for item in parsed["creative_recommendations"][:2]:
                            if not isinstance(item, dict):
                                continue
                            ad_vid = str(item.get("ad_variant_id") or "")
                            if ad_vid not in store.ads_by_id:
                                ad_vid = (
                                    allocations[0]["ad_variant_id"]
                                    if allocations
                                    else (req.explicit_ad_ids[0] if req.explicit_ad_ids else (candidates[0].ad_id if candidates else ""))
                                )
                            sid = str(item.get("source_id") or "")
                            if sid not in valid_source_ids:
                                sid = ad_vid if ad_vid in valid_source_ids else req.case_id
                            if item.get("proposed_change") and item.get("reference"):
                                creative_recs.append(
                                    {
                                        "ad_variant_id": ad_vid,
                                        "element": str(item.get("element") or "creative hook"),
                                        "reference": str(item["reference"]),
                                        "proposed_change": str(item["proposed_change"]),
                                        "reason": str(item.get("reason") or ""),
                                        "source_id": sid,
                                    }
                                )
                        if creative_recs:
                            llm_handled_creative = True

                    if need_proposed_comp and isinstance(parsed.get("proposed_comparison"), dict):
                        pc = parsed["proposed_comparison"]
                        if pc.get("arms") and pc.get("varied") and pc.get("decision_rule"):
                            prop_comp: dict[str, Any] = {
                                "status": "proposed",
                                "comparison_id": None,
                                "arms": list(pc["arms"]),
                                "varied": list(pc["varied"]) if isinstance(pc["varied"], list) else [str(pc["varied"])],
                                "held_fixed": list(pc.get("held_fixed") or ["audience", "placement", "offer", "spend per arm"]),
                                "decision_rule": str(pc["decision_rule"]),
                            }
                            prop_comp.update(feas)
                            comparisons.append(prop_comp)
                            llm_handled_comparison = True

                    if isinstance(parsed.get("rationale"), str) and parsed["rationale"].strip():
                        rat_clean = parsed["rationale"].replace("\n", " ").strip()
                        if len(rat_clean) <= 900:
                            rationale = rat_clean
            except Exception:
                pass

    # 4. Deterministic fallback if offline or LLM JSON failed
    if req.needs_creative_rec and not llm_handled_creative:
        if best_vid_seg and best_vid_ad:
            ts_range = f"{_ms_to_ts(best_vid_seg['segment_start_ms'])}–{_ms_to_ts(best_vid_seg['segment_end_ms'])}"
            ad_meta = store.ads_by_id.get(best_vid_ad, {})
            media_desc = _lookup_media_summary(ad_meta.get("media_path"), media_index)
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
        else:
            target_ad = (
                allocations[0]["ad_variant_id"]
                if allocations
                else (req.explicit_ad_ids[0] if req.explicit_ad_ids else (candidates[0].ad_id if candidates else None))
            )
            if target_ad and target_ad in store.ads_by_id:
                ad_meta = store.ads_by_id[target_ad]
                media_desc = _lookup_media_summary(ad_meta.get("media_path"), media_index)
                copy_snip = (ad_meta.get("ad_copy") or "")[:90]
                creative_recs.append(
                    {
                        "ad_variant_id": target_ad,
                        "element": "copy and visual hook",
                        "reference": copy_snip or ad_meta.get("media_path", ""),
                        "proposed_change": f"Surface the core eligibility and CTA '{ad_meta.get('cta', '')}' earlier alongside {media_desc}.",
                        "reason": "Isolating a single creative change while holding audience and placement fixed verifies whether it improves primary outcomes within the secondary limit.",
                        "source_id": target_ad,
                    }
                )
                evidence_refs.append({"source_id": target_ad, "detail": f"Creative copy/CTA and media for {target_ad}."})

    if need_proposed_comp and not llm_handled_comparison:
        target_ad = (
            allocations[0]["ad_variant_id"]
            if allocations
            else (req.explicit_ad_ids[0] if req.explicit_ad_ids else (candidates[0].ad_id if candidates else "control"))
        )
        prop_comp = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [f"{target_ad} current control", f"{target_ad} single-element variant"],
            "varied": ["opening hook / copy order"],
            "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm"],
            "decision_rule": (
                f"Switch only if the variant improves {req.objective} and keeps "
                f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% after both arms settle."
            ),
        }
        prop_comp.update(feas)
        comparisons.append(prop_comp)

    # 5. Deterministic fixed-cohort bounds summary in rationale when applicable
    cohort_notes: list[str] = []
    for c in candidates:
        if c.best_case_pct is not None and c.worst_case_pct is not None:
            cmp_op = c.secondary_operator if c.meets_limit else (">" if c.secondary_operator == "<=" else "<")
            total = req.fixed_cohort_total
            unres = req.fixed_cohort_unresolved
            adj_ev = req.fixed_cohort_adjudicated_events
            max_allowed = math.floor((c.secondary_limit / 100.0) * total) if total else None
            if max_allowed is not None and adj_ev is not None and unres is not None:
                tol_beyond_worst = max(0, max_allowed - (adj_ev + unres))
            else:
                tol_beyond_worst = 0
            tol_from_adj = c.max_tolerable_additional if c.max_tolerable_additional is not None else 0
            if c.meets_limit:
                change_clause = (
                    f"a settled or revised audit exceeding {c.secondary_limit}% "
                    f"(>{max_allowed} total events) would change the decision"
                    if max_allowed is not None
                    else "a settled audit exceeding the limit would change the decision"
                )
            else:
                unres_str = f"{unres} unresolved checkouts" if unres is not None else "unresolved checkouts"
                total_str = f"<= {max_allowed} total, " if max_allowed is not None else ""
                change_clause = (
                    f"clearing the {unres_str} with <= {tol_from_adj} additional event "
                    f"({total_str}<= {c.secondary_limit}%) would flip allocation to {c.ad_id}"
                )
            cohort_notes.append(
                f"Fixed-cohort bounds for {c.ad_id}: {c.best_case_pct}% best-case, "
                f"{c.worst_case_pct}% worst-case {cmp_op} {c.secondary_limit}%, "
                f"{tol_beyond_worst} additional events tolerable beyond worst-case "
                f"(at most {tol_from_adj} across unresolved); {change_clause}."
            )
    if cohort_notes:
        extra = " ".join(cohort_notes)
        if "best-case" not in rationale.lower() or "worst-case" not in rationale.lower():
            rationale = f"{rationale} {extra}".strip()

    return creative_recs, comparisons, evidence_refs, rationale
