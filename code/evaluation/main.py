"""Independent 500-case evaluator auditing Evidence, Reasoning, and Decision directly via SQLite."""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import (
    DATASET_DIR,
    DEFAULT_OUTPUT_CSV,
    DEFAULT_REQUESTS_CSV,
    EVALUATION_MD_PATH,
    OUTPUT_COLUMNS,
    TRACES_DIR,
)

BOILERPLATE_PHRASES = (
    "isolated creative/copy variant",
    "test a clearer upfront value/eligibility cue",
)

AUTH_PHRASES = (
    "final unique qualifying outcomes",
    "signed review replacing",
    "signed seven-day reconciliation",
    "signed return reconciliation",
    "reconciled unique qualifying",
    "final attributed outcome",
)

NON_AUTH_PHRASES = (
    "dashboard placeholder",
    "provisional",
    "incomplete day",
    "only the first six hours",
    "partial export",
    "migration reconciliation pending",
    "operational dashboard export",
)

PARTIAL_WINDOW_PHRASES = (
    "partial export",
    "incomplete day",
    "only the first six hours",
    "final day is a partial",
)

_AD_LIMIT_CONTRIB_RE = re.compile(
    r"contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
    re.IGNORECASE,
)


def _auth_rank(defn: str | None) -> int:
    if not defn:
        return 1
    low = defn.lower()
    if any(p in low for p in AUTH_PHRASES):
        return 2
    if any(p in low for p in NON_AUTH_PHRASES):
        return 0
    return 1


def _is_partial_window(defn: str | None) -> bool:
    if not defn:
        return False
    low = defn.lower()
    return any(p in low for p in PARTIAL_WINDOW_PHRASES)


def _check_op(val: float, op: str, limit: float) -> bool:
    if op == "<=":
        return val <= limit + 1e-9
    if op == ">=":
        return val >= limit - 1e-9
    raise ValueError(f"Unsupported operator: {op}")


class IndependentDB:
    """Direct SQLite reader for independent verification (zero shared agent engine code)."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._conns: dict[str, sqlite3.Connection] = {}
        db_files = {
            "ads": "ads.sqlite",
            "scopes": "case_scopes.sqlite",
            "deliveries": "delivery_report.sqlite",
            "outcomes": "outcome_reports.sqlite",
            "secondary": "secondary_reports.sqlite",
            "ad_limits": "ad_limits.sqlite",
            "ab_tests": "ab_tests.sqlite",
            "video": "video_segment_metrics.sqlite",
        }
        for key, fname in db_files.items():
            conn = sqlite3.connect(str(dataset_dir / fname))
            conn.row_factory = sqlite3.Row
            self._conns[key] = conn

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def query(self, db_key: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conns[db_key].execute(sql, params).fetchall()]

    def query_one(self, db_key: str, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        row = self._conns[db_key].execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def is_valid_source_id(self, sid: str, case_id: str, campaign_id: str, as_of: str) -> bool:
        if sid in (case_id, campaign_id):
            return True
        if self.query_one("scopes", "SELECT 1 FROM case_scopes WHERE scope_id = ?", (sid,)):
            return True
        if self.query_one("ads", "SELECT 1 FROM ads WHERE ad_id = ?", (sid,)):
            return True
        if sid.startswith("delivery_"):
            row = self.query_one(
                "deliveries",
                "SELECT delivery_date FROM delivery_report WHERE delivery_id = ?",
                (sid,),
            )
            return bool(row and row["delivery_date"] <= as_of)
        if sid.startswith("outcome-report_"):
            row = self.query_one(
                "outcomes",
                "SELECT reported_on FROM outcome_reports WHERE report_id = ?",
                (sid,),
            )
            return bool(row and row["reported_on"] <= as_of)
        if sid.startswith("secondary-report_"):
            row = self.query_one(
                "secondary",
                "SELECT reported_on FROM secondary_reports WHERE report_id = ?",
                (sid,),
            )
            return bool(row and row["reported_on"] <= as_of)
        if sid.startswith("ad-limit_"):
            row = self.query_one(
                "ad_limits",
                "SELECT reported_on FROM ad_limits WHERE limit_id = ?",
                (sid,),
            )
            return bool(row and row["reported_on"] <= as_of)
        if sid.startswith("ab-test_") or sid.startswith("comparison_"):
            rows = self.query(
                "ab_tests",
                "SELECT reported_on FROM ab_tests WHERE comparison_id = ?",
                (sid,),
            )
            return any(r["reported_on"] <= as_of for r in rows)
        if sid.startswith("video-segment_"):
            row = self.query_one(
                "video",
                "SELECT reported_on FROM video_segment_metrics WHERE segment_report_id = ?",
                (sid,),
            )
            return bool(row and row["reported_on"] <= as_of)
        return False


def _parse_constraints_independently(req_row: dict[str, str]) -> dict[str, Any]:
    q = req_row["question"] or ""
    q_low = q.lower()
    as_of = req_row["as_of"].strip()

    per_ad_contrib: dict[str, float] = {}
    eff_match = re.search(r"effective on (\d{4}-\d{2}-\d{2})", q_low)
    if not (eff_match and eff_match.group(1) > as_of):
        for amt_s, aid in re.findall(r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[a-z\s]+?)?\s*for\s+(ad_\d+)", q_low):
            per_ad_contrib[aid] = float(amt_s)
        for aid, amt_s in re.findall(r"(ad_\d+)\s*(?::|at|is|=)\s*\$(\d+(?:\.\d+)?)", q_low):
            per_ad_contrib.setdefault(aid, float(amt_s))

    shared_caps: list[tuple[set[str], float]] = []
    shared_cover = re.search(r"the shared cap covers\s+(.+?)\s+together", q_low)
    if shared_cover:
        ads = set(re.findall(r"ad_\d+", shared_cover.group(1)))
        if ads:
            entries = [
                (d, float(amt))
                for d, amt in re.findall(
                    r"the shared cap published and effective on (\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
                    q_low,
                )
                if d <= as_of
            ]
            if entries:
                entries.sort(key=lambda x: x[0])
                shared_caps.append((ads, entries[-1][1]))

    cohort_total_m = re.search(r"fixed\s+(\d+)[-\s]\w*\s*cohort", q_low)
    adj_m = re.search(r"(\d+)\s+(?:have been\s+)?adjudicated", q_low)
    adj_ev_m = re.search(r"records\s+(\d+)\s+\w+\s+among\s+the\s+\d+\s+adjudicated", q_low)
    unres_m = re.search(r"(\d+|two|one|three|four|five)\s+(?:are\s+)?unresolved", q_low)
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    unres_val = None
    if unres_m:
        raw_u = unres_m.group(1)
        unres_val = word_map.get(raw_u, int(raw_u) if raw_u.isdigit() else None)

    arm_m = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?per\s+arm", q_low)
    fee_m = re.search(r"one-time\s+\$(\d+(?:\.\d+)?)\s*(?:setup\s+)?fee", q_low)

    return {
        "allow_provisional": ("latest published snapshot" in q_low and "even if reconciliation is pending" in q_low),
        "per_ad_contrib": per_ad_contrib,
        "shared_caps": shared_caps,
        "fixed_total": int(cohort_total_m.group(1)) if cohort_total_m else None,
        "fixed_adj": int(adj_m.group(1)) if adj_m else None,
        "fixed_adj_events": int(adj_ev_m.group(1)) if adj_ev_m else None,
        "fixed_unres": unres_val,
        "require_worst_case": ("worst-case" in q_low or "worst case" in q_low),
        "full_budget_res": ("full-budget alternative" in q_low or "reservations are full-budget" in q_low),
        "test_arm_cost": float(arm_m.group(1)) if arm_m else None,
        "test_setup_fee": float(fee_m.group(1)) if fee_m else 0.0,
    }


def _recompute_candidates_independently(
    db: IndependentDB, req_row: dict[str, str], cons: dict[str, Any]
) -> dict[tuple[str, str], dict[str, Any]]:
    case_id = req_row["case_id"].strip()
    as_of = req_row["as_of"].strip()
    budget_usd = float(req_row["budget_usd"])
    objective = req_row["objective"].strip()
    success_event = req_row["success_event"].strip()
    outcome_val = float(req_row["outcome_value_usd"]) if req_row.get("outcome_value_usd") else None
    incentive_cost = float(req_row["incentive_cost_usd"]) if req_row.get("incentive_cost_usd") else 0.0
    sec_metric = req_row["secondary_metric"].strip()
    sec_op = req_row["secondary_operator"].strip()
    sec_limit = float(req_row["secondary_limit_pct"])

    scopes = db.query("scopes", "SELECT * FROM case_scopes WHERE case_id = ?", (case_id,))
    result: dict[tuple[str, str], dict[str, Any]] = {}

    for sc in scopes:
        sid = sc["scope_id"]
        eligible = bool(sc["eligible"])
        deliveries = db.query(
            "deliveries",
            "SELECT * FROM delivery_report WHERE scope_id = ? AND delivery_date <= ?",
            (sid, as_of),
        )
        by_ad: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in deliveries:
            ad_row = db.query_one("ads", "SELECT ad_source FROM ads WHERE ad_id = ?", (d["ad_id"],))
            if ad_row and ad_row["ad_source"] == "peer":
                continue
            by_ad[d["ad_id"]].append(d)

        for ad_id, ad_dels in by_ad.items():
            total_spend = sum(float(d["spend_usd"]) for d in ad_dels)

            # Dual-date ad_limits (reported_on <= as_of AND effective_on <= as_of)
            lims = db.query(
                "ad_limits",
                "SELECT * FROM ad_limits WHERE scope_id = ? AND ad_id = ? AND reported_on <= ? AND effective_on <= ?",
                (sid, ad_id, as_of, as_of),
            )
            ad_lim = None
            if lims:
                lims.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
                ad_lim = lims[-1]

            # Outcome reports
            out_reps = []
            out_missing = False
            out_pending = False
            out_partial = False
            tot_outcomes = 0
            for d in ad_dels:
                reps = db.query(
                    "outcomes",
                    "SELECT * FROM outcome_reports WHERE delivery_id = ? AND event = ? AND reported_on <= ?",
                    (d["delivery_id"], success_event, as_of),
                )
                if not cons["allow_provisional"]:
                    non_prov = [r for r in reps if "provisional" not in (r.get("measurement_definition") or "").lower()]
                    if non_prov:
                        reps = non_prov
                if not reps:
                    out_missing = True
                else:
                    if cons["allow_provisional"]:
                        reps.sort(key=lambda r: (1 if r["count"] is not None else 0, 0, r["reported_on"], r["report_id"]))
                    else:
                        reps.sort(key=lambda r: (_auth_rank(r.get("measurement_definition")), 1 if r["count"] is not None else 0, r["reported_on"], r["report_id"]))
                    best_r = reps[-1]
                    out_reps.append(best_r)
                    if _is_partial_window(best_r.get("measurement_definition")):
                        out_partial = True
                    if best_r["count"] is None:
                        out_pending = True
                    else:
                        tot_outcomes += int(best_r["count"])

            if out_missing and not out_reps:
                q_out = None
                p_status = "unavailable"
            elif out_pending:
                q_out = None
                p_status = "pending"
            elif out_partial:
                q_out = tot_outcomes
                p_status = "partial_window"
            else:
                q_out = tot_outcomes
                p_status = "confirmed"

            p_val: float | None = None
            if q_out is not None:
                if objective == "cost_per_outcome":
                    if q_out == 0:
                        p_val = None
                        p_status = "unavailable"
                    else:
                        p_val = round(total_spend / q_out, 2)
                elif objective == "max_confirmed_outcomes":
                    p_val = int(q_out)
                elif objective == "net_value":
                    ad_lim_contrib = None
                    if ad_lim and ad_lim.get("reason"):
                        contrib_m = _AD_LIMIT_CONTRIB_RE.search(ad_lim["reason"])
                        if contrib_m:
                            ad_lim_contrib = float(contrib_m.group(1))
                    if ad_id in cons["per_ad_contrib"]:
                        u_val = cons["per_ad_contrib"][ad_id]
                    elif ad_lim_contrib is not None:
                        u_val = ad_lim_contrib
                    elif outcome_val is not None:
                        u_val = outcome_val
                    else:
                        u_val = 0.0
                    net_u = u_val - incentive_cost
                    if cons["full_budget_res"] and total_spend > 0:
                        proj_out = math.floor(budget_usd * (q_out / total_spend))
                        p_val = round(proj_out * net_u - budget_usd, 2)
                        p_status = "projected"
                    else:
                        p_val = round(q_out * net_u - total_spend, 2)

            # Secondary reports
            sec_reps = []
            sec_missing = False
            sec_pending = False
            tot_num = 0
            tot_den = 0
            for d in ad_dels:
                sreps = db.query(
                    "secondary",
                    "SELECT * FROM secondary_reports WHERE delivery_id = ? AND metric = ? AND reported_on <= ?",
                    (d["delivery_id"], sec_metric, as_of),
                )
                if not sreps:
                    sec_missing = True
                else:
                    sreps.sort(key=lambda r: (1 if r["numerator"] is not None else 0, r["reported_on"], r["report_id"]))
                    best_s = sreps[-1]
                    sec_reps.append(best_s)
                    if best_s["numerator"] is None or best_s["denominator"] is None:
                        sec_pending = True
                    else:
                        tot_num += int(best_s["numerator"])
                        tot_den += int(best_s["denominator"])

            if sec_missing and not sec_reps:
                s_val = None
                meets = None
            elif (
                sec_pending
                and cons["fixed_total"]
                and cons["fixed_unres"] is not None
                and cons["fixed_adj_events"] is not None
                and cons["require_worst_case"]
                and any(r.get("denominator") == cons["fixed_total"] for r in sec_reps)
            ):
                worst_pct = round(((cons["fixed_adj_events"] + cons["fixed_unres"]) / cons["fixed_total"]) * 100.0, 2)
                s_val = worst_pct
                meets = _check_op(worst_pct, sec_op, sec_limit)
            elif sec_pending or tot_den == 0:
                s_val = None
                meets = None
            else:
                if (
                    cons["fixed_total"]
                    and cons["fixed_unres"] is not None
                    and cons["require_worst_case"]
                    and tot_den == cons["fixed_adj"]
                ):
                    worst_pct = round(((tot_num + cons["fixed_unres"]) / cons["fixed_total"]) * 100.0, 2)
                    s_val = worst_pct
                    meets = _check_op(worst_pct, sec_op, sec_limit)
                else:
                    raw_pct = (tot_num / tot_den) * 100.0
                    s_val = 0.0 if tot_num == 0 else round(raw_pct, 2)
                    meets = _check_op(raw_pct, sec_op, sec_limit)

            # Active ad_limits caps (already queried above)
            cap_parts = []
            if sc["max_spend_usd"] is not None:
                cap_parts.append(float(sc["max_spend_usd"]))
            if ad_lim and ad_lim["max_spend_usd"] is not None:
                cap_parts.append(float(ad_lim["max_spend_usd"]))
            if ad_lim and ad_lim["remaining_capacity"] is not None:
                rc = ad_lim["remaining_capacity"]
                if rc == 0:
                    cap_parts.append(0.0)
                elif p_val and objective == "cost_per_outcome" and p_val > 0 and q_out:
                    cap_parts.append(float(math.floor(rc * (total_spend / q_out))))

            eff_cap = float(math.floor(min(cap_parts))) if cap_parts else None
            result[(ad_id, sid)] = {
                "eligible": eligible,
                "scope_max_spend_usd": sc["max_spend_usd"],
                "effective_cap_usd": eff_cap,
                "primary_value": p_val,
                "primary_status": p_status,
                "secondary_value": s_val,
                "meets_limit": meets,
            }

    return result


def _fmt_usd(val: float) -> str:
    return str(int(val)) if float(val).is_integer() else f"{val:.2f}"


def _build_case_diagnostics(req_row: dict[str, str], out_row: dict[str, str]) -> str:
    try:
        allocs = json.loads(out_row["allocations_json"])
        unalloc = float(out_row["unallocated_budget_usd"])
        dec_metrics = json.loads(out_row["decision_metrics_json"])
        comparisons = json.loads(out_row["comparisons_json"])
        evidence_refs = json.loads(out_row["evidence_refs_json"])
        alloc_sum = sum(float(a["allocation_usd"]) for a in allocs)
        as_of = req_row["as_of"].strip()
        return (
            f"Evidence: {len(evidence_refs)} valid refs <= {as_of}; "
            f"Reasoning: {len(dec_metrics)} metrics & {len(comparisons)} comparisons verified; "
            f"Decision: ${_fmt_usd(alloc_sum)} allocated, ${_fmt_usd(unalloc)} unallocated."
        )
    except Exception:
        return ""


def evaluate_case(
    db: IndependentDB, req_row: dict[str, str], out_row: dict[str, str]
) -> tuple[str, list[str]]:
    """Independently audit one scored case across Evidence, Reasoning, and Decision."""
    case_id = req_row["case_id"].strip()
    campaign_id = req_row["campaign_id"].strip()
    as_of = req_row["as_of"].strip()
    budget_usd = float(req_row["budget_usd"])
    objective = req_row["objective"].strip()
    cons = _parse_constraints_independently(req_row)
    failures: list[str] = []

    try:
        allocs = json.loads(out_row["allocations_json"])
        unalloc = float(out_row["unallocated_budget_usd"])
        dec_metrics = json.loads(out_row["decision_metrics_json"])
        creative_recs = json.loads(out_row["creative_recommendations_json"])
        comparisons = json.loads(out_row["comparisons_json"])
        evidence_refs = json.loads(out_row["evidence_refs_json"])
    except Exception as exc:
        return "FAIL", [f"Invalid JSON in output.csv: {exc}"]

    trace_path = TRACES_DIR / f"{case_id}.json"
    if not trace_path.exists():
        failures.append(f"Missing trace file {trace_path.name}")

    # 1. Evidence & Qualitative Checks
    for ref in evidence_refs:
        sid = ref.get("source_id", "")
        if not db.is_valid_source_id(sid, case_id, campaign_id, as_of):
            failures.append(f"Evidence source_id {sid!r} missing or post-cutoff")

    for cr in creative_recs:
        sid = cr.get("source_id")
        if sid and not db.is_valid_source_id(sid, case_id, campaign_id, as_of):
            failures.append(f"Creative rec source_id {sid!r} invalid/post-cutoff")
        cr_text = json.dumps(cr).lower()
        for bp in BOILERPLATE_PHRASES:
            if bp in cr_text:
                failures.append(f"Generic boilerplate in creative_rec: {bp!r}")

    for comp in comparisons:
        comp_text = json.dumps(comp).lower()
        for bp in BOILERPLATE_PHRASES:
            if bp in comp_text:
                failures.append(f"Generic boilerplate in comparison: {bp!r}")
        if comp.get("status") == "proposed" and cons["test_arm_cost"] is not None:
            est_cost = round(2.0 * cons["test_arm_cost"] + cons["test_setup_fee"], 2)
            exp_cost = int(est_cost) if est_cost.is_integer() else est_cost
            if comp.get("estimated_cost_usd") != exp_cost:
                failures.append(f"Proposed test cost mismatch: {comp.get('estimated_cost_usd')} vs {exp_cost}")
            if comp.get("fits_budget") != (unalloc >= est_cost - 1e-9):
                failures.append("Proposed test fits_budget mismatch")

    # 2. Independent Metric Recomputation
    cand_map = _recompute_candidates_independently(db, req_row, cons)
    for dm in dec_metrics:
        key = (dm["ad_variant_id"], dm["scope"]["scope_id"])
        exp = cand_map.get(key)
        if not exp:
            failures.append(f"Unexpected decision_metric for {key}")
            continue
        if dm["primary"]["value"] != exp["primary_value"] or dm["primary"]["status"] != exp["primary_status"]:
            failures.append(
                f"Primary metric mismatch for {key}: {dm['primary']} vs {exp['primary_value']}/{exp['primary_status']}"
            )
        if dm["secondary"]["value"] != exp["secondary_value"] or dm["secondary"]["meets_limit"] != exp["meets_limit"]:
            failures.append(
                f"Secondary metric mismatch for {key}: {dm['secondary']} vs {exp['secondary_value']}/{exp['meets_limit']}"
            )

    # 3. Decision Checks: budget conservation, eligibility, caps, shared caps, secondary limit
    alloc_sum = sum(float(a["allocation_usd"]) for a in allocs)
    if not math.isclose(alloc_sum + unalloc, budget_usd, abs_tol=1e-6):
        failures.append(f"Budget mismatch: {alloc_sum} + {unalloc} != {budget_usd}")

    scope_totals: dict[str, float] = defaultdict(float)
    ad_totals: dict[str, float] = defaultdict(float)
    for a in allocs:
        ad_id = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        amt = float(a["allocation_usd"])
        scope_totals[sid] += amt
        ad_totals[ad_id] += amt

        cand = cand_map.get((ad_id, sid))
        if not cand:
            failures.append(f"Funded unknown/invalid pair {(ad_id, sid)}")
            continue
        if not cand["eligible"]:
            failures.append(f"Funded ineligible scope {sid}")
        ad_row = db.query_one("ads", "SELECT ad_source FROM ads WHERE ad_id = ?", (ad_id,))
        if not ad_row or ad_row["ad_source"] != "campaign":
            failures.append(f"Funded non-campaign/peer ad {ad_id}")
        if cand["meets_limit"] is not True:
            failures.append(f"Funded placement failing/pending secondary limit: {(ad_id, sid)}")
        if objective == "net_value" and (cand["primary_value"] is None or cand["primary_value"] <= 0):
            failures.append(f"Funded non-positive net_value placement {(ad_id, sid)}")
        if cand["effective_cap_usd"] is not None and amt > cand["effective_cap_usd"] + 1e-6:
            failures.append(f"Allocation ${amt} exceeds effective cap ${cand['effective_cap_usd']} for {(ad_id, sid)}")

    for sid, tot in scope_totals.items():
        sc = db.query_one("scopes", "SELECT max_spend_usd FROM case_scopes WHERE scope_id = ?", (sid,))
        if sc and sc["max_spend_usd"] is not None and tot > float(sc["max_spend_usd"]) + 1e-6:
            failures.append(f"Scope {sid} total ${tot} exceeds max_spend_usd ${sc['max_spend_usd']}")

    for ad_set, shared_cap in cons["shared_caps"]:
        shared_tot = sum(ad_totals.get(aid, 0.0) for aid in ad_set)
        if shared_tot > shared_cap + 1e-6:
            failures.append(f"Shared cap {sorted(ad_set)} total ${shared_tot} exceeds ${shared_cap}")

    verdict = "PASS" if not failures else "FAIL"
    return verdict, failures


def run_evaluation(
    requests_csv: Path = DEFAULT_REQUESTS_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    report_path: Path = EVALUATION_MD_PATH,
) -> tuple[int, int]:
    db = IndependentDB(DATASET_DIR)
    try:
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
            verdict, reasons = evaluate_case(db, r, outs[cid])
            diag = _build_case_diagnostics(r, outs[cid])
            if verdict == "PASS":
                pass_cnt += 1
                note = diag or "All Evidence, Reasoning, and Decision checks passed."
            else:
                fail_cnt += 1
                note = "; ".join(reasons) + (f" ({diag})" if diag else "")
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
        report_path.write_text("\n".join(md), encoding="utf-8", newline="\n")
        print(f"Evaluation complete: PASS={pass_cnt}, FAIL={fail_cnt} -> {report_path}")
        return pass_cnt, fail_cnt
    finally:
        db.close()


if __name__ == "__main__":
    run_evaluation()
