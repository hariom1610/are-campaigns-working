"""Deterministic request & constraint parser for marketing_requests.csv rows."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    # Parsed overrides & flags
    per_ad_contribution_usd: dict[str, float] = field(default_factory=dict)
    shared_ad_caps: list[tuple[list[str], float]] = field(default_factory=list)
    allow_provisional_snapshot: bool = False
    fixed_cohort_total: int | None = None
    fixed_cohort_adjudicated: int | None = None
    fixed_cohort_adjudicated_events: int | None = None
    fixed_cohort_unresolved: int | None = None
    require_worst_case: bool = False
    is_full_budget_reservation: bool = False
    test_arm_cost_usd: float | None = None
    test_setup_fee_usd: float = 0.0
    test_delivery_days: int | None = None
    test_reporting_days: int | None = None
    test_target_date: str | None = None
    explicit_delivery_ids: list[str] = field(default_factory=list)
    explicit_ad_ids: list[str] = field(default_factory=list)
    needs_creative_rec: bool = False
    needs_comparison: bool = False
    needs_timestamp: bool = False
    needs_peer_check: bool = False


def _parse_month_day(text: str, as_of: str) -> str | None:
    """Parse 'Jun 8' / 'October 25' into YYYY-MM-DD relative to as_of."""
    from datetime import datetime

    year = int(as_of[:4])
    for fmt in ("%Y %B %d", "%Y %b %d"):
        try:
            candidate = datetime.strptime(f"{year} {text.strip().title()}", fmt)
            as_of_dt = datetime.strptime(as_of, "%Y-%m-%d")
            if (as_of_dt - candidate).days > 180:
                candidate = candidate.replace(year=year + 1)
            return candidate.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _to_float(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def parse_request(row: dict[str, Any]) -> ParsedRequest:
    """Parse a CSV row from marketing_requests.csv into structured constraints."""
    q = row["question"] or ""
    q_low = q.lower()
    as_of = row["as_of"].strip()

    req = ParsedRequest(
        case_id=row["case_id"].strip(),
        campaign_id=row["campaign_id"].strip(),
        question=q,
        as_of=as_of,
        decision_deadline=row["decision_deadline"].strip(),
        budget_usd=float(row["budget_usd"]),
        objective=row["objective"].strip(),
        success_event=row["success_event"].strip(),
        outcome_value_usd=_to_float(row.get("outcome_value_usd")),
        incentive_cost_usd=_to_float(row.get("incentive_cost_usd")) or 0.0,
        secondary_metric=row["secondary_metric"].strip(),
        secondary_operator=row["secondary_operator"].strip(),
        secondary_limit_pct=float(row["secondary_limit_pct"]),
    )

    # 1. Per-ad signed contribution terms: "$22 per qualifying unit for ad_09 and $25 for ad_11"
    eff_match = re.search(r"effective on (\d{4}-\d{2}-\d{2})", q_low)
    terms_effective = True
    if eff_match and eff_match.group(1) > as_of:
        terms_effective = False

    if terms_effective:
        for amt_str, ad_id in re.findall(
            r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[a-z\s]+?)?\s*for\s+(ad_\d+)", q_low
        ):
            req.per_ad_contribution_usd[ad_id] = float(amt_str)
        # Also match "ad_09: $22" or "ad_09 at $22"
        for ad_id, amt_str in re.findall(
            r"(ad_\d+)\s*(?::|at|is|=)\s*\$(\d+(?:\.\d+)?)", q_low
        ):
            req.per_ad_contribution_usd.setdefault(ad_id, float(amt_str))

    # 1b. Question-embedded shared caps:
    # "The shared cap covers ad_135 and ad_136 together. The shared cap published and effective on YYYY-MM-DD is $110"
    shared_cover = re.search(r"the shared cap covers\s+(.+?)\s+together", q_low)
    if shared_cover:
        covered_ads = sorted(set(re.findall(r"ad_\d+", shared_cover.group(1))))
        if covered_ads:
            cap_entries = re.findall(
                r"the shared cap published and effective on (\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
                q_low,
            )
            valid_entries = [(d, float(amt)) for d, amt in cap_entries if d <= as_of]
            if valid_entries:
                valid_entries.sort(key=lambda x: x[0])
                req.shared_ad_caps.append((covered_ads, valid_entries[-1][1]))

    # 2. Explicit snapshot rule
    if "latest published snapshot" in q_low and "even if reconciliation is pending" in q_low:
        req.allow_provisional_snapshot = True

    # 3. Fixed partially-adjudicated cohort (e.g. "fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved")
    cohort_match = re.search(r"fixed\s+(\d+)[-\s]\w*\s*cohort", q_low)
    if cohort_match:
        req.fixed_cohort_total = int(cohort_match.group(1))
    adj_match = re.search(r"(\d+)\s+(?:have been\s+)?adjudicated", q_low)
    if adj_match:
        req.fixed_cohort_adjudicated = int(adj_match.group(1))
    adj_ev_match = re.search(r"records\s+(\d+)\s+\w+\s+among\s+the\s+\d+\s+adjudicated", q_low)
    if adj_ev_match:
        req.fixed_cohort_adjudicated_events = int(adj_ev_match.group(1))
    unres_match = re.search(r"(\d+|two|one|three|four|five)\s+(?:are\s+)?unresolved", q_low)
    if unres_match:
        word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        raw_u = unres_match.group(1)
        req.fixed_cohort_unresolved = word_map.get(raw_u, int(raw_u) if raw_u.isdigit() else None)
    if "worst-case" in q_low or "worst case" in q_low:
        req.require_worst_case = True

    # 4. Full-budget reservation alternative
    if "full-budget alternative" in q_low or "reservations are full-budget" in q_low:
        req.is_full_budget_reservation = True

    # 5. Test cost & timing parameters
    arm_match = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?per\s+arm", q_low)
    if arm_match:
        req.test_arm_cost_usd = float(arm_match.group(1))
    fee_match = re.search(r"one-time\s+\$(\d+(?:\.\d+)?)\s*(?:setup\s+)?fee", q_low)
    if fee_match:
        req.test_setup_fee_usd = float(fee_match.group(1))
    del_days = re.search(
        r"(\d+)\s*[-\s]?days?\s+(?:for|of)\s+delivery|(\d+)-day\s+delivery", q_low
    )
    if del_days:
        req.test_delivery_days = int(del_days.group(1) or del_days.group(2))
    rep_days = re.search(
        r"(\d+)\s*[-\s]?days?\s+(?:for|of)\s+(?:reporting|settlement|review)|(\d+)-day\s+(?:reporting|settlement|review)",
        q_low,
    )
    if rep_days:
        req.test_reporting_days = int(rep_days.group(1) or rep_days.group(2))
    target_date = re.search(r"(?:by|before|on|for\s+the)\s+(\d{4}-\d{2}-\d{2})\b", q_low)
    if target_date:
        req.test_target_date = target_date.group(1)
    else:
        md_match = re.search(
            r"(?:by|before|on|for\s+the|is\s+on)\s+(?:the\s+)?((?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2})\b",
            q_low,
        )
        if md_match:
            req.test_target_date = _parse_month_day(md_match.group(1), as_of)

    # 6. Explicit IDs & qualitative asks (strict word-boundary regexes)
    req.explicit_delivery_ids = sorted(set(re.findall(r"\bdelivery_\d+\b", q_low)))
    req.explicit_ad_ids = sorted(set(re.findall(r"\bad_\d+\b", q_low)))
    req.needs_creative_rec = bool(
        re.search(
            r"\b(?:propose|recommend|suggest|draft|write|sketch)\b[^.?!]{0,60}\b(?:creative|opening|timestamp|copy|headline|image|video|sentence|line|hook|edit|test|testable|variant|comparison|follow-up)\b"
            r"|\b(?:specify|design)\s+(?:a|the)?\s*(?:follow-up|controlled\s+test|a/b\s+test|opening\s+edit)\b"
            r"|\b(?:a/b|ab|creative|copy|opening|follow-up|controlled)\s+(?:tests?|experiments?)\b"
            r"|\btest\s+(?:the\s+second\s+variant|slot|later)\b"
            r"|\bcite\s+the\s+specific\s+timestamp\b",
            q_low,
        )
    )
    req.needs_comparison = bool(
        re.search(
            r"\b(?:a/b|ab|controlled|follow-up|creative|copy|opening|two-arm)\s+(?:tests?|experiments?)\b"
            r"|\b(?:propose|recommend|specify|draft|design|sketch)\b[^.?!]{0,60}\b(?:comparison|a/b|ab\s+test|follow-up|test|experiment)\b"
            r"|\btestable\s+sentence\b"
            r"|\btest\s+(?:the\s+second\s+variant|slot|later)\b"
            r"|\b(?:per\s+arm|for\s+each\s+arm)\b"
            r"|\bhow\s+would\s+you\s+(?:test|evaluate)\b",
            q_low,
        )
    )
    req.needs_timestamp = bool(re.search(r"\b(?:timestamp|opening|segment)\b", q_low))
    req.needs_peer_check = bool(re.search(r"\b(?:peers?|competitors?|similar\s+compan(?:y|ies))\b", q_low))

    return req
