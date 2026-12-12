"""Deterministic SQLite and campaign brief loader with strict as_of cutoff enforcement."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import DATASET_DIR


AUTHORITATIVE_PHRASES = (
    "final unique qualifying outcomes",
    "signed review replacing",
    "signed seven-day reconciliation",
    "signed return reconciliation",
    "reconciled unique qualifying",
    "final attributed outcome",
)

NON_AUTHORITATIVE_PHRASES = (
    "dashboard placeholder",
    "provisional",
    "incomplete day",
    "only the first six hours",
    "partial export",
    "migration reconciliation pending",
    "operational dashboard export",
)


def _is_authoritative(defn: str | None) -> int:
    """Rank measurement_definition authority: 2=authoritative, 1=neutral, 0=placeholder/partial."""
    if not defn:
        return 1
    low = defn.lower()
    if any(p in low for p in AUTHORITATIVE_PHRASES):
        return 2
    if any(p in low for p in NON_AUTHORITATIVE_PHRASES):
        return 0
    return 1


def is_partial_window_definition(defn: str | None) -> bool:
    """Return True if measurement_definition explicitly indicates a partial/incomplete window."""
    if not defn:
        return False
    low = defn.lower()
    return any(
        p in low
        for p in (
            "partial export",
            "incomplete day",
            "only the first six hours",
            "final day is a partial",
        )
    )


@dataclass
class DatasetStore:
    """In-memory indexed store of all 8 SQLite databases and campaign briefs."""

    briefs: dict[str, str] = field(default_factory=dict)
    ads_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    ads_by_campaign: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    scopes_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    scopes_by_case: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    deliveries_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    deliveries_by_scope: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    outcomes_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    secondary_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    ad_limits_by_key: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    ab_tests_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    ab_tests_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    video_segments_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))

    @classmethod
    def load(cls, dataset_dir: Path = DATASET_DIR) -> "DatasetStore":
        store = cls()
        store._load_briefs(dataset_dir / "campaign_briefs")
        store._load_ads(dataset_dir / "ads.sqlite")
        store._load_scopes(dataset_dir / "case_scopes.sqlite")
        store._load_deliveries(dataset_dir / "delivery_report.sqlite")
        store._load_outcomes(dataset_dir / "outcome_reports.sqlite")
        store._load_secondary(dataset_dir / "secondary_reports.sqlite")
        store._load_ad_limits(dataset_dir / "ad_limits.sqlite")
        store._load_ab_tests(dataset_dir / "ab_tests.sqlite")
        store._load_video_segments(dataset_dir / "video_segment_metrics.sqlite")
        return store

    @staticmethod
    def _fetch_dicts(db_path: Path, query: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(query).fetchall()]
        finally:
            conn.close()

    def _load_briefs(self, briefs_dir: Path) -> None:
        if not briefs_dir.exists():
            return
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if "Campaign ID" in line and "`" in line:
                    cid = line.split("`")[1].strip()
                    self.briefs[cid] = text
                    break

    def _load_ads(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM ads"):
            self.ads_by_id[row["ad_id"]] = row
            self.ads_by_campaign[row["campaign_id"]].append(row)

    def _load_scopes(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM case_scopes"):
            self.scopes_by_id[row["scope_id"]] = row
            if row["case_id"] is not None:
                self.scopes_by_case[row["case_id"]].append(row)

    def _load_deliveries(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM delivery_report"):
            self.deliveries_by_id[row["delivery_id"]] = row
            self.deliveries_by_scope[row["scope_id"]].append(row)

    def _load_outcomes(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM outcome_reports"):
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

    def _load_secondary(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM secondary_reports"):
            self.secondary_by_delivery[row["delivery_id"]].append(row)

    def _load_ad_limits(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM ad_limits"):
            self.ad_limits_by_key[(row["scope_id"], row["ad_id"])].append(row)

    def _load_ab_tests(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM ab_tests"):
            self.ab_tests_by_id[row["comparison_id"]].append(row)
            self.ab_tests_by_delivery[row["delivery_id"]].append(row)

    def _load_video_segments(self, db_path: Path) -> None:
        for row in self._fetch_dicts(db_path, "SELECT * FROM video_segment_metrics"):
            self.video_segments_by_delivery[row["delivery_id"]].append(row)

    def get_outcome_report(
        self,
        delivery_id: str,
        event: str,
        as_of: str,
        allow_provisional_snapshot: bool = False,
    ) -> dict[str, Any] | None:
        """Return the best outcome report for (delivery_id, event) visible on or before as_of."""
        candidates = [
            r
            for r in self.outcomes_by_delivery.get(delivery_id, [])
            if r["event"] == event and r["reported_on"] <= as_of
        ]
        if not candidates:
            return None

        def sort_key(r: dict[str, Any]) -> tuple[int, int, str, str]:
            auth = _is_authoritative(r.get("measurement_definition"))
            if allow_provisional_snapshot:
                # Prefer latest published snapshot even if provisional, unless authoritative exists on same/later date
                return (1 if r["count"] is not None else 0, 0, r["reported_on"], r["report_id"])
            has_val = 1 if r["count"] is not None else 0
            return (auth, has_val, r["reported_on"], r["report_id"])

        return max(candidates, key=sort_key)

    def get_secondary_report(
        self,
        delivery_id: str,
        metric: str,
        as_of: str,
    ) -> dict[str, Any] | None:
        """Return the latest secondary report for (delivery_id, metric) visible on or before as_of."""
        candidates = [
            r
            for r in self.secondary_by_delivery.get(delivery_id, [])
            if r["metric"] == metric and r["reported_on"] <= as_of
        ]
        if not candidates:
            return None

        def sort_key(r: dict[str, Any]) -> tuple[int, str, str]:
            has_val = 1 if r["numerator"] is not None else 0
            return (has_val, r["reported_on"], r["report_id"])

        return max(candidates, key=sort_key)

    def get_ad_limit(self, scope_id: str, ad_id: str, as_of: str) -> dict[str, Any] | None:
        """Return latest active ad_limit where BOTH reported_on <= as_of AND effective_on <= as_of."""
        candidates = [
            r
            for r in self.ad_limits_by_key.get((scope_id, ad_id), [])
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))

    def get_ab_tests_for_case(self, case_id: str, as_of: str) -> list[dict[str, Any]]:
        """Return distinct ab_test groups linked to any delivery in this case_id with reported_on <= as_of."""
        scope_ids = {s["scope_id"] for s in self.scopes_by_case.get(case_id, [])}
        comp_ids: set[str] = set()
        for sid in scope_ids:
            for d in self.deliveries_by_scope.get(sid, []):
                for ab in self.ab_tests_by_delivery.get(d["delivery_id"], []):
                    if ab["reported_on"] <= as_of:
                        comp_ids.add(ab["comparison_id"])
        results = []
        for cid in sorted(comp_ids):
            rows = [r for r in self.ab_tests_by_id[cid] if r["reported_on"] <= as_of]
            if rows:
                results.append({"comparison_id": cid, "rows": rows})
        return results

    def get_video_segments(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        """Return video segment metrics for delivery_id with reported_on <= as_of."""
        segs = [
            r
            for r in self.video_segments_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        return sorted(segs, key=lambda r: (r["segment_start_ms"], r["segment_end_ms"]))
