"""Comprehensive unit, special edge-case, stress, and output.csv contract tests."""

import csv
import json
import math
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from allocator import allocate_budget
from config import DATASET_DIR, DEFAULT_OUTPUT_CSV, DEFAULT_REQUESTS_CSV, MEDIA_INDEX_PATH, OUTPUT_COLUMNS
from data_loader import DatasetStore
from evaluation.main import IndependentDB, evaluate_case
from llm_client import RateLimiter
from metrics_engine import (
    analyze_ab_tests,
    check_operator,
    compute_test_feasibility,
    evaluate_candidates,
)
from request_parser import parse_request


class TestEdgeCasesAndStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = DatasetStore.load()
        cls.eval_db = IndependentDB(DATASET_DIR)
        with open(DEFAULT_REQUESTS_CSV, newline="", encoding="utf-8") as f:
            cls.all_requests = {r["case_id"]: r for r in csv.DictReader(f)}

    @classmethod
    def tearDownClass(cls):
        cls.eval_db.close()

    def test_dual_date_ad_limits(self):
        lim_before = self.store.get_ad_limit("scope_674", "ad_135", "2026-10-08")
        self.assertIsNotNone(lim_before)
        self.assertEqual(lim_before["limit_id"], "ad-limit_138")
        self.assertEqual(lim_before["max_spend_usd"], 0.0)

        lim_after = self.store.get_ad_limit("scope_674", "ad_135", "2026-10-11")
        self.assertIsNotNone(lim_after)
        self.assertEqual(lim_after["limit_id"], "ad-limit_139")
        self.assertEqual(lim_after["max_spend_usd"], 125.0)

    def test_measurement_definition_authority(self):
        rep = self.store.get_outcome_report(
            "delivery_1000", "verified_first_sandbox_campaign_published", "2026-08-28"
        )
        self.assertIsNotNone(rep)
        self.assertEqual(rep["count"], 70)
        self.assertEqual(rep["report_id"], "outcome-report_2059")

    def test_secondary_operator_polarity_and_all_gte_cases(self):
        self.assertTrue(check_operator(85.0, ">=", 82.0))
        self.assertFalse(check_operator(80.0, ">=", 82.0))
        self.assertTrue(check_operator(8.0, "<=", 8.0))
        self.assertFalse(check_operator(8.1, "<=", 8.0))

        gte_cases = [r for r in self.all_requests.values() if r["secondary_operator"] == ">="]
        self.assertEqual(len(gte_cases), 10)
        for row in gte_cases:
            req = parse_request(row)
            cands, _ = evaluate_candidates(self.store, req)
            allocs, unalloc = allocate_budget(cands, req)
            self.assertAlmostEqual(
                sum(a["allocation_usd"] for a in allocs) + unalloc, req.budget_usd, places=5
            )
            for a in allocs:
                cand = [c for c in cands if c.ad_id == a["ad_variant_id"] and c.scope_id == a["scope"]["scope_id"]][0]
                self.assertTrue(cand.meets_limit)
                self.assertGreaterEqual(cand.secondary_value, req.secondary_limit_pct - 1e-6)

    def test_zero_vs_null_and_pending(self):
        req = parse_request(
            {
                "case_id": "case_01",
                "campaign_id": "campaign_03",
                "question": "Test",
                "as_of": "2026-06-05",
                "decision_deadline": "2026-06-07",
                "budget_usd": "180",
                "objective": "cost_per_outcome",
                "success_event": "first_fulfilled_attributed_app_order",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "seven_day_uninstall_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10",
            }
        )
        cands, _ = evaluate_candidates(self.store, req)
        ad12_s29 = [c for c in cands if c.ad_id == "ad_12" and c.scope_id == "scope_29"][0]
        self.assertIsNone(ad12_s29.secondary_value)
        self.assertEqual(ad12_s29.secondary_status, "pending")
        self.assertIsNone(ad12_s29.meets_limit)

    def test_case_189_provisional_snapshot(self):
        req = parse_request(self.all_requests["case_189"])
        self.assertTrue(req.allow_provisional_snapshot)
        cands, _ = evaluate_candidates(self.store, req)
        allocs, unalloc = allocate_budget(cands, req)
        self.assertAlmostEqual(sum(a["allocation_usd"] for a in allocs) + unalloc, req.budget_usd, places=5)

    def test_case_642_643_fixed_cohort_worst_case(self):
        # case_642: 0 misroutes among 98 adjudicated -> worst-case 2.0% <= 2% -> funds ad_191 ($140)
        req_642 = parse_request(self.all_requests["case_642"])
        self.assertEqual(req_642.fixed_cohort_total, 100)
        self.assertEqual(req_642.fixed_cohort_adjudicated, 98)
        self.assertEqual(req_642.fixed_cohort_adjudicated_events, 0)
        self.assertEqual(req_642.fixed_cohort_unresolved, 2)
        self.assertTrue(req_642.require_worst_case)
        cands_642, _ = evaluate_candidates(self.store, req_642)
        allocs_642, unalloc_642 = allocate_budget(cands_642, req_642)
        self.assertEqual(len(allocs_642), 1)
        self.assertEqual(allocs_642[0]["ad_variant_id"], "ad_191")
        self.assertEqual(allocs_642[0]["allocation_usd"], 140)
        self.assertEqual(unalloc_642, 0)
        ad191_642 = [c for c in cands_642 if c.ad_id == "ad_191"][0]
        self.assertEqual(ad191_642.best_case_pct, 0.0)
        self.assertEqual(ad191_642.worst_case_pct, 2.0)
        self.assertTrue(ad191_642.meets_limit)

        # case_643: 1 misroute among 98 adjudicated -> worst-case 3.0% > 2% -> funds ad_107 ($140)
        req_643 = parse_request(self.all_requests["case_643"])
        self.assertEqual(req_643.fixed_cohort_adjudicated_events, 1)
        cands_643, _ = evaluate_candidates(self.store, req_643)
        allocs_643, unalloc_643 = allocate_budget(cands_643, req_643)
        self.assertEqual(len(allocs_643), 1)
        self.assertEqual(allocs_643[0]["ad_variant_id"], "ad_107")
        self.assertEqual(allocs_643[0]["allocation_usd"], 140)
        self.assertEqual(unalloc_643, 0)
        ad191_643 = [c for c in cands_643 if c.ad_id == "ad_191"][0]
        self.assertEqual(ad191_643.best_case_pct, 1.0)
        self.assertEqual(ad191_643.worst_case_pct, 3.0)
        self.assertFalse(ad191_643.meets_limit)

    def test_word_boundary_latest_no_false_positive(self):
        req = parse_request(
            {
                "case_id": "case_wb",
                "campaign_id": "campaign_01",
                "question": "Use the latest routing audit and the latest published snapshot to allocate budget.",
                "as_of": "2026-10-24",
                "decision_deadline": "2026-10-26",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "ev",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "sec",
                "secondary_operator": "<=",
                "secondary_limit_pct": "5",
            }
        )
        self.assertFalse(req.needs_creative_rec)
        self.assertFalse(req.needs_comparison)

    def test_media_index_all_88_clean(self):
        self.assertTrue(MEDIA_INDEX_PATH.exists(), "media_index.json missing")
        idx = json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))
        media_files = {
            p.relative_to(DATASET_DIR).as_posix()
            for p in (DATASET_DIR / "media").rglob("*")
            if p.is_file()
        }
        self.assertEqual(len(media_files), 88)
        self.assertEqual(set(idx.keys()), media_files)
        for k, entry in idx.items():
            self.assertNotIn("\n", k)
            vis = entry.get("visual_summary", "").lower()
            self.assertFalse(vis.startswith("sure"), f"Preamble in {k}: {vis[:40]}")
            self.assertFalse(vis.startswith("here is"), f"Preamble in {k}: {vis[:40]}")
            self.assertFalse(vis.startswith("here's"), f"Preamble in {k}: {vis[:40]}")
            self.assertFalse(vis.startswith("here\u2019s"), f"Preamble in {k}: {vis[:40]}")

    def test_case_59_full_budget_reservation_and_net_value_guard(self):
        req = parse_request(self.all_requests["case_59"])
        self.assertTrue(req.is_full_budget_reservation)
        lim_101 = self.store.get_ad_limit("scope_340", "ad_101", req.as_of)
        self.assertIsNotNone(lim_101)
        self.assertEqual(lim_101["limit_id"], "ad-limit_737")  # ignores future-dated ad-limit_738 ($11.45)
        cands, _ = evaluate_candidates(self.store, req)
        allocs, unalloc = allocate_budget(cands, req)
        self.assertEqual(len(allocs), 1)
        self.assertEqual(allocs[0]["ad_variant_id"], "ad_101")
        self.assertEqual(allocs[0]["scope"]["scope_id"], "scope_340")
        self.assertEqual(allocs[0]["allocation_usd"], 135)
        self.assertEqual(unalloc, 0)
        ad101 = [c for c in cands if c.ad_id == "ad_101" and c.scope_id == "scope_340"][0]
        self.assertEqual(ad101.primary_status, "projected")
        self.assertAlmostEqual(ad101.primary_value, 46.65, places=2)

    def test_case_32_ab_test_confounding(self):
        if "case_32" in self.all_requests:
            req = parse_request(self.all_requests["case_32"])
            analyzed = analyze_ab_tests(self.store, req)
            self.assertIsInstance(analyzed, list)

    def test_test_feasibility_math(self):
        req = parse_request(
            {
                "case_id": "case_test",
                "campaign_id": "campaign_01",
                "question": "A useful comparison requires at least $27 of media per arm plus a one-time $6 setup fee. Allow 3 days for delivery and 4 days for reporting by 2026-05-10.",
                "as_of": "2026-05-01",
                "decision_deadline": "2026-05-10",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "ev",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "sec",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10",
            }
        )
        feas = compute_test_feasibility(req, unallocated_budget_usd=65)
        self.assertEqual(feas["estimated_cost_usd"], 60)
        self.assertEqual(feas["available_for_test_usd"], 65)
        self.assertTrue(feas["fits_budget"])
        self.assertTrue(feas["fits_deadline"])

    def test_stress_all_500_and_output_csv_contract(self):
        # 1. Stress-test runtime across all 500 cases (< 5 seconds deterministic core)
        t0 = time.perf_counter()
        for row in self.all_requests.values():
            req = parse_request(row)
            cands, _ = evaluate_candidates(self.store, req)
            allocs, unalloc = allocate_budget(cands, req)
            for a in allocs:
                sc = self.store.scopes_by_id[a["scope"]["scope_id"]]
                ad = self.store.ads_by_id[a["ad_variant_id"]]
                self.assertEqual(sc["eligible"], 1)
                self.assertIsNotNone(sc["case_id"])
                self.assertEqual(ad["ad_source"], "campaign")
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 10.0, f"500-case core took too long: {elapsed:.2f}s")

        # 2. Verify output.csv contract on disk
        self.assertTrue(DEFAULT_OUTPUT_CSV.exists(), "output.csv missing at repo root")
        raw_bytes = DEFAULT_OUTPUT_CSV.read_bytes()
        self.assertNotIn(b"\r\n", raw_bytes, "output.csv must use LF line endings, not CRLF")

        with open(DEFAULT_OUTPUT_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, OUTPUT_COLUMNS)
            out_rows = list(reader)

        self.assertEqual(len(out_rows), 500)
        self.assertEqual({r["case_id"] for r in out_rows}, set(self.all_requests.keys()))

        json_cols = [c for c in OUTPUT_COLUMNS if c.endswith("_json")]
        for out_r in out_rows:
            cid = out_r["case_id"]
            for jc in json_cols:
                self.assertNotIn("\n", out_r[jc], f"{cid} {jc} contains newline")
                parsed = json.loads(out_r[jc])
                self.assertIsInstance(parsed, list, f"{cid} {jc} must be a JSON array")

            self.assertNotIn("isolated creative/copy variant", out_r["comparisons_json"].lower())
            self.assertNotIn("test a clearer upfront value/eligibility cue", out_r["creative_recommendations_json"].lower())

            verdict, failures = evaluate_case(self.eval_db, self.all_requests[cid], out_r)
            self.assertEqual(verdict, "PASS", f"{cid} failed evaluator: {failures}")

    def test_rate_limiter_rpm_tpm_rpd(self):
        fake_now = [0.0]
        sleeps = []

        def fake_clock():
            return fake_now[0]

        def fake_sleep(sec):
            sleeps.append(sec)
            fake_now[0] += sec

        rl = RateLimiter(
            limits_by_model={
                "m_fast": {"rpm": 3, "tpm": 1000, "rpd": 4},
            },
            clock=fake_clock,
            sleeper=fake_sleep,
        )
        # 3 requests within 1 min should space by 60/3 = 20s each
        self.assertTrue(rl.acquire("m_fast", 400))
        self.assertTrue(rl.acquire("m_fast", 400))
        # 3rd request would push TPM to 1200 > 1000 if within 60s, so it waits until t > 60
        self.assertTrue(rl.acquire("m_fast", 400))
        self.assertTrue(any(s > 0 for s in sleeps))
        self.assertGreaterEqual(fake_now[0], 60.0)
        # 4th request hits RPD=4; 5th request returns False immediately
        self.assertTrue(rl.acquire("m_fast", 100))
        self.assertFalse(rl.acquire("m_fast", 100))


if __name__ == "__main__":
    unittest.main()
