"""The dashboard's payload, which nothing used to test.

The eight cases are chosen by predicates over a live batch, not hand-picked. A
config change that made one predicate unsatisfiable would silently drop a case
and the dashboard would ship with a hole in it -- no error, no failing test. The
selectors are the thing under test here, not the rendering.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import export_dashboard_data as exporter   # noqa: E402

from src import config                     # noqa: E402


class DashboardPayloadTests(unittest.TestCase):
    """A full 2,000-event three-arm batch runs in well under a second, so the
    payload is built once for the whole class rather than mocked."""

    @classmethod
    def setUpClass(cls):
        # The robustness sweep runs 80 full batches; excluded here so the
        # suite stays fast. Covered directly in RobustnessSweepTests.
        cls.payload = exporter.build_payload(robustness=False)
        cls.cases = cls.payload["cases"]

    # ----------------------------------------------------------- selectors --
    def test_every_case_selector_still_finds_a_case(self):
        self.assertEqual(len(self.cases), exporter.EXPECTED_CASES)

    def test_the_landing_case_is_first(self):
        self.assertEqual(self.cases[0]["event_id"], exporter.LANDING_CASE)

    def test_cases_are_distinct(self):
        ids = [c["event_id"] for c in self.cases]
        self.assertEqual(len(set(ids)), len(ids))

    def test_every_case_is_labelled_and_annotated(self):
        for c in self.cases:
            self.assertTrue(c["label"], f"{c['event_id']} has no label")
            self.assertTrue(c["note"], f"{c['event_id']} has no note")
            self.assertNotEqual(c["label"], "Case", "fallback label leaked through")

    # ------------------------------------------------------------- shape ----
    def test_every_case_carries_all_three_arms(self):
        for c in self.cases:
            self.assertEqual(set(c["arms"]), {"control", "baseline", "agent"})

    def test_every_case_carries_a_normalised_posterior(self):
        for c in self.cases:
            posterior = c["posterior"]
            self.assertTrue(posterior, f"{c['event_id']} has an empty posterior")
            self.assertAlmostEqual(sum(posterior.values()), 1.0, places=3)

    def test_the_race_track_can_be_drawn_for_every_case(self):
        """The renderer positions markers as day/horizon, so any day outside the
        horizon would draw off the end of the track."""
        for c in self.cases:
            if c["cure_day"] is not None:
                self.assertLessEqual(c["cure_day"], config.HORIZON_DAYS)
            for arm, a in c["arms"].items():
                for t in a["touches"]:
                    self.assertLessEqual(t["day"], config.HORIZON_DAYS)
                if a["recovery_day"] is not None:
                    self.assertLessEqual(a["recovery_day"], config.HORIZON_DAYS)

    # ------------------------------------------------------- the top half ---
    def test_the_summary_carries_every_metric_the_ledger_table_reads(self):
        needed = [
            "recovered_amount", "incremental_amount", "recovery_rate", "touches",
            "contacts", "contacts_per_recovery", "no_touch_rate", "productive_spend",
            "wasted_spend_self_cure", "wasted_spend_no_recovery",
            "touched_self_cure_rate", "median_days_to_recovery", "accelerated_count",
            "compliance_violations", "constraint_blocks", "human_review_rate",
            "net_incremental",
        ]
        for arm in ("control", "baseline", "agent"):
            for key in needed:
                self.assertIn(key, self.payload["summary"][arm],
                              f"{arm} summary is missing {key}")

    def test_the_timing_chart_has_a_row_per_cause(self):
        self.assertEqual(set(self.payload["timing"]), set(config.TRUE_ROOT_CAUSES))
        for cause, t in self.payload["timing"].items():
            self.assertGreater(t["n"], 0, f"no {cause} cases to chart")
            # The renderer reads these six buckets by name.
            self.assertTrue(set(t["hist"]) <= {"0", "3", "6", "9", "12", "none"})

    def test_meta_matches_the_batch_it_was_built_from(self):
        meta = self.payload["meta"]
        self.assertEqual(meta["horizon"], config.HORIZON_DAYS)
        self.assertEqual(meta["cadence"], config.DECISION_CADENCE_DAYS)
        self.assertEqual(meta["n"], exporter.N)
        self.assertEqual(meta["seed"], exporter.SEED)

    # ------------------------------------------------------ landing case ----
    def test_the_landing_case_still_waits_then_acts(self):
        """The case the dashboard opens on, and the behaviour its note claims:
        the agent declines three times, then acts once on day 9."""
        c = self.cases[0]
        agent = c["arms"]["agent"]
        self.assertEqual([t["day"] for t in agent["touches"]], [9])
        self.assertEqual(agent["touches"][0]["action"], "retry_scheduled")
        self.assertEqual(len(c["arms"]["baseline"]["touches"]), 4)
        self.assertEqual(c["cure_day"], 12)

    def test_the_landing_case_shows_waiting_ranked_second(self):
        """The note points the reader at the option value of waiting sitting
        just below the chosen action -- so it has to actually be there."""
        ranked = self.cases[0]["arms"]["agent"]["touches"][0]["candidates"]
        self.assertGreaterEqual(len(ranked), 2)
        self.assertEqual(ranked[1]["action"], "no_action")


if __name__ == "__main__":
    unittest.main()
