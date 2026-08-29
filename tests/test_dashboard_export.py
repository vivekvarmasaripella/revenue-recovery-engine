"""The dashboard's payload, which nothing used to test.

The eight cases are chosen by predicates over a live batch, not hand-picked. A
config change that made one predicate unsatisfiable would silently drop a case
and the dashboard would ship with a hole in it -- no error, no failing test. The
selectors are the thing under test here, not the rendering.
"""

import json
import os
import re
import shutil
import sys
import tempfile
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

    # --------------------------------------------------------- promises ----
    def test_the_promise_panel_has_everything_the_renderer_reads(self):
        promises = self.payload["promises"]
        for key in ("recorded", "kept", "broken", "reescalated", "keep_rate",
                    "break_detection_rate", "followup_cost", "cure_threshold",
                    "grace_days", "by_cause", "due_days"):
            self.assertIn(key, promises)

    def test_the_promise_panel_is_built_from_a_run_that_recorded_some(self):
        """The section hides itself when `recorded` is 0, so an empty payload
        would ship a dashboard silently missing a feature."""
        self.assertGreater(self.payload["promises"]["recorded"], 0)

    def test_promise_counts_are_internally_consistent(self):
        p = self.payload["promises"]
        self.assertEqual(p["kept"] + p["broken"], p["recorded"])
        self.assertLessEqual(p["reescalated"], p["broken"])
        self.assertEqual(sum(c["n"] for c in p["by_cause"].values()), p["recorded"])
        self.assertEqual(sum(c["kept"] for c in p["by_cause"].values()), p["kept"])

    def test_the_promise_run_does_not_move_the_headline(self):
        """It is deliberately a separate batch: folding follow-up spend into the
        main run would make the dashboard's headline incomparable with the
        README's. Recoveries are identical, so keeping them apart costs nothing."""
        agent = self.payload["summary"]["agent"]
        self.assertEqual(agent["promises_recorded"], 0)
        self.assertEqual(agent["promise_followup_cost"], 0.0,
                         "no follow-up spend may reach the headline batch")

    def test_every_cause_group_reports_no_more_kept_than_recorded(self):
        for cause, c in self.payload["promises"]["by_cause"].items():
            self.assertLessEqual(c["kept"], c["n"], cause)

    # ----------------------------------------------------- live adapters ----
    def test_meta_advertises_the_real_adapters(self):
        """The masthead chip renders off this, so an empty list silently drops it."""
        self.assertTrue(self.payload["meta"]["live_adapters"])


class PayloadEmbeddingTests(unittest.TestCase):
    """`main()` splices the payload into dashboard.html.

    Writing only the sidecar JSON -- which is what the tool used to do -- left
    the documented "regenerate after any engine change" step doing nothing to
    the page anyone actually opens.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "dashboard.html")
        with open(self.path, "w") as fh:
            fh.write('<h1>x</h1>\n<script type="application/json" id="payload">'
                     '{"old": true}</script>\n<script>var a = 1;</script>\n')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _embedded(self):
        with open(self.path) as fh:
            html = fh.read()
        block = re.search(r'<script type="application/json" id="payload">(.*?)</script>',
                          html, re.DOTALL)
        return html, json.loads(block.group(1).replace("<\\/", "</"))

    def test_the_payload_is_replaced_in_place(self):
        exporter.embed_payload({"meta": {"n": 7}}, self.path)
        _, payload = self._embedded()
        self.assertEqual(payload["meta"]["n"], 7)
        self.assertNotIn("old", payload)

    def test_the_rest_of_the_page_survives(self):
        exporter.embed_payload({"meta": {"n": 7}}, self.path)
        html, _ = self._embedded()
        self.assertIn("<h1>x</h1>", html)
        self.assertIn("var a = 1;", html, "the behaviour script must be untouched")

    def test_a_closing_script_tag_in_the_data_cannot_break_out(self):
        """A case label containing '</script>' would otherwise end the block
        early and leave the page parsing JSON as HTML."""
        exporter.embed_payload({"label": "</script><img onerror=x>"}, self.path)
        html, payload = self._embedded()
        self.assertEqual(payload["label"], "</script><img onerror=x>")
        self.assertEqual(html.count("</script>"), 2, "no extra tag was introduced")

    def test_it_refuses_a_page_with_no_payload_block(self):
        with open(self.path, "w") as fh:
            fh.write("<h1>no block here</h1>")
        with self.assertRaises(SystemExit):
            exporter.embed_payload({}, self.path)


if __name__ == "__main__":
    unittest.main()
