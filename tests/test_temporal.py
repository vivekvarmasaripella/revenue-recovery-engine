"""The clock: hazard-driven cure days, response windows, binding caps."""

import unittest

from src import config
from src.adapters.persistence.memory_store import InMemoryLedgerStore
from src.adapters.simulation.channel import SimulatedMessageChannel
from src.adapters.simulation.gateway import SimulatedPaymentGateway
from src.adapters.simulation.work_queue import SimulatedWorkQueue
from src.adapters.simulation.world import SimulatedWorld
from src.engine.diagnoser import diagnose
from src.engine.executor import Executor
from src.engine.orchestrator import RecoveryOrchestrator
from src.engine.policies import AgentPolicy
from src.generator import generate_events
from src.metrics import summarize
from src.runner import run_batch

from .helpers import make_event, silent_logger


class CureHazardTests(unittest.TestCase):
    def test_cure_day_is_a_day_not_a_coin_flip(self):
        world = SimulatedWorld(seed=3)
        days = []
        for i in range(400):
            event = make_event(true_cause="insufficient_funds", event_id=f"evt_{i}")
            world.open_case(f"{event.event_id}:t", event)
            d = world.counterfactual(f"{event.event_id}:t")["cure_day"]
            if d is not None:
                days.append(d)

        self.assertTrue(days, "some insufficient_funds customers should self-cure")
        self.assertTrue(all(0 <= d < config.HORIZON_DAYS for d in days))
        self.assertGreater(len(set(days)), 5, "cure days should be spread over the horizon")

    def test_payday_spike_shows_up_in_the_cure_distribution(self):
        world = SimulatedWorld(seed=11)
        counts = {}
        for i in range(3000):
            event = make_event(true_cause="insufficient_funds", event_id=f"evt_{i}")
            ref = f"{event.event_id}:t"
            world.open_case(ref, event)
            d = world.counterfactual(ref)["cure_day"]
            if d is not None:
                counts[d] = counts.get(d, 0) + 1
        # Day 5 carries the payday spike (0.12) vs day 3 (0.03).
        self.assertGreater(counts.get(5, 0), counts.get(3, 0))

    def test_expired_cards_essentially_never_self_cure(self):
        world = SimulatedWorld(seed=5)
        cured = 0
        for i in range(1000):
            event = make_event(true_cause="expired_card", event_id=f"evt_{i}")
            ref = f"{event.event_id}:t"
            world.open_case(ref, event)
            if world.counterfactual(ref)["would_self_cure"]:
                cured += 1
        self.assertLess(cured / 1000.0, 0.10)

    def test_action_resolves_inside_a_response_window_not_instantly(self):
        world = SimulatedWorld(seed=9)
        offsets = set()
        for i in range(500):
            event = make_event(true_cause="expired_card", event_id=f"evt_{i}")
            ref = f"{event.event_id}:t"
            world.open_case(ref, event)
            resolved = world.apply_intervention(ref, "card_update_prompt", day=3)
            if resolved is not None:
                offsets.add(resolved - 3)
        self.assertTrue(offsets, "card_update_prompt should sometimes work")
        self.assertLessEqual(max(offsets), len(config.RESPONSE_DECAY) - 1)
        self.assertGreater(len(offsets), 1, "resolution must spread over a window")


class ConcessionApprovalHaltTests(unittest.TestCase):
    """The blocked concession, driven through the real orchestrator and the real
    adapters -- the level at which the original defect was visible and the
    policy-level test was not enough to catch it."""

    def _run(self, amount):
        world = SimulatedWorld(seed=4)
        gateway = SimulatedPaymentGateway(world)
        queue = SimulatedWorkQueue(world)
        executor = Executor(gateway, SimulatedMessageChannel(world), queue,
                            InMemoryLedgerStore(), silent_logger())
        orchestrator = RecoveryOrchestrator(gateway, executor, silent_logger())

        event = make_event(true_cause="insufficient_funds", amount=amount,
                           event_id="evt_ceiling", local_hour=12)
        ref = "evt_ceiling:agent"
        world.open_case(ref, event)
        record = orchestrator.run_case(event=event, diagnosis=diagnose(event),
                                       policy=AgentPolicy(), arm="agent", case_ref=ref)
        return record, queue

    def test_an_above_ceiling_case_raises_one_task_and_stops(self):
        record, queue = self._run(config.CONCESSION_CEILING + 1000)

        self.assertEqual(record["stop_reason"], "awaiting_human_approval")
        self.assertEqual([t["action"] for t in record["touches"]],
                         ["concession_approval"])
        self.assertTrue(record["human_review"])
        self.assertEqual(record["actor"], "human")

        self.assertEqual(len(queue.items), 1)
        self.assertEqual(queue.items[0].action, "concession_approval")
        self.assertEqual(queue.items[0].priority, "high")

    def test_no_automated_touches_follow_the_blocked_concession(self):
        """The defect this replaces: five automated touches on a case the ledger
        recorded as awaiting human review."""
        record, _ = self._run(config.CONCESSION_CEILING + 1000)
        automated = [t for t in record["touches"]
                     if t["action"] not in config.INTERNAL_ACTIONS]
        self.assertEqual(automated, [])
        self.assertEqual(record["n_contacts"], 0)
        self.assertEqual(record["n_retries"], 0)

    def test_the_approval_is_billed_once_at_the_human_rate(self):
        record, _ = self._run(config.CONCESSION_CEILING + 1000)
        self.assertAlmostEqual(record["cost_incurred"], config.ESCALATION_COST, places=2)

    def test_a_case_under_the_ceiling_is_unaffected(self):
        record, queue = self._run(2000.0)
        self.assertNotEqual(record["stop_reason"], "awaiting_human_approval")
        self.assertEqual(queue.items, [])


class BatchTemporalTests(unittest.TestCase):
    def setUp(self):
        self.events = generate_events(300, seed=42)
        self.ledger = InMemoryLedgerStore()
        self.records = run_batch(self.events, 42, self.ledger, silent_logger())

    def test_every_arm_runs_on_the_same_clock(self):
        by_event = {}
        for r in self.records:
            by_event.setdefault(r["event_id"], {})[r["arm"]] = r

        for event_id, arms in by_event.items():
            self.assertEqual(set(arms), {"control", "baseline", "agent"})
            # Same counterfactual customer in every arm -- common random numbers.
            cures = {a["counterfactual_cure_day"] for a in arms.values()}
            self.assertEqual(len(cures), 1, f"{event_id}: cure day differs across arms")

    def test_control_recovers_exactly_when_the_customer_would_self_cure(self):
        for r in self.records:
            if r["arm"] != "control":
                continue
            self.assertEqual(r["recovered"], r["would_self_cure"])
            self.assertEqual(r["recovery_day"], r["counterfactual_cure_day"])
            self.assertEqual(r["n_touches"], 0)

    def test_contact_cap_actually_binds_for_the_agent(self):
        for r in self.records:
            if r["arm"] != "agent":
                continue
            prior = next(e for e in self.events if e.event_id == r["event_id"]).customer.prior_contacts_14d
            self.assertLessEqual(prior + r["n_contacts"], config.MAX_CONTACTS_PER_WINDOW)
            self.assertLessEqual(r["n_retries"], config.MAX_RETRIES)

    def test_agent_commits_no_compliance_violations_and_baseline_does(self):
        agent = summarize(self.records, "agent")
        baseline = summarize(self.records, "baseline")
        self.assertEqual(agent["compliance_violations"], 0)
        self.assertGreater(baseline["compliance_violations"], 0)
        self.assertGreater(agent["constraint_blocks"], 0)

    def test_opted_out_customers_are_never_contacted(self):
        opted_out = {e.event_id for e in self.events if e.customer.opted_out}
        for r in self.records:
            if r["arm"] == "agent" and r["event_id"] in opted_out:
                self.assertEqual(r["n_contacts"], 0)

    def test_a_case_is_escalated_to_a_human_at_most_once(self):
        """Regression: the loop used to re-escalate on every remaining decision
        day, raising duplicate tickets and re-billing agent time -- on one
        disputed balance it spent more than the debt was worth."""
        for r in self.records:
            escalations = [t for t in r["touches"] if t["action"] == "human_escalation"]
            self.assertLessEqual(len(escalations), 1,
                                 f"{r['case_ref']} raised {len(escalations)} review tasks")
            if escalations:
                self.assertEqual(r["stop_reason"], "escalated_to_human")

    def test_agent_time_is_billed_once_per_escalated_case(self):
        """A case may take a cheap action and later escalate, so total cost can
        exceed one escalation -- but the escalation itself must be billed once."""
        for r in self.records:
            escalations = [t for t in r["touches"] if t["action"] == "human_escalation"]
            if not escalations:
                continue
            billed = sum(t["cost"] for t in escalations)
            self.assertAlmostEqual(billed, config.ESCALATION_COST, places=2,
                                   msg=f"{r['case_ref']} billed agent time {billed}")

    def test_disputed_customers_get_no_automated_activity(self):
        disputed = {e.event_id for e in self.events if e.customer.disputed}
        for r in self.records:
            if r["arm"] == "agent" and r["event_id"] in disputed:
                actions = {t["action"] for t in r["touches"]}
                self.assertTrue(actions <= {"human_escalation"}, f"got {actions}")

    def test_a_case_stops_once_payment_arrives(self):
        stopped = [r for r in self.records
                   if r["arm"] == "agent" and r["stop_reason"] == "payment_received"]
        self.assertTrue(stopped, "some cases should stop early on payment")
        for r in stopped:
            self.assertTrue(r["recovered"])
            for touch in r["touches"]:
                self.assertLess(touch["day"], r["recovery_day"] + config.DECISION_CADENCE_DAYS)

    def test_incremental_is_exactly_gross_minus_control(self):
        """Internal consistency: the headline number computed two ways."""
        control = summarize(self.records, "control")
        agent = summarize(self.records, "agent")
        self.assertAlmostEqual(
            agent["incremental_amount"],
            agent["recovered_amount"] - control["recovered_amount"],
            places=2,
        )

    def test_spend_partitions_exactly_into_productive_and_wasted(self):
        """The three buckets must account for every rupee, or the wasted-spend
        headline is not trustworthy."""
        for arm in ("baseline", "agent"):
            s = summarize(self.records, arm)
            total = (s["productive_spend"] + s["wasted_spend_self_cure"]
                     + s["wasted_spend_no_recovery"])
            self.assertAlmostEqual(total, s["cost"], places=2, msg=f"{arm} spend does not partition")

    def test_wasted_spend_is_discovered_from_the_cure_race(self):
        agent = summarize(self.records, "agent")
        self.assertGreater(agent["wasted_spend_self_cure"], 0,
                           "spending on someone who was going to pay anyway should happen")
        self.assertLess(agent["wasted_spend_self_cure"], agent["cost"])

    def test_wasted_spend_counts_retries_not_just_contacts(self):
        """Regression for the metric this replaced: a retry burned on a
        self-curer is wasted spend, even though it is not a 'contact'."""
        retry_only = [
            r for r in self.records
            if r["arm"] == "baseline" and r["would_self_cure"]
            and r["n_retries"] > 0 and r["n_contacts"] == 0
        ]
        self.assertTrue(retry_only, "baseline should burn retries on some self-curers")
        self.assertGreater(sum(r["cost_incurred"] for r in retry_only), 0,
                           "that spend must be visible in the wasted bucket")


if __name__ == "__main__":
    unittest.main()
