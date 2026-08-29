"""Promise to pay: recording, verification, and re-escalation of a break.

The feature's whole claim is that a broken promise produces a follow-up task
instead of being lost, so these tests pin the SIDE EFFECT -- a real work item on
a real queue -- rather than a status string on a record. That distinction is the
one the concession-ceiling defect was made of.
"""

import unittest

from src import config
from src.adapters.persistence.memory_store import InMemoryLedgerStore
from src.adapters.simulation.channel import SimulatedMessageChannel
from src.adapters.simulation.gateway import SimulatedPaymentGateway
from src.adapters.simulation import work_queue as work_queue_mod
from src.adapters.simulation.work_queue import SimulatedWorkQueue
from src.adapters.simulation.world import SimulatedWorld
from src.engine.executor import Executor
from src.engine.promise_tracker import FOLLOWUP_ACTION, PromiseTracker
from src.generator import generate_events
from src.metrics import summarize
from src.ports.payment_gateway import PaymentState
from src.runner import run_batch

from .helpers import make_event, silent_logger


class StubGateway:
    """A gateway that settles, or does not, on command."""

    def __init__(self, settled_on_day=None):
        self.settled_on_day = settled_on_day
        self.polls = []

    def submit_retry(self, request):
        raise NotImplementedError

    def get_payment_state(self, *, case_ref, as_of_day, correlation_id):
        self.polls.append(as_of_day)
        if self.settled_on_day is None or self.settled_on_day > as_of_day:
            return PaymentState(settled=False, settled_on_day=None)
        return PaymentState(settled=True, settled_on_day=self.settled_on_day)


def _tracker(gateway, queue=None, ledger=None):
    world = SimulatedWorld(seed=1)
    queue = queue if queue is not None else SimulatedWorkQueue(world)
    executor = Executor(gateway, SimulatedMessageChannel(world), queue,
                        ledger or InMemoryLedgerStore(), silent_logger())
    return PromiseTracker(gateway, executor, silent_logger()), queue


class PromiseLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.event = make_event(true_cause="fraud_suspected", amount=9000.0,
                                event_id="evt_promise")

    def _record(self, gateway, day=0):
        tracker, queue = _tracker(gateway)
        record = {
            "human_review": True,
            "cost_incurred": config.ESCALATION_COST,
            "touches": [{"day": day, "action": "human_escalation"}],
        }
        promise = tracker.attach(record, event=self.event,
                                 case_ref="evt_promise:agent",
                                 correlation_id="evt_promise:agent")
        return record, promise, queue, tracker

    def test_a_promise_is_due_a_window_out_and_checked_after_grace(self):
        record, promise, _, _ = self._record(StubGateway(settled_on_day=None), day=3)
        self.assertEqual(promise.due_day, 3 + config.PROMISE_WINDOW_DAYS)
        self.assertEqual(promise.check_day,
                         promise.due_day + config.PROMISE_GRACE_DAYS)
        self.assertEqual(record["promise_due_day"], promise.due_day)

    def test_money_arriving_by_the_check_day_is_a_kept_promise(self):
        gateway = StubGateway(settled_on_day=4)
        record, promise, queue, _ = self._record(gateway)
        self.assertEqual(promise.status, "kept")
        self.assertEqual(record["promise_status"], "kept")
        self.assertEqual(queue.items, [], "a kept promise must raise no task")
        self.assertEqual(record["promise_followup_cost"], 0.0)

    def test_the_check_polls_the_gateway_at_the_grace_day(self):
        """Not the due day: the grace period is the whole point of having one."""
        gateway = StubGateway(settled_on_day=None)
        _, promise, _, _ = self._record(gateway)
        self.assertEqual(gateway.polls, [promise.check_day])

    def test_an_unpaid_promise_breaks_and_raises_one_high_priority_task(self):
        record, promise, queue, _ = self._record(StubGateway(settled_on_day=None))

        self.assertEqual(promise.status, "broken")
        self.assertTrue(record["promise_followup_raised"])
        self.assertEqual(len(queue.items), 1)

        item = queue.items[0]
        self.assertEqual(item.action, FOLLOWUP_ACTION)
        self.assertEqual(item.priority, "high")
        self.assertIn("promise to pay broken", item.reason)
        self.assertIn(str(promise.due_day), item.reason,
                      "the ticket must say what was promised and by when")

    def test_the_followup_is_billed_as_a_second_human_touch(self):
        record, _, _, _ = self._record(StubGateway(settled_on_day=None))
        self.assertEqual(record["promise_followup_cost"],
                         config.PROMISE_FOLLOWUP_COST)
        # Follow-up spend joins the case's cost rather than hiding beside it,
        # which is what keeps the three-way spend partition exact.
        self.assertAlmostEqual(
            record["cost_incurred"],
            config.ESCALATION_COST + config.PROMISE_FOLLOWUP_COST, places=2)

    def test_a_replayed_followup_does_not_raise_a_second_ticket(self):
        """Same guarantee every other side effect gets, because the tracker goes
        through the Executor rather than the work queue directly."""
        ledger = InMemoryLedgerStore()
        gateway = StubGateway(settled_on_day=None)
        queue = SimulatedWorkQueue(SimulatedWorld(seed=1))

        for _ in range(2):
            tracker, _ = _tracker(gateway, queue=queue, ledger=ledger)
            tracker.attach(
                {"human_review": True, "cost_incurred": 0.0,
                 "touches": [{"day": 0, "action": "human_escalation"}]},
                event=self.event, case_ref="evt_promise:agent",
                correlation_id="evt_promise:agent")

        self.assertEqual(len(queue.items), 1)


class PromiseEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.event = make_event(true_cause="fraud_suspected", amount=9000.0)

    def _attach(self, record):
        tracker, queue = _tracker(StubGateway(settled_on_day=None))
        tracker.attach(record, event=self.event, case_ref="c:agent",
                       correlation_id="c:agent")
        return record, tracker, queue

    def test_a_case_no_human_ever_saw_gets_no_promise(self):
        record, tracker, queue = self._attach({
            "human_review": False, "cost_incurred": 0.0,
            "touches": [{"day": 0, "action": "sms_nudge"}]})
        self.assertIsNone(record["promise_status"])
        self.assertEqual(tracker.promises, [])
        self.assertEqual(queue.items, [])

    def test_a_handoff_too_late_to_check_is_skipped_not_marked_broken(self):
        """Otherwise the break rate would measure the horizon, not the customer."""
        late = config.HORIZON_DAYS - config.PROMISE_WINDOW_DAYS
        self.assertFalse(PromiseTracker.observable(late))
        record, tracker, queue = self._attach({
            "human_review": True, "cost_incurred": 0.0,
            "touches": [{"day": late, "action": "human_escalation"}]})

        self.assertIsNone(record["promise_status"])
        self.assertEqual(record["promise_skipped_reason"], "insufficient_clock")
        self.assertEqual(queue.items, [], "no task for a promise never made")

    def test_a_promise_is_recorded_when_the_clock_has_room(self):
        latest = (config.HORIZON_DAYS - config.PROMISE_WINDOW_DAYS
                  - config.PROMISE_GRACE_DAYS)
        self.assertTrue(PromiseTracker.observable(latest))

    def test_review_flagged_but_never_handed_over_gets_no_promise(self):
        record, _, queue = self._attach({
            "human_review": True, "cost_incurred": 0.0, "touches": []})
        self.assertEqual(record["promise_skipped_reason"], "no_handoff_touch")
        self.assertEqual(queue.items, [])


class FollowupClaimsNoUpliftTests(unittest.TestCase):
    """Chasing a broken promise must not be able to manufacture a recovery.

    There is no measured conversion rate for a collections follow-up call. If
    the action carried uplift, the tracker would raise the arm's recovery number
    by being switched on, and the ranker's whole net-value story would be
    reading a figure somebody invented.
    """

    def test_no_cause_gives_the_followup_action_recovery_uplift(self):
        for cause, row in config.ACTION_UPLIFT.items():
            self.assertNotIn(FOLLOWUP_ACTION, row, f"{cause} credits the follow-up")

    def test_config_validation_rejects_giving_it_uplift(self):
        from src.errors import ConfigError
        original = config.ACTION_UPLIFT
        broken = {k: dict(v) for k, v in original.items()}
        broken["fraud_suspected"][FOLLOWUP_ACTION] = 0.4
        config.ACTION_UPLIFT = broken
        try:
            with self.assertRaises(ConfigError):
                config.validate()
        finally:
            config.ACTION_UPLIFT = original

    def test_the_simulated_queue_does_not_treat_it_as_recovery_work(self):
        self.assertNotIn(FOLLOWUP_ACTION, work_queue_mod.RECOVERY_ACTIONS)

    def test_raising_a_followup_does_not_move_the_settlement_day(self):
        world = SimulatedWorld(seed=6)
        gateway = SimulatedPaymentGateway(world)
        queue = SimulatedWorkQueue(world)
        executor = Executor(gateway, SimulatedMessageChannel(world), queue,
                            InMemoryLedgerStore(), silent_logger())
        event = make_event(true_cause="fraud_suspected", amount=9000.0)
        world.open_case("evt_test:agent", event)

        before = world.settlement_day("evt_test:agent", config.HORIZON_DAYS)
        executor.execute(event=event, case_ref="evt_test:agent",
                         action=FOLLOWUP_ACTION, day=6, attempt_n=0,
                         cost=config.PROMISE_FOLLOWUP_COST,
                         correlation_id="evt_test:agent", send_hour=10)
        after = world.settlement_day("evt_test:agent", config.HORIZON_DAYS)
        self.assertEqual(before, after)

    def test_the_followup_is_never_a_candidate_the_ranker_can_choose(self):
        """It is an internal action raised by the tracker, not a policy option."""
        from src.engine.candidates import generate_candidates
        from src.engine.diagnoser import diagnose
        for code in config.OBSERVED_CODES:
            event = make_event(observed_code=code, true_cause="insufficient_funds",
                               amount=9000.0)
            self.assertNotIn(FOLLOWUP_ACTION,
                             generate_candidates(event, diagnose(event)))


class PromiseBatchTests(unittest.TestCase):
    """End to end through the real runner, both switched off and on."""

    @classmethod
    def setUpClass(cls):
        cls.events = generate_events(300, seed=42)
        cls.off = run_batch(cls.events, 42, InMemoryLedgerStore(), silent_logger())
        cls.on = run_batch(cls.events, 42, InMemoryLedgerStore(), silent_logger(),
                           promises=True)

    def test_the_tracker_is_off_by_default(self):
        self.assertEqual(summarize(self.off, "agent")["promises_recorded"], 0)
        for r in self.off:
            self.assertIsNone(r["promise_status"])

    def test_switching_it_on_does_not_change_a_single_recovery(self):
        """The promise loop observes; it must not act on the case. If enabling it
        moved recovered money, it would be manufacturing the outcome it reports."""
        self.assertEqual([r["recovered"] for r in self.off],
                         [r["recovered"] for r in self.on])
        self.assertEqual([r["recovery_day"] for r in self.off],
                         [r["recovery_day"] for r in self.on])
        self.assertEqual(summarize(self.off, "agent")["incremental_amount"],
                         summarize(self.on, "agent")["incremental_amount"])

    def test_promises_are_recorded_and_every_break_is_re_escalated(self):
        agent = summarize(self.on, "agent")
        self.assertGreater(agent["promises_recorded"], 0)
        self.assertGreater(agent["promises_broken"], 0,
                           "cases that reach a human rarely settle themselves")
        self.assertEqual(agent["promises_reescalated"], agent["promises_broken"])
        self.assertEqual(agent["promise_break_detection_rate"], 1.0)

    def test_recorded_promises_partition_into_kept_and_broken(self):
        agent = summarize(self.on, "agent")
        self.assertEqual(agent["promises_kept"] + agent["promises_broken"],
                         agent["promises_recorded"])

    def test_only_human_handled_cases_carry_a_promise(self):
        for r in self.on:
            if r["promise_status"]:
                self.assertTrue(r["human_review"])

    def test_followup_spend_keeps_the_three_way_partition_exact(self):
        """The spend buckets must still account for every rupee once follow-up
        cost is added, or the wasted-spend headline stops being trustworthy."""
        s = summarize(self.on, "agent")
        total = (s["productive_spend"] + s["wasted_spend_self_cure"]
                 + s["wasted_spend_no_recovery"])
        self.assertAlmostEqual(total, s["cost"], places=2)
        self.assertGreater(s["promise_followup_cost"], 0)

    def test_enabling_the_tracker_costs_money_and_says_so(self):
        self.assertAlmostEqual(
            summarize(self.on, "agent")["cost"] - summarize(self.off, "agent")["cost"],
            summarize(self.on, "agent")["promise_followup_cost"], places=2)

    def test_the_promise_loop_is_deterministic(self):
        again = run_batch(self.events, 42, InMemoryLedgerStore(), silent_logger(),
                          promises=True)
        self.assertEqual([r["promise_status"] for r in self.on],
                         [r["promise_status"] for r in again])


if __name__ == "__main__":
    unittest.main()
