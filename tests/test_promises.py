"""Promise to pay: recording, verification, and re-escalation of a break.

The feature's whole claim is that a broken promise produces a follow-up task
instead of being lost, so these tests pin the SIDE EFFECT -- a real work item on
a real queue -- rather than a status string on a record. That distinction is the
one the concession-ceiling defect was made of.
"""

import inspect
import unittest

from src import config
from src.adapters.persistence.memory_store import InMemoryLedgerStore
from src.adapters.simulation.channel import SimulatedMessageChannel
from src.adapters.simulation.gateway import SimulatedPaymentGateway
from src.adapters.simulation import work_queue as work_queue_mod
from src.adapters.simulation.work_queue import SimulatedWorkQueue
from src.adapters.simulation.world import SimulatedWorld
from src.engine.diagnoser import posterior_over_causes
from src.engine.executor import Executor
from src.engine import promise_tracker
from src.engine.promise_tracker import (
    FOLLOWUP_ACTION, PromiseTracker, due_day_from_belief)
from src.generator import generate_events
from src.metrics import summarize
from src.observability.logging import StructuredLogger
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

    def _record(self, gateway, day=0, tracker=None, posterior=None):
        queue = None
        if tracker is None:
            tracker, queue = _tracker(gateway)
        record = {
            "human_review": True,
            "cost_incurred": config.ESCALATION_COST,
            "touches": [{"day": day, "action": "human_escalation"}],
            "diagnosis_posterior": posterior or {self.event.true_root_cause: 1.0},
        }
        promise = tracker.attach(record, event=self.event,
                                 case_ref="evt_promise:agent",
                                 correlation_id="evt_promise:agent")
        return record, promise, queue, tracker

    def test_a_promise_is_checked_after_a_grace_period(self):
        record, promise, _, _ = self._record(StubGateway(settled_on_day=None), day=3)
        self.assertEqual(promise.check_day,
                         promise.due_day + config.PROMISE_GRACE_DAYS)
        self.assertEqual(record["promise_due_day"], promise.due_day)
        self.assertGreaterEqual(promise.due_day, 3 + config.PROMISE_MIN_DAYS)
        self.assertLessEqual(promise.check_day, config.HORIZON_DAYS)

    def test_money_arriving_by_the_check_day_is_a_kept_promise(self):
        # A fraud hold falls due at PROMISE_MIN_DAYS, so settle inside that.
        gateway = StubGateway(settled_on_day=1)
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
                 "touches": [{"day": 0, "action": "human_escalation"}],
                 "diagnosis_posterior": {"fraud_suspected": 1.0}},
                event=self.event, case_ref="evt_promise:agent",
                correlation_id="evt_promise:agent")

        self.assertEqual(len(queue.items), 1)


class DueDayFromBeliefTests(unittest.TestCase):
    """The due date is priced off the survival model, from BELIEF not truth.

    A flat window tests nothing on a card that never self-cures, and tests the
    payday spike rather than the customer on an insufficient-funds case.
    """

    def _due(self, posterior, day=0):
        return due_day_from_belief(posterior, day)

    def test_it_never_reads_the_true_cause(self):
        """The signature takes a posterior. Nothing in this module may reach for
        `true_root_cause` -- that is oracle data, and using it here would
        reintroduce the 'beliefs correct by construction' defect somewhere
        nobody would think to look."""
        source = inspect.getsource(promise_tracker)
        self.assertNotIn("true_root_cause", source)
        self.assertNotIn("true_cause", source)

    def test_a_customer_who_will_never_pay_alone_is_held_to_an_early_date(self):
        """A dead card is a genuine non-payer on day zero, so there is nothing
        to wait for -- the promise falls due as soon as one can be made.

        This is the direction that matters. Asking instead "have many of them
        cured by now" pushes the due date to the END of the horizon for exactly
        the customers who were never going to pay unprompted, which is backwards.
        """
        for cause in ("expired_card", "fraud_suspected"):
            self.assertEqual(self._due({cause: 1.0}, 0), config.PROMISE_MIN_DAYS,
                             f"{cause} should fall due immediately")

    def test_insufficient_funds_waits_out_the_payday_spike(self):
        """The one cause where the customer genuinely might pay unprompted, so
        the commitment is tested as late as the clock allows."""
        self.assertEqual(self._due({"insufficient_funds": 1.0}, 0),
                         config.HORIZON_DAYS - config.PROMISE_GRACE_DAYS)

    def test_more_remaining_self_cure_risk_means_a_later_due_date(self):
        self.assertLess(self._due({"expired_card": 1.0}),
                        self._due({"issuer_unavailable": 1.0}))
        self.assertLess(self._due({"issuer_unavailable": 1.0}),
                        self._due({"insufficient_funds": 1.0}))

    def test_an_ambiguous_posterior_lands_between_its_causes(self):
        """`do_not_honor` mixes insufficient funds with two causes that never
        self-cure, so its due date must sit between theirs rather than snapping
        to whichever is the argmax."""
        early = self._due({"fraud_suspected": 1.0})
        late = self._due({"insufficient_funds": 1.0})
        mixed = self._due(posterior_over_causes("do_not_honor"))
        self.assertGreater(mixed, early)
        self.assertLess(mixed, late)

    def test_it_is_conditioned_on_the_handoff_day_not_day_zero(self):
        """The customer is known unpaid at handoff, so the hazard already spent
        before then must not be counted again."""
        # insufficient_funds saturates at the last checkable day either way, so
        # use a cause whose due date has room to move.
        self.assertGreater(self._due({"issuer_unavailable": 1.0}, day=6),
                           self._due({"issuer_unavailable": 1.0}, day=0))

    def test_the_due_day_always_leaves_room_for_the_grace_check(self):
        for day in range(0, config.HORIZON_DAYS + 1):
            if not PromiseTracker.observable(day):
                continue
            for posterior in ({"expired_card": 1.0}, {"insufficient_funds": 1.0},
                              {"fraud_suspected": 1.0}):
                due = self._due(posterior, day)
                self.assertGreaterEqual(due, day + config.PROMISE_MIN_DAYS)
                self.assertLessEqual(due + config.PROMISE_GRACE_DAYS,
                                     config.HORIZON_DAYS)


class BrokenPromiseCapTests(unittest.TestCase):
    """Stop offering the lever to a serial promise-breaker.

    The same shape as the contact and retry caps: a stopping rule binding
    against accumulated behaviour. NOTE this cap does not bind in the demo
    batch -- the generator gives every event a distinct customer_id -- so it is
    exercised here directly rather than through a run.
    """

    def setUp(self):
        self.event = make_event(true_cause="fraud_suspected", amount=9000.0)
        self.tracker, self.queue = _tracker(StubGateway(settled_on_day=None))

    def _attach(self, case_ref):
        record = {"human_review": True, "cost_incurred": 0.0,
                  "touches": [{"day": 0, "action": "human_escalation"}],
                  "diagnosis_posterior": {"fraud_suspected": 1.0}}
        self.tracker.attach(record, event=self.event, case_ref=case_ref,
                            correlation_id=case_ref)
        return record

    def test_breaks_accumulate_per_customer(self):
        self._attach("c1:agent")
        self.assertEqual(self.tracker.broken_promise_count(self.event.customer_id), 1)
        self._attach("c2:agent")
        self.assertEqual(self.tracker.broken_promise_count(self.event.customer_id), 2)

    def test_the_lever_is_withdrawn_once_the_cap_is_reached(self):
        for i in range(config.MAX_BROKEN_PROMISES):
            self._attach(f"c{i}:agent")
        self.assertTrue(self.tracker.cap_reached(self.event.customer_id))

        record = self._attach("c_over:agent")
        self.assertIsNone(record["promise_status"])
        self.assertEqual(record["promise_skipped_reason"], "broken_promise_cap")
        self.assertEqual(len(self.tracker.promises), config.MAX_BROKEN_PROMISES,
                         "no further promise may be recorded")

    def test_a_suppressed_promise_raises_no_further_ticket(self):
        """The case already raised one on handoff. Billing a second follow-up
        for a promise we declined to take would be charging for nothing."""
        for i in range(config.MAX_BROKEN_PROMISES):
            self._attach(f"c{i}:agent")
        before = len(self.queue.items)
        record = self._attach("c_over:agent")
        self.assertEqual(len(self.queue.items), before)
        self.assertEqual(record["cost_incurred"], 0.0)

    def test_a_kept_promise_does_not_count_towards_the_cap(self):
        tracker, _ = _tracker(StubGateway(settled_on_day=1))
        tracker.attach(
            {"human_review": True, "cost_incurred": 0.0,
             "touches": [{"day": 0, "action": "human_escalation"}],
             "diagnosis_posterior": {"fraud_suspected": 1.0}},
            event=self.event, case_ref="k:agent", correlation_id="k:agent")
        self.assertEqual(tracker.broken_promise_count(self.event.customer_id), 0)
        self.assertFalse(tracker.cap_reached(self.event.customer_id))


class PromiseEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.event = make_event(true_cause="fraud_suspected", amount=9000.0)

    def _attach(self, record):
        record.setdefault("diagnosis_posterior", {"fraud_suspected": 1.0})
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
        late = config.HORIZON_DAYS - config.PROMISE_GRACE_DAYS
        self.assertFalse(PromiseTracker.observable(late))
        record, tracker, queue = self._attach({
            "human_review": True, "cost_incurred": 0.0,
            "touches": [{"day": late, "action": "human_escalation"}]})

        self.assertIsNone(record["promise_status"])
        self.assertEqual(record["promise_skipped_reason"], "insufficient_clock")
        self.assertEqual(queue.items, [], "no task for a promise never made")

    def test_a_promise_is_recorded_when_the_clock_has_room(self):
        latest = (config.HORIZON_DAYS - config.PROMISE_MIN_DAYS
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

    def test_the_log_and_the_ledger_agree_on_what_a_case_cost(self):
        """The promise loop runs after the orchestrator logged `case.closed`, so
        that line reports the pre-follow-up figure. A `case.cost_revised` entry
        has to close the gap -- reconciling logs against the ledger by
        correlation id is the reason the id is threaded end to end at all.
        """
        import io
        import json as _json
        stream = io.StringIO()
        records = run_batch(self.events, 42, InMemoryLedgerStore(),
                            StructuredLogger(stream=stream, enabled=True),
                            arms=("agent",), promises=True)
        lines = [_json.loads(l) for l in stream.getvalue().splitlines() if l.strip()]

        final_cost = {}
        for line in lines:
            if line["event"] == "case.closed":
                final_cost[line["correlation_id"]] = line["cost"]
            elif line["event"] == "case.cost_revised":
                final_cost[line["correlation_id"]] = line["now"]

        revised = [r for r in records if r["promise_followup_cost"]]
        self.assertTrue(revised, "some case should have incurred follow-up cost")
        for r in revised:
            self.assertAlmostEqual(final_cost[r["case_ref"]], r["cost_incurred"],
                                   places=2, msg=r["case_ref"])

    def test_a_kept_promise_revises_nothing(self):
        import io
        import json as _json
        stream = io.StringIO()
        run_batch(self.events, 42, InMemoryLedgerStore(),
                  StructuredLogger(stream=stream, enabled=True),
                  arms=("agent",), promises=True)
        kept = {_json.loads(l)["correlation_id"]
                for l in stream.getvalue().splitlines() if l.strip()
                and _json.loads(l)["event"] == "promise.kept"}
        revised = {_json.loads(l)["correlation_id"]
                   for l in stream.getvalue().splitlines() if l.strip()
                   and _json.loads(l)["event"] == "case.cost_revised"}
        self.assertFalse(kept & revised, "a kept promise costs nothing to chase")

    def test_the_promise_loop_is_deterministic(self):
        again = run_batch(self.events, 42, InMemoryLedgerStore(), silent_logger(),
                          promises=True)
        self.assertEqual([r["promise_status"] for r in self.on],
                         [r["promise_status"] for r in again])


if __name__ == "__main__":
    unittest.main()
