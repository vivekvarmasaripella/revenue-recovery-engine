"""Config validation, idempotency, crash-replay, and correlation ids."""

import io
import json
import os
import shutil
import tempfile
import unittest

from src import config
from src.adapters.persistence.jsonl_store import JsonlLedgerStore
from src.adapters.persistence.memory_store import InMemoryLedgerStore
from src.adapters.simulation.channel import SimulatedMessageChannel
from src.adapters.simulation.gateway import SimulatedPaymentGateway
from src.adapters.simulation import work_queue as work_queue_mod
from src.adapters.simulation.work_queue import SimulatedWorkQueue
from src.adapters.simulation.world import SimulatedWorld
from src.engine.executor import Executor, derive_idempotency_key
from src.errors import ConfigError
from src.generator import generate_events
from src.observability.logging import StructuredLogger
from src.runner import run_batch

from .helpers import make_event, silent_logger


class ConfigValidationTests(unittest.TestCase):
    def test_the_shipped_config_is_valid(self):
        config.validate()   # must not raise

    def _assert_rejects(self, attr, bad_value):
        original = getattr(config, attr)
        setattr(config, attr, bad_value)
        try:
            with self.assertRaises(ConfigError):
                config.validate()
        finally:
            setattr(config, attr, original)

    def test_a_hazard_row_of_the_wrong_length_is_fatal(self):
        broken = dict(config.CURE_HAZARD)
        broken["expired_card"] = [0.01] * 3
        self._assert_rejects("CURE_HAZARD", broken)

    def test_a_missing_hazard_row_is_fatal(self):
        broken = dict(config.CURE_HAZARD)
        del broken["velocity_block"]
        self._assert_rejects("CURE_HAZARD", broken)

    def test_an_uplift_keyed_to_an_unknown_action_is_fatal(self):
        """The failure this exists to prevent: a typo'd action name would
        silently read as 0.0 uplift and quietly bias every reported number."""
        broken = {k: dict(v) for k, v in config.ACTION_UPLIFT.items()}
        broken["expired_card"]["card_updat_prompt"] = 0.5
        self._assert_rejects("ACTION_UPLIFT", broken)

    def test_a_probability_outside_zero_to_one_is_fatal(self):
        broken = {k: dict(v) for k, v in config.ACTION_UPLIFT.items()}
        broken["expired_card"]["card_update_prompt"] = 1.4
        self._assert_rejects("ACTION_UPLIFT", broken)

    def test_priors_that_do_not_sum_to_one_are_fatal(self):
        broken = dict(config.CAUSE_PRIOR)
        broken["expired_card"] = 0.9
        self._assert_rejects("CAUSE_PRIOR", broken)

    def test_a_send_hour_inside_quiet_hours_is_fatal(self):
        self._assert_rejects("AGENT_SEND_HOUR", 23)

    def test_retry_cap_above_the_network_cap_is_fatal(self):
        self._assert_rejects("MAX_RETRIES", config.NETWORK_RETRY_CAP + 1)

    def test_a_customer_facing_action_with_no_price_is_fatal(self):
        broken = dict(config.CONTACT_COST)
        del broken["sms_nudge"]
        self._assert_rejects("CONTACT_COST", broken)


class IdempotencyTests(unittest.TestCase):
    def setUp(self):
        self.world = SimulatedWorld(seed=1)
        self.ledger = InMemoryLedgerStore()
        self.executor = Executor(
            SimulatedPaymentGateway(self.world), SimulatedMessageChannel(self.world),
            SimulatedWorkQueue(self.world), self.ledger, silent_logger(),
        )
        self.event = make_event(true_cause="expired_card", amount=1000.0)
        self.world.open_case("evt_test:agent", self.event)

    def _execute(self, attempt_n=0):
        return self.executor.execute(
            event=self.event, case_ref="evt_test:agent", action="card_update_prompt",
            day=0, attempt_n=attempt_n, cost=0.5,
            correlation_id="evt_test:agent", send_hour=10,
        )

    def test_key_is_derived_from_case_action_and_attempt(self):
        a = derive_idempotency_key("evt_1:agent", "sms_nudge", 0)
        self.assertEqual(a, derive_idempotency_key("evt_1:agent", "sms_nudge", 0))
        self.assertNotEqual(a, derive_idempotency_key("evt_1:agent", "sms_nudge", 1))
        self.assertNotEqual(a, derive_idempotency_key("evt_1:agent", "email_nudge", 0))
        self.assertNotEqual(a, derive_idempotency_key("evt_2:agent", "sms_nudge", 0))

    def test_replaying_the_same_action_does_not_act_twice(self):
        first = self._execute()
        second = self._execute()
        self.assertEqual(first.status, "executed")
        self.assertEqual(second.status, "skipped_duplicate")
        self.assertEqual(second.cost_incurred, 0.0)

    def test_a_later_attempt_of_the_same_action_is_a_distinct_key(self):
        self.assertEqual(self._execute(attempt_n=0).status, "executed")
        self.assertEqual(self._execute(attempt_n=1).status, "executed")

    def test_key_is_claimed_before_the_side_effect(self):
        """Crash-safety ordering: losing a retry is cheaper than double-charging."""
        class ExplodingGateway:
            def submit_retry(self, request):
                raise RuntimeError("network died mid-dispatch")

            def get_payment_state(self, **kwargs):
                raise NotImplementedError

        executor = Executor(ExplodingGateway(), SimulatedMessageChannel(self.world),
                            SimulatedWorkQueue(self.world), self.ledger, silent_logger())
        key = derive_idempotency_key("evt_test:agent", "retry_now", 0)

        with self.assertRaises(RuntimeError):
            executor.execute(event=self.event, case_ref="evt_test:agent", action="retry_now",
                             day=0, attempt_n=0, cost=8.0,
                             correlation_id="evt_test:agent", send_hour=10)

        self.assertTrue(self.ledger.has_idempotency_key(key),
                        "key must be durable before dispatch, so replay cannot re-charge")


class WorkQueueDispatchTests(unittest.TestCase):
    """Regression: nothing asserted a work item was ever CREATED.

    The concession-ceiling path set `human_review=True` and wrote a rationale
    saying an approval task had been raised, while `_dispatch` only ever
    enqueued for `human_escalation` -- so the ticket did not exist and the case
    carried on automated. These tests pin the side effect, not the flag.
    """

    def setUp(self):
        self.world = SimulatedWorld(seed=2)
        self.queue = SimulatedWorkQueue(self.world)
        self.executor = Executor(
            SimulatedPaymentGateway(self.world), SimulatedMessageChannel(self.world),
            self.queue, InMemoryLedgerStore(), silent_logger(),
        )
        self.event = make_event(true_cause="insufficient_funds", amount=9000.0)
        self.world.open_case("evt_test:agent", self.event)

    def _execute(self, action, reason="", priority="normal"):
        return self.executor.execute(
            event=self.event, case_ref="evt_test:agent", action=action, day=0,
            attempt_n=0, cost=config.ESCALATION_COST,
            correlation_id="evt_test:agent", send_hour=10,
            reason=reason, priority=priority,
        )

    def test_escalation_creates_a_work_item(self):
        execution = self._execute("human_escalation", reason="dispute filed",
                                  priority="high")
        self.assertEqual(execution.status, "executed")
        self.assertEqual(len(self.queue.items), 1)
        item = self.queue.items[0]
        self.assertEqual(item.action, "human_escalation")
        self.assertEqual(item.priority, "high")
        self.assertEqual(item.reason, "dispute filed")
        self.assertEqual(item.idempotency_key, execution.idempotency_key)

    def test_concession_approval_creates_a_work_item(self):
        execution = self._execute("concession_approval",
                                  reason="concession approval needed on INR 9,000.00",
                                  priority="high")
        self.assertEqual(execution.status, "executed")
        self.assertEqual(len(self.queue.items), 1)
        item = self.queue.items[0]
        self.assertEqual(item.action, "concession_approval")
        self.assertEqual(item.priority, "high")
        self.assertTrue(item.reason, "a ticket without a reason is unactionable")

    def test_an_approval_task_claims_no_recovery_uplift(self):
        """Approval is governance, not recovery: raising the ticket must not
        move the settlement day, or the ranker would be rewarded for escalating.

        Compared before and after rather than asserted as None, because this
        customer may self-cure on their own -- which is not ours to claim.
        """
        before = self.world.settlement_day("evt_test:agent", config.HORIZON_DAYS)
        self._execute("concession_approval", reason="ceiling")
        after = self.world.settlement_day("evt_test:agent", config.HORIZON_DAYS)
        self.assertEqual(before, after)
        self.assertNotIn("concession_approval", work_queue_mod.RECOVERY_ACTIONS)

    def test_a_replayed_work_item_is_not_raised_twice(self):
        self._execute("human_escalation", reason="dispute filed")
        second = self._execute("human_escalation", reason="dispute filed")
        self.assertEqual(second.status, "skipped_duplicate")
        self.assertEqual(len(self.queue.items), 1)


class CrashReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "ledger.jsonl")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_resuming_after_a_crash_skips_work_already_performed(self):
        events = generate_events(40, seed=7)

        store = JsonlLedgerStore(self.path, resume=False)
        run_batch(events, 7, store, silent_logger(), arms=("agent",))
        first_keys = set(store._keys)
        store.close()
        self.assertTrue(first_keys)

        # Simulate a restart against the same on-disk ledger.
        resumed = JsonlLedgerStore(self.path, resume=True)
        self.assertEqual(resumed._keys, first_keys,
                         "claimed keys must survive process restart")

        records = run_batch(events, 7, resumed, silent_logger(), arms=("agent",))
        resumed.close()

        replayed_touches = sum(r["n_touches"] for r in records)
        self.assertEqual(replayed_touches, 0,
                         "a full replay must re-execute nothing")

    def test_a_torn_final_line_does_not_break_resume(self):
        store = JsonlLedgerStore(self.path, resume=False)
        store.record_idempotency_key("abc123", {"action": "sms_nudge"})
        store.close()
        with open(store.keys_path, "a") as fh:
            fh.write('{"idempotency_key": "trunc')      # crash mid-write

        resumed = JsonlLedgerStore(self.path, resume=True)
        self.assertTrue(resumed.has_idempotency_key("abc123"))
        resumed.close()


class ObservabilityTests(unittest.TestCase):
    def test_correlation_id_threads_from_case_through_decision_to_outcome(self):
        stream = io.StringIO()
        logger = StructuredLogger(stream=stream, enabled=True)
        events = generate_events(5, seed=3)
        run_batch(events, 3, InMemoryLedgerStore(), logger, arms=("agent",))

        lines = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
        self.assertTrue(lines)
        self.assertTrue(all("correlation_id" in line for line in lines))

        target = "evt_00000:agent"
        trace = [line for line in lines if line["correlation_id"] == target]
        stages = {line["event"] for line in trace}
        self.assertIn("case.opened", stages)
        self.assertIn("decision.made", stages)
        self.assertIn("case.closed", stages)

    def test_ledger_records_carry_the_same_correlation_id(self):
        ledger = InMemoryLedgerStore()
        records = run_batch(generate_events(5, seed=3), 3, ledger, silent_logger(),
                            arms=("agent",))
        for r in records:
            self.assertEqual(r["correlation_id"], f"{r['event_id']}:{r['arm']}")


class DeterminismTests(unittest.TestCase):
    def test_same_seed_reproduces_the_batch_exactly(self):
        events = generate_events(120, seed=21)
        a = run_batch(events, 21, InMemoryLedgerStore(), silent_logger())
        b = run_batch(events, 21, InMemoryLedgerStore(), silent_logger())

        self.assertEqual([r["recovered"] for r in a], [r["recovered"] for r in b])
        self.assertEqual([r["recovery_day"] for r in a], [r["recovery_day"] for r in b])
        self.assertEqual([[t["action"] for t in r["touches"]] for r in a],
                         [[t["action"] for t in r["touches"]] for r in b])


if __name__ == "__main__":
    unittest.main()
