import hashlib

from .. import config
from ..models import Execution
from ..ports.message_channel import MessageRequest
from ..ports.payment_gateway import RetryRequest
from ..ports.work_queue import WorkItemRequest

# Which port carries which action. Adding a channel is a config change here,
# not an engine change.
ACTION_CHANNEL = {
    "sms_nudge": "sms",
    "whatsapp_nudge": "whatsapp",
    "email_nudge": "email",
    "card_update_prompt": "hosted_link",
    "reattempt_link": "hosted_link",
    "installment_offer": "email",
}

REVERSAL_PATHS = {
    "retry_now": "n/a (attempt is terminal)",
    "retry_scheduled": "cancel_scheduled_retry",
    "card_update_prompt": "n/a (link expires unused)",
    "reattempt_link": "n/a (link expires unused)",
    "sms_nudge": "n/a",
    "whatsapp_nudge": "n/a",
    "email_nudge": "n/a",
    "installment_offer": "cancel_installment_plan",
    "discount_offer": "revoke_discount_code",
    "human_escalation": "close_review_task",
    "concession_approval": "close_approval_task",
    "promise_followup": "close_followup_task",
}


def derive_idempotency_key(case_ref, action, attempt_n):
    """Stable key from (case, action, attempt number).

    `case_ref` is the case identity -- in single-arm production that is just
    the event id; here it is suffixed with the arm so parallel arms in one
    process cannot collide. Deterministic by construction, so a replay of the
    same batch derives the same keys and recognises its own prior work.
    """
    raw = f"{case_ref}|{action}|{attempt_n}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class Executor:
    """Dispatches a chosen action to the right port, exactly once.

    Ordering is deliberate: the key is CLAIMED IN THE LEDGER BEFORE the side
    effect. A crash between claim and dispatch loses one retry; a crash
    between dispatch and claim would double-charge a customer on replay. The
    cheaper failure is the one we choose. Ports are independently required to
    be idempotent on the same key, so the two layers cover each other.
    """

    def __init__(self, gateway, channel, work_queue, ledger, logger):
        self._gateway = gateway
        self._channel = channel
        self._work_queue = work_queue
        self._ledger = ledger
        self._log = logger

    def execute(self, *, event, case_ref, action, day, attempt_n, cost,
                correlation_id, send_hour, reason="", priority="normal"):
        key = derive_idempotency_key(case_ref, action, attempt_n)
        log = self._log.bind(correlation_id=correlation_id, idempotency_key=key)

        if action in ("no_action", "write_off"):
            return Execution(decision_id=case_ref, idempotency_key=key,
                             status="no_action", cost_incurred=0.0, reversal_path="n/a")

        if self._ledger.has_idempotency_key(key):
            log.info("execution.skipped_duplicate", action=action, day=day)
            return Execution(decision_id=case_ref, idempotency_key=key,
                             status="skipped_duplicate", cost_incurred=0.0,
                             reversal_path="n/a")

        self._ledger.record_idempotency_key(key, {
            "case_ref": case_ref, "action": action, "attempt_n": attempt_n,
            "day": day, "correlation_id": correlation_id,
        })

        receipt = self._dispatch(event, case_ref, action, day, key,
                                 correlation_id, send_hour, reason, priority)

        if not receipt.accepted:
            log.error("execution.rejected", action=action, day=day, detail=receipt.detail)
            return Execution(decision_id=case_ref, idempotency_key=key,
                             status="rejected", cost_incurred=0.0, reversal_path="n/a")

        log.info("execution.completed", action=action, day=day,
                 reference=receipt.reference, cost=round(cost, 2))
        return Execution(decision_id=case_ref, idempotency_key=key, status="executed",
                         cost_incurred=cost,
                         reversal_path=REVERSAL_PATHS.get(action, "n/a"))

    def _dispatch(self, event, case_ref, action, day, key, correlation_id,
                  send_hour, reason, priority):
        if action in config.RETRY_ACTIONS:
            return self._gateway.submit_retry(RetryRequest(
                idempotency_key=key, case_ref=case_ref,
                customer_ref=event.customer_id, action=action,
                amount=event.amount, currency=event.currency,
                requested_day=day, correlation_id=correlation_id,
            ))

        # Both internal actions are tasks for a colleague, not customer contact,
        # so they leave through the work queue rather than the channel.
        if action in config.INTERNAL_ACTIONS:
            return self._work_queue.enqueue(WorkItemRequest(
                idempotency_key=key, case_ref=case_ref,
                customer_ref=event.customer_id, action=action,
                reason=reason or "policy selected human escalation",
                amount=event.amount, currency=event.currency,
                priority=priority, requested_day=day, correlation_id=correlation_id,
            ))

        return self._channel.send(MessageRequest(
            idempotency_key=key, case_ref=case_ref,
            customer_ref=event.customer_id, action=action,
            channel=ACTION_CHANNEL.get(action, "email"),
            amount=event.amount, currency=event.currency,
            send_day=day, send_hour=send_hour,
            correlation_id=correlation_id,
        ))
