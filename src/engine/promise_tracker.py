"""Promise-to-pay: record a commitment, verify it, re-escalate when it breaks.

A case that reaches a person usually produces a commitment -- "I will pay by
Thursday". Before this module the engine had no memory of one: the ticket was
raised, the case stopped, and whether the money actually arrived was never
checked. A broken promise fell through silently, which is the single most
common way a collections process leaks revenue it had already half-recovered.

The loop here is deliberately small:

    record  ->  wait out the window  ->  ask the gateway  ->  kept | broken
                                                                     |
                                                     re-escalate, high priority

Two honesty notes, both of which matter for reading the numbers:

* **The due date is modelled, not observed.** Nothing in this repo talks to a
  support agent, so there is no real disposition to read; the promise is
  modelled as falling due when the customer stops being someone who might have
  paid anyway (see `due_day_from_belief`). In production that date comes off the
  ticket the human closed.
* **The outcome is not modelled.** Whether the money arrives by the due day is
  read from the gateway exactly like any other settlement, through the same
  port, with no access to the counterfactual. So a promise here can genuinely
  be kept or broken, and the break rate is a property of the world, not a
  number this module chose.

What the tracker is measured on is therefore NOT the keep rate -- that belongs
to the customers -- but the **break detection rate**: of the promises that were
broken, how many produced a follow-up task instead of being lost. That is the
leak this closes, and it is the number `metrics.summarize` reports.

Depends only on ports and engine modules, like everything else under
`src/engine/`. It cannot see the simulator and has no way to learn the true
root cause or the counterfactual cure day.
"""

from dataclasses import dataclass
from typing import Optional

from .. import config

FOLLOWUP_ACTION = "promise_followup"

# The promise columns of the ledger record, absent a promise. Written on every
# record whether or not the tracker ran, so the audit schema does not change
# shape depending on a CLI flag -- a reader should never have to ask which mode
# produced a line before it can parse it.
NULL_PROMISE_FIELDS = {
    "promise_status": None,
    "promise_due_day": None,
    "promise_check_day": None,
    "promise_followup_raised": False,
    "promise_followup_cost": 0.0,
    "promise_skipped_reason": None,
}


def due_day_from_belief(posterior, recorded_on_day):
    """The day a commitment falls due, priced off the same survival model as
    every other timing decision the engine makes.

    A flat "five days out" tests the payday spike rather than the customer on an
    insufficient-funds case, and waits for no reason on a dead card. Instead,
    walk forward from the handoff and stop on the first day the belief-weighted
    REMAINING self-cure risk has fallen to `PROMISE_DUE_SELFCURE_FLOOR`:

        remaining(d) = Σ_c P(c | code) · [1 − survival_between(c, d, horizon)]

    Note the direction. The question is not "have many of them cured by now" --
    an expired card never does, and asking it that way pushes the due date to
    the far end of the horizon for precisely the customers who were never going
    to pay unprompted. The question is "is there still a real chance they pay
    without us". A dead card answers no immediately, so its promise falls due
    early; insufficient funds, where the spike is genuine, falls due late.

    **Marginalised over the posterior, never the true cause.** The true cause is
    oracle data the policy is forbidden to see — using it here would reintroduce
    exactly the "beliefs correct by construction" defect the world-parameter
    separation exists to prevent, in a module nobody would think to check.
    A belief that never gets below the floor inside the horizon falls through to
    the last checkable day, which is right: there was no moment at which the
    customer stopped plausibly paying on their own, so the promise is tested as
    late as the clock allows.
    """
    earliest = recorded_on_day + config.PROMISE_MIN_DAYS
    latest = config.HORIZON_DAYS - config.PROMISE_GRACE_DAYS
    for day in range(earliest, latest + 1):
        remaining = sum(
            weight * (1.0 - config.survival_between(cause, day, config.HORIZON_DAYS))
            for cause, weight in posterior.items()
        )
        if remaining <= config.PROMISE_DUE_SELFCURE_FLOOR:
            return day
    return latest


@dataclass
class Promise:
    """One commitment, and what became of it."""
    case_ref: str
    customer_ref: str
    amount: float
    currency: str
    recorded_on_day: int
    due_day: int
    check_day: int                      # due day plus grace
    status: str = "open"                # open | kept | broken
    settled_on_day: Optional[int] = None
    followup_key: str = ""
    followup_cost: float = 0.0

    @property
    def followup_raised(self):
        return bool(self.followup_key)


class PromiseTracker:
    """Records promises against human-handled cases and settles them.

    Takes the `Executor` rather than the work queue directly, so a follow-up
    task inherits the same guarantees every other side effect gets: an
    idempotency key claimed in the ledger BEFORE dispatch, structured logging,
    and the port routing that sends internal actions to the work queue instead
    of the customer. Re-running a batch therefore cannot raise the same
    follow-up twice.
    """

    def __init__(self, gateway, executor, logger):
        self._gateway = gateway
        self._executor = executor
        self._log = logger
        self.promises = []
        self._broken_by_customer = {}

    # ---------------------------------------------------------- recording ----
    @staticmethod
    def observable(day):
        """Is there room on the batch clock to check a promise made on `day`?

        Recording a promise the horizon cannot outlast would guarantee a
        `broken` verdict for no reason other than the batch ending, which would
        make the break rate an artefact of the clock. Such cases get no promise
        and are counted separately as skipped.
        """
        return (day + config.PROMISE_MIN_DAYS
                + config.PROMISE_GRACE_DAYS) <= config.HORIZON_DAYS

    def broken_promise_count(self, customer_ref):
        return self._broken_by_customer.get(customer_ref, 0)

    def cap_reached(self, customer_ref):
        """Has this customer broken enough promises to stop offering the lever?

        The same shape as the contact and retry caps: a stopping rule that binds
        against accumulated behaviour rather than a snapshot. Taking a third
        commitment from someone who has broken two is not diligence, it is a way
        to keep a case open while nothing happens.
        """
        return self.broken_promise_count(customer_ref) >= config.MAX_BROKEN_PROMISES

    def record(self, *, case_ref, customer_ref, amount, currency, day,
               posterior, correlation_id):
        due_day = due_day_from_belief(posterior, day)
        promise = Promise(
            case_ref=case_ref, customer_ref=customer_ref, amount=amount,
            currency=currency, recorded_on_day=day, due_day=due_day,
            check_day=due_day + config.PROMISE_GRACE_DAYS,
        )
        self.promises.append(promise)
        self._log.bind(correlation_id=correlation_id).info(
            "promise.recorded", day=day, due_day=due_day,
            check_day=promise.check_day, amount=round(amount, 2))
        return promise

    # ----------------------------------------------------------- settling ----
    def settle(self, promise, *, event, correlation_id):
        """Ask the gateway whether the promise was honoured, and act on it.

        Settlement is read through the port, by any route -- our retry, a nudge
        the customer acted on, or them simply paying. The tracker deliberately
        cannot tell which, exactly as in production.
        """
        log = self._log.bind(correlation_id=correlation_id)
        state = self._gateway.get_payment_state(
            case_ref=promise.case_ref, as_of_day=promise.check_day,
            correlation_id=correlation_id)

        if state.settled:
            promise.status = "kept"
            promise.settled_on_day = state.settled_on_day
            log.info("promise.kept", due_day=promise.due_day,
                     settled_on_day=state.settled_on_day)
            return promise

        promise.status = "broken"
        self._broken_by_customer[promise.customer_ref] = (
            self.broken_promise_count(promise.customer_ref) + 1)
        log.info("promise.broken", due_day=promise.due_day,
                 check_day=promise.check_day,
                 broken_by_customer=self.broken_promise_count(promise.customer_ref))

        execution = self._executor.execute(
            event=event, case_ref=promise.case_ref, action=FOLLOWUP_ACTION,
            day=promise.check_day, attempt_n=0,
            cost=config.PROMISE_FOLLOWUP_COST, correlation_id=correlation_id,
            send_hour=config.AGENT_SEND_HOUR, priority="high",
            reason=(f"promise to pay broken: committed on day "
                    f"{promise.recorded_on_day} to settle {promise.currency} "
                    f"{promise.amount:,.2f} by day {promise.due_day}, unpaid at "
                    f"day {promise.check_day}"),
        )
        if execution.status == "executed":
            promise.followup_key = execution.idempotency_key
            promise.followup_cost = execution.cost_incurred
            log.info("promise.followup_raised", key=execution.idempotency_key,
                     cost=round(execution.cost_incurred, 2))
        else:
            # A duplicate claim on replay, or a queue that rejected the task.
            # Either way the promise stays `broken`; only the follow-up is absent,
            # and the detection-rate metric will show it.
            log.warn("promise.followup_not_raised", status=execution.status)
        return promise

    # ------------------------------------------------------------ attach ----
    def attach(self, record, *, event, case_ref, correlation_id):
        """Run the promise loop for one finished case and annotate its record.

        Every record gets the promise fields, present and null, so the reporting
        layer can read them uniformly whether or not the feature was enabled.
        """
        for field_name, default in NULL_PROMISE_FIELDS.items():
            record.setdefault(field_name, default)

        if not record.get("human_review"):
            return None

        handoffs = [t["day"] for t in record.get("touches", [])
                    if t["action"] in config.INTERNAL_ACTIONS]
        if not handoffs:
            # Flagged for review but never actually handed over -- no
            # conversation happened, so there is no commitment to record.
            record["promise_skipped_reason"] = "no_handoff_touch"
            return None

        day = handoffs[-1]
        if not self.observable(day):
            record["promise_skipped_reason"] = "insufficient_clock"
            return None

        if self.cap_reached(event.customer_id):
            record["promise_skipped_reason"] = "broken_promise_cap"
            self._log.bind(correlation_id=correlation_id).info(
                "promise.suppressed", customer_ref=event.customer_id,
                broken=self.broken_promise_count(event.customer_id))
            return None

        promise = self.record(
            case_ref=case_ref, customer_ref=event.customer_id,
            amount=event.amount, currency=event.currency, day=day,
            # The engine's BELIEF about the cause, off the record it just wrote
            # -- never the true cause, which the policy is not allowed to see.
            posterior=record["diagnosis_posterior"],
            correlation_id=correlation_id)
        self.settle(promise, event=event, correlation_id=correlation_id)

        record["promise_status"] = promise.status
        record["promise_due_day"] = promise.due_day
        record["promise_check_day"] = promise.check_day
        record["promise_followup_raised"] = promise.followup_raised
        record["promise_followup_cost"] = round(promise.followup_cost, 2)
        # Follow-up spend is real spend, so it joins the case's cost rather than
        # sitting in a side channel. This keeps the three-way spend partition in
        # metrics.summarize exact.
        if promise.followup_cost:
            before = record["cost_incurred"]
            record["cost_incurred"] = round(before + promise.followup_cost, 2)
            # The promise loop runs AFTER the orchestrator logged `case.closed`,
            # so that line already reported the pre-follow-up figure. Without
            # this, a case reconstructed from its correlation id shows a cost
            # the ledger disagrees with -- and reconciling the two is the whole
            # point of threading the id end to end.
            self._log.bind(correlation_id=correlation_id).info(
                "case.cost_revised", reason="promise_followup",
                was=round(before, 2), now=record["cost_incurred"])
        return promise

    # ----------------------------------------------------------- summary ----
    def summary(self):
        kept = sum(1 for p in self.promises if p.status == "kept")
        broken = sum(1 for p in self.promises if p.status == "broken")
        raised = sum(1 for p in self.promises if p.followup_raised)
        return {
            "recorded": len(self.promises),
            "kept": kept,
            "broken": broken,
            "reescalated": raised,
            # The number this feature is actually accountable for.
            "break_detection_rate": (raised / broken) if broken else 0.0,
            "followup_cost": round(sum(p.followup_cost for p in self.promises), 2),
        }
