from .. import config
from ..models import LiveState

# Why the automated policy stepped back. Kept distinct so the ledger can tell a
# recovery escalation from a governance approval that never claimed any uplift.
STOP_REASONS = {
    "human_escalation": "escalated_to_human",
    "concession_approval": "awaiting_human_approval",
    # Raised by the promise tracker after the case has already stopped, never by
    # a policy -- no cause lists it in ACTION_UPLIFT, so the ranker cannot reach
    # it. Present so the mapping is total over INTERNAL_ACTIONS rather than
    # relying on that being true forever.
    "promise_followup": "promise_broken_followup",
}


class RecoveryOrchestrator:
    """Drives one case across the horizon.

    Depends only on ports and engine modules -- it cannot see the simulator,
    and has no way to learn the true root cause or the counterfactual cure
    day. It observes settlement the same way production would: by asking the
    gateway whether the money has arrived yet.
    """

    def __init__(self, gateway, executor, logger):
        self._gateway = gateway
        self._executor = executor
        self._log = logger

    def run_case(self, *, event, diagnosis, policy, arm, case_ref):
        correlation_id = case_ref
        log = self._log.bind(correlation_id=correlation_id, event_id=event.event_id, arm=arm)

        log.info("case.opened", amount=event.amount, currency=event.currency,
                 observed_code=event.observed_code,
                 diagnosis_top=diagnosis.top_cause,
                 diagnosis_confidence=round(diagnosis.confidence, 3))

        live = LiveState(prior_contacts=event.customer.prior_contacts_14d)
        touches = []
        blocked_all = []
        notes_all = []
        violations = []
        human_review = False
        actor = "n/a"
        total_cost = 0.0
        stop_reason = "horizon_reached"

        day = 0
        while day <= config.HORIZON_DAYS:
            state = self._gateway.get_payment_state(
                case_ref=case_ref, as_of_day=day, correlation_id=correlation_id)
            if state.settled:
                stop_reason = "payment_received"
                log.info("case.stopped", day=day, reason=stop_reason,
                         settled_on_day=state.settled_on_day)
                break

            decision = policy.decide(event, diagnosis, live, day)
            blocked_all.extend(f"{a}:{r}" for a, r in decision.blocked)
            notes_all.extend(decision.notes)
            violations.extend(f"day{day}:{v}" for v in decision.violations)
            human_review = human_review or decision.human_review
            if decision.actor != "n/a":
                actor = "human" if decision.actor == "human" or actor == "human" else decision.actor

            log.info("decision.made", day=day, action=decision.action,
                     expected_value=round(decision.expected_value, 2),
                     actor=decision.actor, rationale=decision.rationale,
                     blocked=len(decision.blocked))

            if decision.action == "write_off":
                stop_reason = "written_off"
                break

            if decision.action != "no_action":
                attempt_n = live.action_counts.get(decision.action, 0)
                cost = self._action_cost(event, decision.action, live)
                execution = self._executor.execute(
                    event=event, case_ref=case_ref, action=decision.action, day=day,
                    attempt_n=attempt_n, cost=cost, correlation_id=correlation_id,
                    send_hour=decision.send_hour, reason=decision.reason,
                    priority=decision.priority,
                )

                if execution.status == "executed":
                    total_cost += execution.cost_incurred
                    touches.append({
                        "day": day, "action": decision.action,
                        "expected_value": round(decision.expected_value, 2),
                        "cost": round(execution.cost_incurred, 2),
                        "send_hour": decision.send_hour,
                        "idempotency_key": execution.idempotency_key,
                        "candidates": decision.candidates[:6],
                    })
                    live.action_counts[decision.action] = attempt_n + 1
                    if decision.action in config.CUSTOMER_CONTACT_ACTIONS:
                        live.contacts_used += 1
                    if decision.action in config.RETRY_ACTIONS:
                        live.retries_used += 1

                    # Handing a case to a person ends the automated policy's
                    # involvement. Without this the loop re-escalates on every
                    # remaining decision day, raising duplicate tickets for one
                    # case and billing the agent's time over and over -- on a
                    # disputed balance that meant spending more than the debt.
                    if decision.action in config.INTERNAL_ACTIONS:
                        stop_reason = STOP_REASONS[decision.action]
                        log.info("case.stopped", day=day, reason=stop_reason)
                        break

            day += config.DECISION_CADENCE_DAYS

        final = self._gateway.get_payment_state(
            case_ref=case_ref, as_of_day=config.HORIZON_DAYS,
            correlation_id=correlation_id)

        record = {
            "correlation_id": correlation_id,
            "arm": arm,
            "event_id": event.event_id,
            "case_ref": case_ref,
            "customer_ref": event.customer_id,
            "amount_at_risk": round(event.amount, 2),
            "currency": event.currency,
            "observed_code": event.observed_code,
            "diagnosis_top_cause": diagnosis.top_cause,
            "diagnosis_confidence": round(diagnosis.confidence, 4),
            "diagnosis_posterior": {k: round(v, 4) for k, v in diagnosis.posterior.items()},
            "touches": touches,
            "n_touches": len(touches),
            "n_contacts": live.contacts_used,
            "n_retries": live.retries_used,
            "cost_incurred": round(total_cost, 2),
            "recovered": final.settled,
            "recovery_day": final.settled_on_day,
            "recovered_amount": round(event.amount, 2) if final.settled else 0.0,
            "stop_reason": stop_reason,
            "constraints_blocked": blocked_all,
            "constraints_blocked_count": len(blocked_all),
            "gate_notes": notes_all,
            "compliance_violations": violations,
            "compliance_violation_count": len(violations),
            "human_review": human_review,
            "actor": actor,
        }

        log.info("case.closed", recovered=final.settled,
                 recovery_day=final.settled_on_day, touches=len(touches),
                 cost=round(total_cost, 2), stop_reason=stop_reason)
        return record

    @staticmethod
    def _action_cost(event, action, live):
        cost = 0.0
        if action in config.RETRY_ACTIONS:
            cost += config.RETRY_FEE
        if action in config.CUSTOMER_CONTACT_ACTIONS:
            cost += config.CONTACT_COST.get(action, 0.0)
            cost += live.total_contacts * config.CHURN_RISK_COST_PER_PRIOR_CONTACT
        if action in config.INTERNAL_ACTIONS:
            cost += config.ESCALATION_COST
        if action in config.CONCESSION_ACTIONS:
            cost += config.CONCESSION_COST_RATE.get(action, 0.0) * event.amount
        return cost
