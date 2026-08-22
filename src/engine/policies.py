from dataclasses import dataclass, field
from typing import List, Tuple

from .. import config
from . import candidates as candidates_mod, constraints, ranker


@dataclass
class PolicyDecision:
    action: str
    expected_value: float = 0.0
    candidates: List[dict] = field(default_factory=list)
    blocked: List[Tuple[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    actor: str = "agent"
    human_review: bool = False
    violations: List[str] = field(default_factory=list)
    send_hour: int = config.AGENT_SEND_HOUR
    rationale: str = ""
    reason: str = ""
    priority: str = "normal"


class ControlPolicy:
    """Pure holdout. Never acts, but runs on the IDENTICAL clock as every
    other arm -- if control resolved instantly while the agent took 14 days,
    the uplift number would be comparing two different worlds.
    """
    name = "control"

    def decide(self, event, diagnosis, live, day):
        return PolicyDecision(action="no_action", actor="n/a",
                              rationale="holdout control: no intervention")


class BaselinePolicy:
    """Fixed retry-then-nudge schedule -- what an unsophisticated dunning
    tool does. No diagnosis, no net-value reasoning, and crucially no
    constraint gate: it fires at a fixed slot in the customer's local time
    and keeps going until the schedule runs out. Compliance violations it
    incurs are recorded rather than prevented, which is the point of the arm.
    """
    name = "baseline"

    SCHEDULE = {0: "retry_now", 3: "retry_now", 6: "retry_now",
                9: "email_nudge", 12: "email_nudge"}

    def decide(self, event, diagnosis, live, day):
        customer = event.customer
        action = self.SCHEDULE.get(day, "no_action")

        if action == "no_action":
            return PolicyDecision(action="no_action", rationale="not a scheduled touch day")

        # Even a dumb tool honours opt-out and an open dispute.
        if customer.opted_out or customer.disputed:
            return PolicyDecision(action="no_action",
                                  rationale="suppressed: opted out or dispute filed")

        violations = []
        if action in config.CUSTOMER_CONTACT_ACTIONS:
            if constraints.in_quiet_hours(customer.local_hour):
                violations.append("quiet_hours")
            if live.total_contacts >= config.MAX_CONTACTS_PER_WINDOW:
                violations.append("max_contacts_exceeded")
        if action in config.RETRY_ACTIONS and live.retries_used >= config.MAX_RETRIES:
            violations.append("max_retries_exceeded")

        return PolicyDecision(
            action=action, violations=violations, send_hour=customer.local_hour,
            rationale=f"fixed schedule slot day {day}",
        )


class AgentPolicy:
    """Diagnose -> generate candidates -> hard gate -> marginalised ranker."""
    name = "agent"

    def decide(self, event, diagnosis, live, day):
        raw = candidates_mod.generate_candidates(event, diagnosis)
        gate = constraints.apply_constraints(event, live, raw, day, time_shift=True)

        if gate.disputed:
            return PolicyDecision(
                action="human_escalation", expected_value=0.0,
                blocked=gate.blocked, notes=gate.notes, actor="human",
                human_review=True, send_hour=gate.send_hour, priority="high",
                rationale="dispute filed: halted automated activity, mandatory human review",
                reason="dispute or chargeback filed",
            )

        # Second gate, on top of the marginalisation: genuinely unsure AND a
        # lot of money on the line is a case for a person, not a policy.
        if (diagnosis.confidence < config.LOW_CONFIDENCE_THRESHOLD
                and event.amount >= config.HIGH_VALUE_AMOUNT):
            return PolicyDecision(
                action="human_escalation", expected_value=0.0,
                blocked=gate.blocked, notes=gate.notes + ["low_confidence_high_value"],
                actor="human", human_review=True, send_hour=gate.send_hour,
                priority="high",
                rationale=(f"diagnosis confidence {diagnosis.confidence:.2f} below "
                           f"{config.LOW_CONFIDENCE_THRESHOLD} on a high-value case"),
                reason=f"ambiguous diagnosis on {event.currency} {event.amount:,.2f}",
            )

        # A concession above the ceiling is not a licence to substitute the
        # next-best automated action and carry on -- that is the behaviour this
        # branch exists to stop. Raise a real approval task and hand the case
        # over, exactly as a dispute does.
        if gate.force_human_approval:
            return PolicyDecision(
                action="concession_approval", expected_value=0.0,
                blocked=gate.blocked, notes=gate.notes, actor="human",
                human_review=True, send_hour=gate.send_hour, priority="high",
                rationale=(f"concession above the {config.CONCESSION_CEILING:,.0f} "
                           f"ceiling: halted automated activity, approval task raised"),
                reason=(f"concession approval needed on {event.currency} "
                        f"{event.amount:,.2f} (ceiling {config.CONCESSION_CEILING:,.2f})"),
            )

        best, priced = ranker.rank(event, diagnosis.posterior, gate.survivors, live, day)

        actor = "human" if best.action == "human_escalation" else "agent"
        rationale = (f"argmax expected net value over {len(priced)} candidates, "
                     f"marginalised across {len(diagnosis.posterior)} candidate causes")

        return PolicyDecision(
            action=best.action,
            expected_value=best.expected_value,
            candidates=[{"action": c.action,
                         "expected_value": round(c.expected_value, 2),
                         "per_cause": c.per_cause} for c in priced],
            blocked=gate.blocked, notes=gate.notes, actor=actor,
            human_review=best.action == "human_escalation",
            send_hour=gate.send_hour, rationale=rationale,
            reason="policy selected human escalation",
        )
