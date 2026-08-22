from dataclasses import dataclass, field
from typing import List, Tuple

from .. import config


@dataclass
class GateResult:
    survivors: List[str]
    blocked: List[Tuple[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    force_human_approval: bool = False
    disputed: bool = False
    send_hour: int = config.AGENT_SEND_HOUR


def in_quiet_hours(hour):
    start, end = config.QUIET_HOURS
    return hour >= start or hour < end


def apply_constraints(event, live, actions, day, time_shift=True):
    """The hard, deterministic gate. Runs BEFORE ranking -- nothing
    downstream ever sees a candidate this function has blocked.

    Caps are checked against `live`, which accumulates as the agent acts, so
    "max 4 contacts / 14 days" binds against this run's own touches rather
    than a snapshot frozen at ingest.

    `time_shift` models the difference between a scheduler that picks a legal
    send hour (the agent) and one that fires at a fixed slot regardless (the
    baseline). Config validation guarantees AGENT_SEND_HOUR sits outside
    quiet hours, so time-shifting is a deferral, never a violation.
    """
    customer = event.customer
    blocked = []
    notes = []
    force_human = False

    send_hour = config.AGENT_SEND_HOUR if time_shift else customer.local_hour

    if customer.disputed:
        notes.append("dispute_filed: automated activity halted, mandatory human review")
        for a in actions:
            if a not in ("no_action", "human_escalation"):
                blocked.append((a, "dispute_filed"))
        return GateResult(
            survivors=["no_action", "human_escalation"], blocked=blocked,
            notes=notes, disputed=True, send_hour=send_hour,
        )

    if time_shift and in_quiet_hours(customer.local_hour):
        notes.append(f"quiet_hours_timeshifted: naive slot {customer.local_hour:02d}:00 "
                     f"-> {send_hour:02d}:00 local")

    survivors = []
    for a in actions:
        if a in ("no_action", "write_off"):
            survivors.append(a)
            continue

        is_contact = a in config.CUSTOMER_CONTACT_ACTIONS

        if customer.opted_out and is_contact:
            blocked.append((a, "opted_out"))
            continue

        # human_escalation is an internal task: it reaches a colleague, not
        # the customer, so neither quiet hours nor the contact cap apply.
        if is_contact and in_quiet_hours(send_hour):
            blocked.append((a, "quiet_hours"))
            continue

        if is_contact and live.total_contacts >= config.MAX_CONTACTS_PER_WINDOW:
            blocked.append((a, "max_contacts_exceeded"))
            continue

        if a in config.RETRY_ACTIONS:
            if live.retries_used >= config.MAX_RETRIES:
                blocked.append((a, "max_retries_exceeded"))
                continue
            if live.retries_used >= config.NETWORK_RETRY_CAP:
                blocked.append((a, "network_retry_cap"))
                continue

        if a in config.CONCESSION_ACTIONS and event.amount > config.CONCESSION_CEILING:
            blocked.append((a, "above_concession_ceiling"))
            force_human = True
            continue

        survivors.append(a)

    return GateResult(
        survivors=survivors, blocked=blocked, notes=notes,
        force_human_approval=force_human, send_hour=send_hour,
    )
