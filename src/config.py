"""Tunable constants for the recovery policy engine.

Numbers are illustrative and shaped to published dunning/decline-code
behaviour, not fitted to a real book. Change them here, nowhere else.
"""

import math
import random

SEED_DEFAULT = 42

# ---------------------------------------------------------------- clock ----
HORIZON_DAYS = 14
DECISION_CADENCE_DAYS = 3        # agent re-evaluates every N days
RESPONSE_DECAY = [0.50, 0.25, 0.15, 0.10]   # P(action resolves on day sent+k)
REPEAT_DECAY = 0.45              # each repeat of the SAME action multiplies its uplift

# ----------------------------------------------------------- true causes ----
# What actually went wrong. The customer never tells us this directly; we
# observe a decline code, which is a noisy emission of it (see EMISSION).
TRUE_ROOT_CAUSES = [
    "insufficient_funds",
    "expired_card",
    "issuer_unavailable",
    "3ds_abandon",
    "fraud_suspected",
    "velocity_block",
]

CAUSE_PRIOR = {
    "insufficient_funds": 0.34,
    "expired_card": 0.20,
    "issuer_unavailable": 0.12,
    "3ds_abandon": 0.18,
    "fraud_suspected": 0.06,
    "velocity_block": 0.10,
}

# P(observed decline code | true cause). `do_not_honor` and `generic_decline`
# are the genuinely ambiguous ones -- several distinct causes emit them, which
# is what makes the diagnoser's posterior non-degenerate and its confidence real.
EMISSION = {
    "insufficient_funds": {"insufficient_funds": 0.75, "do_not_honor": 0.20, "generic_decline": 0.05},
    "expired_card":       {"expired_card": 0.90, "generic_decline": 0.10},
    "issuer_unavailable": {"issuer_unavailable": 0.85, "generic_decline": 0.15},
    "3ds_abandon":        {"3ds_abandon": 0.95, "generic_decline": 0.05},
    "fraud_suspected":    {"do_not_honor": 0.70, "generic_decline": 0.30},
    "velocity_block":     {"do_not_honor": 0.60, "generic_decline": 0.40},
}

OBSERVED_CODES = [
    "insufficient_funds", "expired_card", "issuer_unavailable",
    "3ds_abandon", "do_not_honor", "generic_decline",
]

# ------------------------------------------------------- self-cure hazard ----
# Daily hazard: P(customer pays on their own on day d | not yet cured).
# This is the heart of the temporal model -- a cure DAY is sampled, so an
# intervention genuinely races the cure instead of being told the answer up front.
CURE_HAZARD = {
    # payday spikes around day 5 and day 12
    "insufficient_funds": [0.010, 0.015, 0.020, 0.030, 0.050, 0.120, 0.080,
                           0.030, 0.020, 0.020, 0.020, 0.030, 0.100, 0.050],
    # a dead card does not resurrect itself
    "expired_card":       [0.004] * 14,
    # issuer outage clears quickly -- front-loaded
    "issuer_unavailable": [0.060, 0.080, 0.050, 0.030, 0.020, 0.010, 0.010,
                           0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005],
    # some customers just re-attempt checkout themselves, early
    "3ds_abandon":        [0.050, 0.040, 0.025, 0.015, 0.010, 0.005, 0.005,
                           0.003, 0.003, 0.002, 0.002, 0.002, 0.002, 0.002],
    "fraud_suspected":    [0.0015] * 14,
    # velocity block lifts after a few days
    "velocity_block":     [0.005, 0.010, 0.030, 0.050, 0.040, 0.020, 0.010,
                           0.008, 0.005, 0.005, 0.004, 0.004, 0.003, 0.003],
}


def _cure_total(hazard):
    return 1.0 - math.prod(1.0 - h for h in hazard)


# P(customer self-cures at some point inside the horizon). The ranker needs
# this: incremental value only accrues on customers who would NOT have paid.
CURE_TOTAL = {cause: _cure_total(h) for cause, h in CURE_HAZARD.items()}


def _survival_table():
    """SURVIVAL_FROM_DAY[cause][d] = P(never self-cures between day d and the
    horizon | still unpaid on day d).

    This is the survival-weighted version of "would they have paid anyway",
    and it is what stops the agent front-running the cure. A static
    P(self_cure) says an insufficient_funds customer is a 45% self-curer on
    every day alike. The truth is that on day 0 the payday spike is still
    ahead of them, so acting is mostly wasted; by day 9 that spike has passed
    and whoever is still unpaid is a genuine non-payer, so acting is worth
    real money. Waiting therefore wins on its own arithmetic -- no separate
    timing component required.
    """
    table = {}
    for cause, hazard in CURE_HAZARD.items():
        row = []
        for day in range(HORIZON_DAYS + 1):
            p = 1.0
            for k in range(min(day, len(hazard)), len(hazard)):
                p *= (1.0 - hazard[k])
            row.append(p)
        table[cause] = row
    return table


SURVIVAL_FROM_DAY = _survival_table()


def survival_between(cause, start, end):
    """P(still unpaid on day `end` | unpaid on day `start`)."""
    hazard = CURE_HAZARD[cause]
    p = 1.0
    for k in range(max(0, start), min(end, len(hazard))):
        p *= (1.0 - hazard[k])
    return p

# P(an action sent on day d resolves before the horizon closes). Acting late
# buys a better survival term but risks running out of clock -- this is the
# counterweight that stops the ranker deferring forever.
RESOLUTION_PROB_BY_DAY = [
    sum(w for k, w in enumerate(RESPONSE_DECAY) if day + k <= HORIZON_DAYS)
    for day in range(HORIZON_DAYS + 1)
]

# ------------------------------------------------------------ model error ----
# THE TABLES ABOVE AND BELOW ARE THE ENGINE'S *BELIEFS*, NOT GROUND TRUTH.
#
# Until this existed, the simulated world resolved outcomes by reading the very
# same ACTION_UPLIFT and CURE_HAZARD the ranker prices with -- so the agent did
# not estimate the outcome model, it *had* it, exactly, for free. Every reported
# uplift was therefore an upper bound available only to an oracle, and the
# headline measured "how well does a policy do when its beliefs are correct by
# construction" rather than "how well does this policy decide". No real dunning
# system knows these numbers.
#
# MODEL_ERROR is the sigma of a lognormal multiplicative gap between belief and
# truth. 0.0 reproduces the oracle case (kept as a reference upper bound);
# 0.25 is a plausible well-calibrated shop; 0.50 is a team guessing from
# published benchmarks -- which is exactly how these constants were set.
# MODEL_BIAS is the other, more dangerous half. MODEL_ERROR is symmetric
# scatter, which mostly preserves the ORDER of actions and so barely moves a
# ranker -- cells that jitter up help as much as cells that jitter down. A team
# setting these constants from published benchmarks does not make symmetric
# errors: it makes systematically OPTIMISTIC ones. MODEL_BIAS scales every true
# uplift, so 0.7 means interventions really work 30% less often than believed.
MODEL_ERROR_DEFAULT = 0.0
MODEL_BIAS_DEFAULT = 1.0


def build_world_parameters(model_error, seed, model_bias=1.0):
    """The TRUE parameters the world runs on, as distinct from engine belief.

    Returns (uplift, hazard) perturbed away from the engine's tables. Keyed on
    `seed`, so a sweep samples over model errors as well as over customers --
    a single perturbation could otherwise be a lucky or unlucky draw.
    """
    if model_error <= 0.0 and model_bias == 1.0:
        return ({c: dict(r) for c, r in ACTION_UPLIFT.items()},
                {c: list(h) for c, h in CURE_HAZARD.items()})

    rng = random.Random(f"world:{seed}:{model_error}:{model_bias}")

    def jitter(p, bias=1.0):
        scatter = math.exp(rng.gauss(0.0, model_error)) if model_error > 0.0 else 1.0
        return min(1.0, max(0.0, p * bias * scatter))

    # Bias applies to intervention effectiveness only. The self-cure hazard is
    # the world's own behaviour, not something our actions cause, so a belief
    # that our nudges work well says nothing about how often customers pay
    # unprompted -- biasing both would conflate two separate errors.
    return ({c: {a: jitter(u, model_bias) for a, u in row.items()}
             for c, row in ACTION_UPLIFT.items()},
            {c: [jitter(h) for h in row] for c, row in CURE_HAZARD.items()})


# ----------------------------------------------------------------- actions ----
# P(this action causes recovery | customer was NOT going to self-cure).
# An action absent from a cause's dict has zero uplift for that cause.
ACTION_UPLIFT = {
    "insufficient_funds": {
        "retry_scheduled": 0.22,     # timed near payday
        "retry_now": 0.05,
        "sms_nudge": 0.08,
        "whatsapp_nudge": 0.08,
        "installment_offer": 0.18,
        "human_escalation": 0.06,
    },
    "expired_card": {
        "card_update_prompt": 0.55,
        "sms_nudge": 0.10,
        "email_nudge": 0.08,
        "human_escalation": 0.12,
    },
    "issuer_unavailable": {
        "retry_scheduled": 0.40,
        "retry_now": 0.18,
    },
    "3ds_abandon": {
        "reattempt_link": 0.45,
        "sms_nudge": 0.12,
        "email_nudge": 0.09,
    },
    "fraud_suspected": {
        "retry_now": 0.01,
        "retry_scheduled": 0.01,
        "human_escalation": 0.05,    # manual review can clear a false positive
    },
    "velocity_block": {
        "retry_scheduled": 0.32,
        "retry_now": 0.06,
        "human_escalation": 0.08,
    },
}

# Expected penalty as a FRACTION OF AMOUNT for taking an action when this is
# the true cause. This is what makes marginalising over the posterior bite:
# hammering retries at a genuine fraud block invites chargebacks and network
# fines, so an action that looks great under one cause is punished under another.
ACTION_RISK = {
    "fraud_suspected": {
        "retry_now": 0.060,
        "retry_scheduled": 0.050,
        "card_update_prompt": 0.020,
        "sms_nudge": 0.010,
        "whatsapp_nudge": 0.010,
        "reattempt_link": 0.025,
    },
    "velocity_block": {
        "retry_now": 0.010,
    },
}

CONTACT_ACTIONS = {
    "sms_nudge", "whatsapp_nudge", "email_nudge",
    "card_update_prompt", "reattempt_link",
}
RETRY_ACTIONS = {"retry_now", "retry_scheduled"}
CONCESSION_ACTIONS = {"installment_offer", "discount_offer"}
# Tasks that reach a colleague, not the customer. `concession_approval` is
# raised when an offer exceeds the ceiling: the gate blocks the offer and the
# case stops for a person to look at, rather than the ranker quietly
# substituting the next-best automated action and carrying on.
# `promise_followup` is raised by the promise tracker when a commitment made to
# a human is not honoured by its due day -- see engine/promise_tracker.py. It is
# never a candidate action (no cause emits it in ACTION_UPLIFT), so the ranker
# cannot choose it; only the tracker raises it.
INTERNAL_ACTIONS = {"human_escalation", "concession_approval", "promise_followup"}

# Anything that actually reaches the customer, and therefore consumes their
# contact budget and respects quiet hours. A concession offer is delivered as
# a message, so it belongs here -- leaving it out lets the ranker spam
# offers for free, because no cap ever applies to them.
CUSTOMER_CONTACT_ACTIONS = CONTACT_ACTIONS | CONCESSION_ACTIONS

# ------------------------------------------------------------------- costs ----
RETRY_FEE = 8.0
CONTACT_COST = {
    "sms_nudge": 1.5,
    "whatsapp_nudge": 1.0,
    "email_nudge": 0.2,
    "card_update_prompt": 0.5,
    "reattempt_link": 0.3,
    "installment_offer": 0.2,        # delivered by email
    "discount_offer": 0.2,
}
ESCALATION_COST = 120.0              # a human's time, not a customer contact
CONCESSION_COST_RATE = {
    "installment_offer": 0.03,
    "discount_offer": 0.10,
}
CHURN_RISK_COST_PER_PRIOR_CONTACT = 4.0

# Cost of leaving a balance outstanding one more day, as a fraction of it:
# cost of capital plus the churn hazard that grows while a subscription sits
# unpaid. Without this term, waiting weakly dominates acting at every single
# decision point -- the recovery term is exactly neutral to delay, so the
# expected saving from a customer self-curing before we spend is never offset
# and the ranker procrastinates to the last day of the horizon.
DELAY_COST_PER_DAY_RATE = 0.0005

# ----------------------------------------------------------- constraint gate ----
MAX_CONTACTS_PER_WINDOW = 4
CONTACT_WINDOW_DAYS = 14
MAX_RETRIES = 3
NETWORK_RETRY_CAP = 4
QUIET_HOURS = (21, 8)                # 21:00-08:00 local: no contact actions
AGENT_SEND_HOUR = 10                 # agent time-shifts sends into an allowed slot
CONCESSION_CEILING = 5000.0
WRITE_OFF_THRESHOLD = 50.0

# Second gate, on top of the marginalised ranker: genuinely unsure AND a lot
# of money on the line -> a human looks at it.
LOW_CONFIDENCE_THRESHOLD = 0.55
HIGH_VALUE_AMOUNT = 8000.0

# ------------------------------------------------------- promise to pay ----
# A case handed to a person often produces a commitment -- "I will pay by
# Thursday".
#
# THE PROMISE DATE IS MODELLED, NOT OBSERVED. Nothing in this repo talks to a
# support agent, so there is no real disposition to read. In production the due
# date comes from the ticket the human closes. What is NOT modelled is the
# outcome: whether the money actually arrives by the due day is read from the
# gateway like any other settlement, so a promise genuinely can be kept or broken.
#
# The due day is not a flat constant. A commitment is only a real test once the
# customer has stopped being someone who might have paid unprompted, so the due
# day is the first day the REMAINING self-cure risk between then and the horizon
# falls to PROMISE_DUE_SELFCURE_FLOOR or below.
#
# Note the direction. The question is not "have many of them cured by now" --
# for an expired card the answer is never yes, and asking it that way pushes the
# due date to the far end of the horizon for exactly the customers who were
# never going to pay on their own. The question is "is there still a real chance
# they pay without us", and a dead card answers no on day zero. So expired cards
# and fraud holds fall due early; insufficient funds, where the payday spike is
# genuine, falls due late.
#
# Crucially this is computed from the DIAGNOSIS POSTERIOR, never the true cause
# -- see promise_tracker.due_day_from_belief. Same survival model that already
# decides every other timing question in the engine.
PROMISE_DUE_SELFCURE_FLOOR = 0.10
PROMISE_MIN_DAYS = 2                 # nobody promises to pay in zero days
PROMISE_GRACE_DAYS = 1               # wait this long past due before calling it broken
# Chasing a broken promise is a second human touch, and costs like one.
PROMISE_FOLLOWUP_COST = ESCALATION_COST
# After this many broken promises, stop offering the lever to that customer.
# Mirrors the contact and retry caps: a serial promise-breaker is not somebody
# to keep taking commitments from. NOTE: the synthetic generator gives every
# event a distinct customer_id, so this cap never binds in the demo batch. It is
# implemented and unit-tested for the production case, where one customer has
# many failed payments -- it is not doing work in any number reported here.
MAX_BROKEN_PROMISES = 2

# Causes below this posterior weight are not used to seed candidate actions
# (they are still priced in the marginalisation).
CANDIDATE_POSTERIOR_FLOOR = 0.05


# ------------------------------------------------------------- validation ----
ALL_ACTIONS = (
    CONTACT_ACTIONS | RETRY_ACTIONS | CONCESSION_ACTIONS | INTERNAL_ACTIONS
    | {"no_action", "write_off"}
)


def validate():
    """Fail loudly at startup on any inconsistent constant.

    Every number below feeds a reported metric. A missing hazard row or an
    uplift keyed to a typo'd action name would not crash -- it would silently
    read as 0.0 and quietly bias the results. That is the failure mode this
    function exists to prevent, so it raises rather than defaulting.
    """
    from .errors import ConfigError

    problems = []

    def _is_prob(x):
        return isinstance(x, (int, float)) and 0.0 <= x <= 1.0

    # -- clock
    if HORIZON_DAYS <= 0:
        problems.append(f"HORIZON_DAYS must be positive, got {HORIZON_DAYS}")
    if DECISION_CADENCE_DAYS <= 0:
        problems.append(f"DECISION_CADENCE_DAYS must be positive, got {DECISION_CADENCE_DAYS}")
    if not RESPONSE_DECAY or not all(_is_prob(w) for w in RESPONSE_DECAY):
        problems.append("RESPONSE_DECAY must be a non-empty list of probabilities")
    elif abs(sum(RESPONSE_DECAY) - 1.0) > 1e-9:
        problems.append(f"RESPONSE_DECAY must sum to 1.0, got {sum(RESPONSE_DECAY)}")
    if not _is_prob(REPEAT_DECAY):
        problems.append(f"REPEAT_DECAY must be in [0,1], got {REPEAT_DECAY}")

    # -- causes and priors
    if set(CAUSE_PRIOR) != set(TRUE_ROOT_CAUSES):
        problems.append("CAUSE_PRIOR keys must match TRUE_ROOT_CAUSES exactly")
    if abs(sum(CAUSE_PRIOR.values()) - 1.0) > 1e-9:
        problems.append(f"CAUSE_PRIOR must sum to 1.0, got {sum(CAUSE_PRIOR.values())}")
    for cause, p in CAUSE_PRIOR.items():
        if not _is_prob(p):
            problems.append(f"CAUSE_PRIOR[{cause}] must be in [0,1], got {p}")

    # -- emission matrix
    if set(EMISSION) != set(TRUE_ROOT_CAUSES):
        problems.append("EMISSION must have exactly one row per true root cause")
    for cause, row in EMISSION.items():
        if abs(sum(row.values()) - 1.0) > 1e-9:
            problems.append(f"EMISSION[{cause}] must sum to 1.0, got {sum(row.values())}")
        for code, p in row.items():
            if code not in OBSERVED_CODES:
                problems.append(f"EMISSION[{cause}] emits unknown code '{code}'")
            if not _is_prob(p):
                problems.append(f"EMISSION[{cause}][{code}] must be in [0,1], got {p}")
    emitted = {c for row in EMISSION.values() for c in row}
    for code in OBSERVED_CODES:
        if code not in emitted:
            problems.append(f"OBSERVED_CODES lists '{code}' but no cause ever emits it")

    # -- hazards
    if set(CURE_HAZARD) != set(TRUE_ROOT_CAUSES):
        problems.append("CURE_HAZARD must have exactly one row per true root cause")
    for cause, hazard in CURE_HAZARD.items():
        if len(hazard) != HORIZON_DAYS:
            problems.append(
                f"CURE_HAZARD[{cause}] has {len(hazard)} daily rates, expected {HORIZON_DAYS}"
            )
        for d, h in enumerate(hazard):
            if not _is_prob(h):
                problems.append(f"CURE_HAZARD[{cause}][day {d}] must be in [0,1], got {h}")

    # -- uplift / risk tables
    if set(ACTION_UPLIFT) != set(TRUE_ROOT_CAUSES):
        problems.append("ACTION_UPLIFT must have exactly one row per true root cause")
    for cause, row in ACTION_UPLIFT.items():
        for action, u in row.items():
            if action not in ALL_ACTIONS:
                problems.append(f"ACTION_UPLIFT[{cause}] references unknown action '{action}'")
            if not _is_prob(u):
                problems.append(f"ACTION_UPLIFT[{cause}][{action}] must be in [0,1], got {u}")
    for cause, row in ACTION_RISK.items():
        if cause not in TRUE_ROOT_CAUSES:
            problems.append(f"ACTION_RISK references unknown cause '{cause}'")
        for action, r in row.items():
            if action not in ALL_ACTIONS:
                problems.append(f"ACTION_RISK[{cause}] references unknown action '{action}'")
            if not _is_prob(r):
                problems.append(f"ACTION_RISK[{cause}][{action}] must be in [0,1], got {r}")

    # -- costs: every dispatchable action must be priceable
    for action in CUSTOMER_CONTACT_ACTIONS:
        if action not in CONTACT_COST:
            problems.append(f"CONTACT_COST is missing an entry for customer-facing action '{action}'")
    if ESCALATION_COST < 0:
        problems.append(f"ESCALATION_COST must be non-negative, got {ESCALATION_COST}")
    overlap = CUSTOMER_CONTACT_ACTIONS & (RETRY_ACTIONS | INTERNAL_ACTIONS)
    if overlap:
        problems.append(f"action(s) classified in conflicting groups: {sorted(overlap)}")
    for action in CONCESSION_ACTIONS:
        if action not in CONCESSION_COST_RATE:
            problems.append(f"CONCESSION_COST_RATE is missing an entry for '{action}'")
    if RETRY_FEE < 0:
        problems.append(f"RETRY_FEE must be non-negative, got {RETRY_FEE}")
    if not _is_prob(DELAY_COST_PER_DAY_RATE):
        problems.append(
            f"DELAY_COST_PER_DAY_RATE must be in [0,1], got {DELAY_COST_PER_DAY_RATE}")

    # -- gate thresholds
    if MAX_CONTACTS_PER_WINDOW < 0:
        problems.append("MAX_CONTACTS_PER_WINDOW must be non-negative")
    if MAX_RETRIES < 0:
        problems.append("MAX_RETRIES must be non-negative")
    if MAX_RETRIES > NETWORK_RETRY_CAP:
        problems.append(
            f"MAX_RETRIES ({MAX_RETRIES}) exceeds NETWORK_RETRY_CAP ({NETWORK_RETRY_CAP})"
        )
    start, end = QUIET_HOURS
    for label, hour in (("start", start), ("end", end)):
        if not (0 <= hour <= 23):
            problems.append(f"QUIET_HOURS {label} must be an hour 0-23, got {hour}")
    if not (0 <= AGENT_SEND_HOUR <= 23):
        problems.append(f"AGENT_SEND_HOUR must be 0-23, got {AGENT_SEND_HOUR}")
    if start <= AGENT_SEND_HOUR or AGENT_SEND_HOUR < end:
        problems.append(
            f"AGENT_SEND_HOUR ({AGENT_SEND_HOUR}) falls inside QUIET_HOURS {QUIET_HOURS}"
        )
    if CONCESSION_CEILING < 0:
        problems.append("CONCESSION_CEILING must be non-negative")
    if WRITE_OFF_THRESHOLD < 0:
        problems.append("WRITE_OFF_THRESHOLD must be non-negative")
    if not _is_prob(LOW_CONFIDENCE_THRESHOLD):
        problems.append("LOW_CONFIDENCE_THRESHOLD must be in [0,1]")
    if not _is_prob(CANDIDATE_POSTERIOR_FLOOR):
        problems.append("CANDIDATE_POSTERIOR_FLOOR must be in [0,1]")
    if HIGH_VALUE_AMOUNT < 0:
        problems.append("HIGH_VALUE_AMOUNT must be non-negative")

    # -- promise to pay
    if PROMISE_MIN_DAYS <= 0:
        problems.append(f"PROMISE_MIN_DAYS must be positive, got {PROMISE_MIN_DAYS}")
    if PROMISE_GRACE_DAYS < 0:
        problems.append(f"PROMISE_GRACE_DAYS must be non-negative, got {PROMISE_GRACE_DAYS}")
    if not _is_prob(PROMISE_DUE_SELFCURE_FLOOR):
        problems.append(
            f"PROMISE_DUE_SELFCURE_FLOOR must be in [0,1], got {PROMISE_DUE_SELFCURE_FLOOR}")
    # A promise nobody can ever check is worse than no promise at all: it would
    # report a 0% break rate purely because the clock ran out first.
    if PROMISE_MIN_DAYS + PROMISE_GRACE_DAYS > HORIZON_DAYS:
        problems.append(
            f"PROMISE_MIN_DAYS + PROMISE_GRACE_DAYS "
            f"({PROMISE_MIN_DAYS + PROMISE_GRACE_DAYS}) exceeds HORIZON_DAYS "
            f"({HORIZON_DAYS}): no promise could ever be checked"
        )
    if MAX_BROKEN_PROMISES < 0:
        problems.append(f"MAX_BROKEN_PROMISES must be non-negative, got {MAX_BROKEN_PROMISES}")
    if PROMISE_FOLLOWUP_COST < 0:
        problems.append(f"PROMISE_FOLLOWUP_COST must be non-negative, got {PROMISE_FOLLOWUP_COST}")
    if "promise_followup" not in INTERNAL_ACTIONS:
        problems.append("'promise_followup' must be an internal action: it reaches a "
                        "colleague, so it must not consume the customer's contact budget")
    for cause, row in ACTION_UPLIFT.items():
        if "promise_followup" in row:
            problems.append(
                f"ACTION_UPLIFT[{cause}] gives 'promise_followup' recovery uplift; chasing "
                "a broken promise is collections effort with no measured conversion, and "
                "crediting it would let the tracker manufacture recoveries"
            )

    if problems:
        raise ConfigError(
            "Invalid engine configuration -- refusing to start:\n  - "
            + "\n  - ".join(problems)
        )
