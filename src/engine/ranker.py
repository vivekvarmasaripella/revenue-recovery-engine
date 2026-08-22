from .. import config
from ..models import Candidate


def _direct_cost(event, action, live):
    """Costs that do not depend on which cause is true."""
    cost = 0.0
    breakdown = {}

    if action in config.RETRY_ACTIONS:
        cost += config.RETRY_FEE
        breakdown["retry_fee"] = config.RETRY_FEE

    if action in config.CUSTOMER_CONTACT_ACTIONS:
        c = config.CONTACT_COST.get(action, 0.0)
        cost += c
        breakdown["contact_cost"] = c

        churn = live.total_contacts * config.CHURN_RISK_COST_PER_PRIOR_CONTACT
        if churn:
            cost += churn
            breakdown["churn_risk_cost"] = churn

    if action in config.INTERNAL_ACTIONS:
        cost += config.ESCALATION_COST
        breakdown["escalation_cost"] = config.ESCALATION_COST

    if action in config.CONCESSION_ACTIONS:
        c = config.CONCESSION_COST_RATE.get(action, 0.0) * event.amount
        cost += c
        breakdown["concession_cost"] = c

    return cost, breakdown


def value_under_cause(event, cause, action, live, day):
    """Net value of an action ASSUMING this cause is the true one.

        uplift * P(survives to horizon unpaid) * P(resolves in time) * amount
          -  risk * amount

    The survival factor is the whole incremental-vs-gross argument in one
    term: money the customer was going to pay anyway is not ours to claim.
    It is conditioned on the CURRENT day, not the whole horizon, which is
    what makes waiting a first-class option -- see config._survival_table.

    Risk is the expected chargeback/fine penalty for taking this action when
    this cause is true, and is what punishes an action that looks excellent
    under one hypothesis and is harmful under another.
    """
    uplift = config.ACTION_UPLIFT.get(cause, {}).get(action, 0.0)
    repeats = live.action_counts.get(action, 0)
    effective = uplift * (config.REPEAT_DECAY ** repeats)

    clamped = max(0, min(day, config.HORIZON_DAYS))
    survives_unpaid = config.SURVIVAL_FROM_DAY[cause][clamped]
    resolves_in_time = config.RESOLUTION_PROB_BY_DAY[clamped]

    gain = effective * survives_unpaid * resolves_in_time * event.amount
    risk = config.ACTION_RISK.get(cause, {}).get(action, 0.0) * event.amount
    return gain - risk


def price_action(event, posterior, action, live, day):
    """Expected net value MARGINALISED over the diagnosis posterior.

        E[net_value(action)] = sum_c  P(c | code) * value_under_cause(c, action)
                               - direct costs

    This is stronger than thresholding confidence and routing: it scores the
    same action against every plausible cause, weighted by belief, so
    conservative behaviour under uncertainty is produced automatically rather
    than bolted on. The demo line is "the agent isn't sure why this failed,
    so it picked the action that's least bad across all three possibilities."
    """
    if action in ("no_action", "write_off"):
        return Candidate(action=action, expected_value=0.0)

    per_cause = {}
    expected = 0.0
    for cause, weight in posterior.items():
        v = value_under_cause(event, cause, action, live, day)
        per_cause[cause] = round(v, 2)
        expected += weight * v

    cost, breakdown = _direct_cost(event, action, live)
    return Candidate(
        action=action,
        expected_value=expected - cost,
        per_cause=per_cause,
        cost_breakdown=breakdown,
    )


def option_value_of_waiting(event, posterior, actionable, live, day):
    """What the right to act LATER is worth, by one-step lookahead.

    Without this the engine only ever weighs "act now" against "do nothing
    forever", and since acting is usually worth something positive, it acts
    on day 0 every time -- front-running customers who were about to pay.

    Waiting is worth something for two compounding reasons:
      * survival rises with the day, so whoever is still unpaid later is a
        genuinely worse payer, and acting on them is worth more;
      * if they pay in the meantime the case closes and we spend NOTHING,
        which is the saving the wasted-spend metric measures.

    Scanning every remaining decision day, not just the next one: the value
    of waiting on an insufficient_funds case comes from skipping PAST the
    payday spike, which a one-step lookahead cannot see.

    The recovery term alone is exactly neutral to delay -- survival_between()
    times survival_from_day() telescopes back to survival_from_day(now) -- so
    without a delay cost, waiting would weakly dominate at every decision
    point and the ranker would procrastinate to the horizon. The two terms
    that actually decide it are the expected intervention cost SAVED when a
    customer cures before we spend, against DELAY_COST_PER_DAY_RATE.
    """
    if not actionable:
        return 0.0

    best_option = 0.0
    for future_day in range(day + config.DECISION_CADENCE_DAYS,
                            config.HORIZON_DAYS + 1,
                            config.DECISION_CADENCE_DAYS):
        best_then = max(
            (price_action(event, posterior, a, live, future_day).expected_value
             for a in actionable),
            default=0.0,
        )
        if best_then <= 0.0:
            continue

        p_still_unpaid = sum(
            weight * config.survival_between(cause, day, future_day)
            for cause, weight in posterior.items()
        )
        delay_cost = (config.DELAY_COST_PER_DAY_RATE
                      * (future_day - day) * event.amount)
        best_option = max(best_option, p_still_unpaid * best_then - delay_cost)

    return max(0.0, best_option)


def rank(event, posterior, surviving_actions, live, day):
    """argmax expected net value, where doing nothing is a real option.

    `write_off` stays pinned at 0.0. `no_action` is priced at the option
    value of waiting, so an action is chosen only when acting TODAY beats
    holding on for the next decision day.
    """
    actionable = [a for a in surviving_actions if a not in ("no_action", "write_off")]
    wait_value = option_value_of_waiting(event, posterior, actionable, live, day)

    priced = []
    for action in surviving_actions:
        candidate = price_action(event, posterior, action, live, day)
        if action == "no_action":
            candidate.expected_value = wait_value
            candidate.per_cause = {"__option_value_of_waiting__": round(wait_value, 2)}
        priced.append(candidate)

    priced.sort(key=lambda c: c.expected_value, reverse=True)
    return priced[0], priced
