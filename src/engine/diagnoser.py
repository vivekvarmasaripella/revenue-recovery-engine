from .. import config
from ..models import Diagnosis


def posterior_over_causes(observed_code):
    """P(cause | observed code), by Bayes over the emission matrix.

        P(cause | code)  proportional to  P(code | cause) * P(cause)

    Clean codes (`expired_card`) collapse to a near-degenerate posterior.
    Ambiguous ones do not: `do_not_honor` is emitted by insufficient funds,
    an issuer fraud rule, AND a velocity block, so it lands around
    {funds .40, velocity .35, fraud .25} -- a real distribution, which is what
    makes the confidence number downstream mean something.
    """
    numerators = {}
    for cause, emission in config.EMISSION.items():
        p_code_given_cause = emission.get(observed_code, 0.0)
        if p_code_given_cause > 0.0:
            numerators[cause] = p_code_given_cause * config.CAUSE_PRIOR[cause]

    total = sum(numerators.values())
    if total <= 0.0:
        # Unrecognised code: fall back to the prior rather than inventing certainty.
        return dict(config.CAUSE_PRIOR)

    return {cause: v / total for cause, v in numerators.items()}


def diagnose(event):
    """Rule/Bayes diagnosis over the structured decline code.

    This is the seam an LLM diagnoser would plug into for genuinely
    unstructured input (B2B AR email replies, agent notes): it would return
    the same posterior shape, and everything downstream is unchanged.
    """
    posterior = posterior_over_causes(event.observed_code)
    top_cause = max(posterior, key=posterior.get)
    confidence = posterior[top_cause]

    return Diagnosis(
        event_id=event.event_id,
        posterior=posterior,
        top_cause=top_cause,
        confidence=confidence,
        evidence=f"decline_code={event.observed_code}",
        method="bayes_rule",
    )
