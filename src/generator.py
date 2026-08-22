import random

from . import config
from .models import CustomerState, RevenueAtRiskEvent


def generate_events(n, seed):
    """Synthetic batch.

    Samples a TRUE root cause, then emits a noisy observed decline code from
    it via config.EMISSION. The policy only ever sees `observed_code`; the
    true cause is kept on the event purely so the simulator can resolve
    outcomes and so we can score diagnosis accuracy afterwards.
    """
    rng = random.Random(seed)
    causes = list(config.CAUSE_PRIOR.keys())
    weights = [config.CAUSE_PRIOR[c] for c in causes]

    events = []
    for i in range(n):
        true_cause = rng.choices(causes, weights=weights, k=1)[0]

        emission = config.EMISSION[true_cause]
        codes = list(emission.keys())
        code_weights = list(emission.values())
        observed_code = rng.choices(codes, weights=code_weights, k=1)[0]

        amount = round(rng.lognormvariate(mu=6.5, sigma=0.8), 2)
        amount = max(20.0, min(amount, 25000.0))

        customer = CustomerState(
            customer_id=f"cust_{i:05d}",
            opted_out=(rng.random() < 0.04),
            disputed=(rng.random() < 0.30 if true_cause == "fraud_suspected" else rng.random() < 0.015),
            prior_contacts_14d=rng.choice([0, 0, 0, 1, 1, 2]),
            local_hour=rng.randint(0, 23),
            ltv_tier="high" if rng.random() < 0.12 else "standard",
        )

        events.append(RevenueAtRiskEvent(
            event_id=f"evt_{i:05d}",
            source="subscription" if true_cause == "issuer_unavailable" else "card_payment",
            customer_id=customer.customer_id,
            amount=amount,
            currency="INR",
            occurred_at="day_0",
            observed_code=observed_code,
            true_root_cause=true_cause,
            raw_payload={"decline_code": observed_code},
            customer=customer,
        ))
    return events
