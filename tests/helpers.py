from src.models import CustomerState, RevenueAtRiskEvent
from src.observability.logging import StructuredLogger


def make_event(true_cause="expired_card", observed_code=None, amount=1000.0,
               event_id="evt_test", **customer_kwargs):
    customer = CustomerState(customer_id="cust_test", **customer_kwargs)
    return RevenueAtRiskEvent(
        event_id=event_id, source="card_payment", customer_id=customer.customer_id,
        amount=amount, currency="INR", occurred_at="day_0",
        observed_code=observed_code or true_cause,
        true_root_cause=true_cause,
        raw_payload={"decline_code": observed_code or true_cause},
        customer=customer,
    )


def silent_logger():
    return StructuredLogger(enabled=False)
