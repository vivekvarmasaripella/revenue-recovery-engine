"""PaymentGateway backed by SimulatedWorld. Swap for a real processor adapter."""

from ...ports.payment_gateway import PaymentGateway, PaymentState, RetryReceipt


class SimulatedPaymentGateway(PaymentGateway):
    def __init__(self, world):
        self._world = world
        self._seen = {}

    def submit_retry(self, request):
        if request.idempotency_key in self._seen:
            # Port contract: replaying a key must not re-charge the customer.
            return self._seen[request.idempotency_key]

        self._world.apply_intervention(request.case_ref, request.action,
                                       request.requested_day)
        receipt = RetryReceipt(
            accepted=True,
            reference=f"sim_retry_{request.idempotency_key[:12]}",
            detail=f"simulated {request.action} on day {request.requested_day}",
        )
        self._seen[request.idempotency_key] = receipt
        return receipt

    def get_payment_state(self, *, case_ref, as_of_day, correlation_id):
        day = self._world.settlement_day(case_ref, as_of_day)
        return PaymentState(
            settled=day is not None,
            settled_on_day=day,
            reference=f"sim_case_{case_ref}",
        )
