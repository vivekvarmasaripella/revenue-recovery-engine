"""MessageChannel backed by SimulatedWorld. Swap for Twilio / SES / Gupshup."""

from ...ports.message_channel import DeliveryReceipt, MessageChannel

SUPPORTED = frozenset({"sms", "whatsapp", "email", "hosted_link"})


class SimulatedMessageChannel(MessageChannel):
    def __init__(self, world):
        self._world = world
        self._seen = {}

    def supported_channels(self):
        return SUPPORTED

    def send(self, request):
        if request.idempotency_key in self._seen:
            return self._seen[request.idempotency_key]

        if request.channel not in SUPPORTED:
            return DeliveryReceipt(accepted=False, reference="",
                                   detail=f"unsupported channel '{request.channel}'")

        self._world.apply_intervention(request.case_ref, request.action, request.send_day)
        receipt = DeliveryReceipt(
            accepted=True,
            reference=f"sim_msg_{request.idempotency_key[:12]}",
            detail=f"simulated {request.channel} at {request.send_hour:02d}:00 local",
        )
        self._seen[request.idempotency_key] = receipt
        return receipt
