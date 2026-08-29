"""MessageChannel backed by Razorpay Payment Links.

Implements the same port as `adapters/simulation/channel.py`. An outbound
recovery message and the thing the customer clicks to pay are one object at
Razorpay: `POST /payment_links` creates the hosted page AND notifies the
customer over SMS and/or email. So an engine action maps to one call:

    sms_nudge          ->  link, notify by sms
    email_nudge        ->  link, notify by email
    card_update_prompt ->  link, notify by both  (a hosted page outliving the message)
    reattempt_link     ->  link, notify by both
    installment_offer  ->  link, notify by email

INTEGRATION.md asks three things of a real channel, and this is where each lands:

* **Declare `supported_channels()` honestly.** WhatsApp is a separate Razorpay
  product, not a payment-link notify option, so it is NOT declared and
  `whatsapp_nudge` is declined with `accepted=False` rather than silently
  delivered as an SMS. The engine logs `execution.rejected` and moves on.
* **Be idempotent on `idempotency_key`.** Payment links have no idempotency
  header, but `reference_id` is unique-enforced server-side. Passing our key as
  the reference turns Razorpay's duplicate error into the idempotency guarantee:
  a replayed batch gets the existing link back instead of texting the customer
  twice.
* **Send at `request.send_hour` local to the customer.** This adapter *cannot*.
  Payment links notify on creation; there is no scheduled-send parameter. That
  is a real gap, not a rounding error -- the gate went to the trouble of
  time-shifting out of quiet hours and this adapter would undo it. So the send
  hour is enforced on OUR side: a request outside the allowed window is declined
  rather than delivered, and the caller is told why. A production deployment
  puts a scheduler in front of this instead.

Link lifetime is set past `HORIZON_DAYS`, because `config.RESPONSE_DECAY` models
a customer responding days after the send -- a link that expires first would
make that model wrong.
"""

import time

from ... import config
from ...ports.message_channel import DeliveryReceipt, MessageChannel
from .client import RazorpayError


def _in_quiet_hours(hour):
    """Deliberately duplicated from `engine.constraints` rather than imported.

    An adapter depending on engine internals would be the same layering
    violation as the reverse, just pointing the other way; adapters see ports
    and config only. Both readings derive from `config.QUIET_HOURS`, so they
    cannot drift apart on the thing that matters.
    """
    start, end = config.QUIET_HOURS
    return hour >= start or hour < end

# WhatsApp is deliberately absent -- see the module docstring.
SUPPORTED = frozenset({"sms", "email", "hosted_link"})

# Which notification switches Razorpay should flip, per engine action.
NOTIFY = {
    "sms_nudge": {"sms": True, "email": False},
    "email_nudge": {"sms": False, "email": True},
    "card_update_prompt": {"sms": True, "email": True},
    "reattempt_link": {"sms": True, "email": True},
    "installment_offer": {"sms": False, "email": True},
    "discount_offer": {"sms": False, "email": True},
}

DESCRIPTION = {
    "sms_nudge": "Complete your payment",
    "email_nudge": "Complete your payment",
    "card_update_prompt": "Update your card details to complete payment",
    "reattempt_link": "Finish your interrupted payment",
    "installment_offer": "Pay in instalments",
    "discount_offer": "Complete your payment",
}

# Seconds past case open before the hosted page stops working. Must outlast the
# response window the ranker prices with.
LINK_TTL_SECONDS = (config.HORIZON_DAYS + 7) * 24 * 3600


class RazorpayMessageChannel(MessageChannel):
    def __init__(self, client, customers=None, callback_url=None,
                 now_epoch=None, enforce_send_hour=True):
        self._client = client
        self._customers = dict(customers or {})
        self._callback_url = callback_url
        self._now_epoch = now_epoch
        self._enforce_send_hour = enforce_send_hour
        self._seen = {}

    def register(self, customer_ref, *, contact=None, email=None, name=None):
        """Bind an engine customer id to real contact details.

        The engine never carries a phone number or an address -- it deals in
        `customer_ref`. Resolving that to a person is the adapter's side of the
        line, exactly as template rendering is.
        """
        self._customers[customer_ref] = {
            "contact": contact, "email": email, "name": name,
        }

    def supported_channels(self):
        return SUPPORTED

    def send(self, request):
        if request.idempotency_key in self._seen:
            return self._seen[request.idempotency_key]

        if request.channel not in SUPPORTED:
            return DeliveryReceipt(
                accepted=False, reference="",
                detail=(f"unsupported channel '{request.channel}': this adapter "
                        f"delivers {sorted(SUPPORTED)} and will not substitute another"),
            )

        if self._enforce_send_hour and _in_quiet_hours(request.send_hour):
            return DeliveryReceipt(
                accepted=False, reference="",
                detail=(f"requested send hour {request.send_hour:02d}:00 is inside "
                        f"quiet hours {config.QUIET_HOURS}; payment links notify on "
                        f"creation and cannot be scheduled, so this is declined "
                        f"rather than delivered late"),
            )

        customer = self._customers.get(request.customer_ref)
        if not customer or not (customer.get("contact") or customer.get("email")):
            return DeliveryReceipt(
                accepted=False, reference="",
                detail=f"no contact details registered for '{request.customer_ref}'",
            )

        notify = dict(NOTIFY.get(request.action, {"sms": False, "email": True}))
        # Never ask Razorpay to notify down a route we have no address for.
        notify["sms"] = bool(notify.get("sms") and customer.get("contact"))
        notify["email"] = bool(notify.get("email") and customer.get("email"))
        if not (notify["sms"] or notify["email"]):
            return DeliveryReceipt(
                accepted=False, reference="",
                detail=(f"'{request.action}' needs a route this customer has no "
                        f"address for"),
            )

        payload = {
            "amount": int(round(request.amount * 100)),   # paise
            "currency": request.currency,
            "accept_partial": False,
            "description": DESCRIPTION.get(request.action, "Complete your payment"),
            # Razorpay enforces uniqueness on reference_id. That is the whole
            # idempotency mechanism -- see the duplicate branch below.
            "reference_id": request.idempotency_key,
            "customer": {k: v for k, v in (
                ("name", customer.get("name")),
                ("contact", customer.get("contact")),
                ("email", customer.get("email")),
            ) if v},
            "notify": notify,
            "reminder_enable": False,     # the engine owns cadence, not Razorpay
            "notes": {
                "case_ref": request.case_ref,
                "correlation_id": request.correlation_id,
                "engine_action": request.action,
            },
        }
        # Always set an expiry. Leaving it unset means the link never dies,
        # which is a different promise from the one the docstring above makes --
        # and `now_epoch` is injectable only so tests can pin it.
        now = self._now_epoch if self._now_epoch is not None else time.time()
        payload["expire_by"] = int(now) + LINK_TTL_SECONDS
        if self._callback_url:
            payload["callback_url"] = self._callback_url
            payload["callback_method"] = "get"

        try:
            entity = self._client.post("/payment_links", payload)
        except RazorpayError as exc:
            if _duplicate_reference(exc):
                # Our own earlier send, replayed. The customer was already
                # messaged; report success without messaging them again.
                receipt = DeliveryReceipt(
                    accepted=True, reference=request.idempotency_key,
                    detail="payment link already exists for this key (duplicate replay)",
                )
                self._seen[request.idempotency_key] = receipt
                return receipt
            if 400 <= exc.status < 500:
                return DeliveryReceipt(accepted=False, reference="",
                                       detail=f"{exc.code}: {exc.description}")
            raise

        receipt = DeliveryReceipt(
            accepted=True,
            reference=entity.get("id", ""),
            detail=(f"payment link {entity.get('id')} created; notified "
                    f"{'+'.join(k for k, v in notify.items() if v)}"),
        )
        self._seen[request.idempotency_key] = receipt
        return receipt


def _duplicate_reference(exc):
    text = f"{exc.code} {exc.description}".lower()
    return "reference_id" in text and ("already" in text or "exists" in text)
