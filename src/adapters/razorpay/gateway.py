"""PaymentGateway backed by Razorpay's real test-mode API.

Implements the same port as `adapters/simulation/gateway.py`. The engine cannot
tell the two apart; `runner.build_live_services()` is the only place that picks.

The mapping from this repo's vocabulary to Razorpay's:

    case_ref            ->  a Razorpay payment id (`pay_...`) or payment-link id
                            (`plink_...`), supplied by `payment_refs`
    retry_now / _scheduled ->  POST /payments/{id}/capture
    settlement          ->  GET /payments/{id}   status == "captured"
                            GET /payment_links/{id}  status == "paid"

Three things a reader should know before trusting a number this produces:

* **A case with no payment reference is never charged.** The simulated batches
  carry synthetic ids like `evt_00007:agent`, which correspond to nothing at
  Razorpay. Rather than inventing a payment to capture, `submit_retry` declines
  with `accepted=False` and a reason. The port already treats a business decline
  as an outcome rather than an error, so the engine logs it and moves on -- that
  is why pointing the live gateway at a synthetic batch is safe.
* **`settled_on_day` is the day we OBSERVED settlement, not the day it
  happened.** A poll cannot recover the moment money arrived. Production backs
  this with a webhook consumer writing settlement events to a store, and reads
  the store here -- exactly as INTEGRATION.md specifies. `settlement_clock`
  exists for that: pass a callable and the true day is used instead.
* **Refunded is not settled.** A captured-then-refunded payment is not recovered
  revenue, and counting it would inflate the only number this project claims.

Polling is cached per payment id, because INTEGRATION.md is right that a
2,000-case batch polling every decision day would issue 10,000 API calls. Once a
payment is seen in a terminal state it is never re-fetched.
"""

from ...ports.payment_gateway import PaymentGateway, PaymentState, RetryReceipt
from .client import RazorpayError

# Razorpay states that mean the money is ours. `authorized` deliberately is not
# one of them: an authorised payment is a hold, not a settlement, and it is
# exactly what `submit_retry` captures.
SETTLED_PAYMENT_STATUSES = frozenset({"captured"})
SETTLED_LINK_STATUSES = frozenset({"paid"})
TERMINAL_STATUSES = frozenset({"captured", "refunded", "failed", "paid", "expired", "cancelled"})


class RazorpayPaymentGateway(PaymentGateway):
    def __init__(self, client, payment_refs=None, settlement_clock=None,
                 capture_enabled=True):
        self._client = client
        self._refs = dict(payment_refs or {})
        self._settlement_clock = settlement_clock
        self._capture_enabled = capture_enabled
        self._seen = {}          # idempotency_key -> receipt
        self._terminal = {}      # payment id -> parsed entity, once it can't change

    def register(self, case_ref, payment_ref):
        """Bind a case to a real Razorpay payment or payment link."""
        self._refs[case_ref] = payment_ref

    # ------------------------------------------------------------ retry ----
    def submit_retry(self, request):
        if request.idempotency_key in self._seen:
            # Port contract: replaying a key must not re-charge the customer.
            # Razorpay has no idempotency header on capture, so this local claim
            # plus the ledger's durable claim in the Executor are what enforce it.
            return self._seen[request.idempotency_key]

        ref = self._refs.get(request.case_ref)
        if not ref:
            # Nothing real to charge. Decline rather than invent a payment.
            return RetryReceipt(
                accepted=False, reference="",
                detail=(f"no Razorpay payment reference registered for case "
                        f"'{request.case_ref}'; nothing was charged"),
            )
        if not ref.startswith("pay_"):
            return RetryReceipt(
                accepted=False, reference=ref,
                detail=(f"'{ref}' is not a capturable payment; a retry needs an "
                        f"authorized payment id (pay_...)"),
            )
        if not self._capture_enabled:
            return RetryReceipt(
                accepted=False, reference=ref,
                detail="capture disabled on this adapter (read-only mode)",
            )

        try:
            entity = self._client.post(
                f"/payments/{ref}/capture",
                # Razorpay takes the smallest currency unit -- paise, not rupees.
                {"amount": _minor_units(request.amount), "currency": request.currency},
            )
        except RazorpayError as exc:
            # Already captured is a duplicate, not a failure: treat a replay the
            # way the port asks us to, by swallowing it.
            if _already_captured(exc):
                receipt = RetryReceipt(accepted=True, reference=ref,
                                       detail="already captured (treated as duplicate)")
                self._seen[request.idempotency_key] = receipt
                return receipt
            # A business decline is an outcome; only infrastructure faults raise.
            if 400 <= exc.status < 500:
                return RetryReceipt(accepted=False, reference=ref,
                                    detail=f"{exc.code}: {exc.description}")
            raise

        receipt = RetryReceipt(
            accepted=entity.get("status") in SETTLED_PAYMENT_STATUSES,
            reference=entity.get("id", ref),
            detail=f"capture returned status '{entity.get('status')}'",
        )
        self._seen[request.idempotency_key] = receipt
        return receipt

    # ------------------------------------------------------- settlement ----
    def get_payment_state(self, *, case_ref, as_of_day, correlation_id):
        ref = self._refs.get(case_ref)
        if not ref:
            return PaymentState(settled=False, settled_on_day=None, reference="")

        entity = self._fetch(ref)
        if entity is None:
            return PaymentState(settled=False, settled_on_day=None, reference=ref)

        status = entity.get("status")
        settled = (status in SETTLED_LINK_STATUSES if ref.startswith("plink_")
                   else status in SETTLED_PAYMENT_STATUSES)
        if not settled:
            return PaymentState(settled=False, settled_on_day=None, reference=ref)

        day = as_of_day
        if self._settlement_clock is not None:
            day = self._settlement_clock(case_ref, entity)
        return PaymentState(settled=True, settled_on_day=day, reference=ref)

    def _fetch(self, ref):
        if ref in self._terminal:
            return self._terminal[ref]

        path = f"/payment_links/{ref}" if ref.startswith("plink_") else f"/payments/{ref}"
        try:
            entity = self._client.get(path)
        except RazorpayError as exc:
            if 400 <= exc.status < 500:
                return None      # unknown id: report unsettled rather than crash
            raise

        if entity.get("status") in TERMINAL_STATUSES:
            self._terminal[ref] = entity
        return entity


def _minor_units(amount):
    """Rupees to paise. Round rather than truncate: a half-paise floor over a
    2,000-case batch is a real reconciliation break."""
    return int(round(amount * 100))


def _already_captured(exc):
    text = f"{exc.code} {exc.description}".lower()
    return "already been captured" in text or "already captured" in text
