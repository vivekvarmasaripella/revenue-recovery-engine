"""Port: everything the engine needs from a payment processor.

The engine imports THIS module, never an implementation. A real Stripe /
Adyen / Razorpay adapter and the in-repo simulator are peers behind it.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RetryRequest:
    idempotency_key: str
    case_ref: str
    customer_ref: str
    action: str                  # "retry_now" | "retry_scheduled"
    amount: float
    currency: str
    requested_day: int
    correlation_id: str


@dataclass(frozen=True)
class RetryReceipt:
    accepted: bool
    reference: str
    detail: str = ""


@dataclass(frozen=True)
class PaymentState:
    """Whether the money has arrived as of a given day, by any route --
    our retry, a nudge the customer acted on, or them simply paying.
    The engine deliberately cannot tell which, exactly as in production.
    """
    settled: bool
    settled_on_day: Optional[int]
    reference: str = ""


class PaymentGateway(ABC):
    @abstractmethod
    def submit_retry(self, request: RetryRequest) -> RetryReceipt:
        """Attempt to take payment. MUST be idempotent on idempotency_key."""

    @abstractmethod
    def get_payment_state(self, *, case_ref: str, as_of_day: int,
                          correlation_id: str) -> PaymentState:
        """Has this case settled as of `as_of_day`?"""
