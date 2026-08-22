"""Port: outbound customer messaging (SMS / WhatsApp / email / hosted links)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class MessageRequest:
    idempotency_key: str
    case_ref: str
    customer_ref: str
    action: str                  # policy action name, e.g. "card_update_prompt"
    channel: str                 # "sms" | "whatsapp" | "email" | "hosted_link"
    amount: float
    currency: str
    send_day: int
    send_hour: int               # local hour the engine has chosen to send at
    correlation_id: str


@dataclass(frozen=True)
class DeliveryReceipt:
    accepted: bool
    reference: str
    detail: str = ""


class MessageChannel(ABC):
    @abstractmethod
    def supported_channels(self) -> frozenset:
        """Channels this implementation can actually deliver on."""

    @abstractmethod
    def send(self, request: MessageRequest) -> DeliveryReceipt:
        """Deliver one message. MUST be idempotent on idempotency_key."""
