"""Port: human work items (escalation, concession approval, dispute review).

A third port rather than squeezing human tasks through MessageChannel: an
escalation is not a customer message, it is a task assigned to an internal
queue, with a different destination, SLA and audit story. Keeping it separate
means a real implementation can point at Zendesk / Salesforce / an internal
console without distorting the messaging contract.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkItemRequest:
    idempotency_key: str
    case_ref: str
    customer_ref: str
    action: str                  # "human_escalation" | "concession_approval" | "dispute_review"
    reason: str
    amount: float
    currency: str
    priority: str                # "normal" | "high"
    requested_day: int
    correlation_id: str


@dataclass(frozen=True)
class WorkItemReceipt:
    accepted: bool
    reference: str
    detail: str = ""


class WorkQueue(ABC):
    @abstractmethod
    def enqueue(self, request: WorkItemRequest) -> WorkItemReceipt:
        """Create a human task. MUST be idempotent on idempotency_key."""
