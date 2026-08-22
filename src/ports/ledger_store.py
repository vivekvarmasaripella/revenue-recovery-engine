"""Port: durable, append-only storage for decisions, executions and outcomes.

Call sites never learn whether this is JSONL, Postgres or an event log. The
idempotency methods are part of the SAME port on purpose: the executed-key
set must be written in the same durable place as the audit record, or a crash
between "acted" and "recorded" would let a replay double-charge a customer.
"""

from abc import ABC, abstractmethod
from typing import Iterable, Optional


class LedgerStore(ABC):
    @abstractmethod
    def append(self, record: dict) -> None:
        """Append one audit record. Durable before returning."""

    @abstractmethod
    def has_idempotency_key(self, key: str) -> bool:
        """True if an action under this key was already executed."""

    @abstractmethod
    def record_idempotency_key(self, key: str, metadata: Optional[dict] = None) -> None:
        """Durably claim an idempotency key. Called BEFORE side effects."""

    @abstractmethod
    def records(self) -> Iterable[dict]:
        """All audit records appended in this run."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release resources."""
