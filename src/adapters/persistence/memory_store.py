"""In-memory LedgerStore, for tests and dry runs."""

from ...ports.ledger_store import LedgerStore


class InMemoryLedgerStore(LedgerStore):
    def __init__(self):
        self._records = []
        self._keys = set()

    def append(self, record):
        self._records.append(dict(record))

    def has_idempotency_key(self, key):
        return key in self._keys

    def record_idempotency_key(self, key, metadata=None):
        self._keys.add(key)

    def records(self):
        return list(self._records)

    def close(self):
        pass
