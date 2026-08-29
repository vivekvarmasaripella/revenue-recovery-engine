"""Default LedgerStore: append-only JSONL on local disk."""

import json
import os

from ...ports.ledger_store import LedgerStore

# 3 adds the promise-to-pay columns. They are present and null on every record,
# including runs with the tracker switched off, so a reader never has to know
# which mode produced a line.
SCHEMA_VERSION = 3


class JsonlLedgerStore(LedgerStore):
    """Audit records and claimed idempotency keys in two append-only files.

    Opened in append mode and the key file is replayed on construction, so a
    run that died mid-batch can be restarted and will skip work it already
    performed rather than re-charging customers. `fsync` on key claims: the
    key must survive a crash that happens immediately after the side effect.
    """

    def __init__(self, path, resume=False):
        self.path = path
        self.keys_path = f"{os.path.splitext(path)[0]}.keys.jsonl"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        self._keys = set()
        if resume and os.path.exists(self.keys_path):
            with open(self.keys_path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self._keys.add(json.loads(line)["idempotency_key"])
                    except (ValueError, KeyError):
                        continue   # tolerate a torn final line from a crash

        mode = "a" if resume else "w"
        self._fh = open(path, mode)
        self._keys_fh = open(self.keys_path, mode)
        self._records = []

    def append(self, record):
        record = {"schema_version": SCHEMA_VERSION, **record}
        self._records.append(record)
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()

    def has_idempotency_key(self, key):
        return key in self._keys

    def record_idempotency_key(self, key, metadata=None):
        self._keys.add(key)
        self._keys_fh.write(json.dumps({"idempotency_key": key, **(metadata or {})},
                                       default=str) + "\n")
        self._keys_fh.flush()
        os.fsync(self._keys_fh.fileno())

    def records(self):
        return list(self._records)

    def close(self):
        for fh in (self._fh, self._keys_fh):
            if fh and not fh.closed:
                fh.close()
