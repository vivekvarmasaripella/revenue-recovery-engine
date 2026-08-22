"""Structured JSON logging with a correlation id threaded end to end.

Every line carries `correlation_id`, so a single case can be reconstructed
across ingest -> diagnosis -> decision -> execution -> outcome by grepping
one value. Logs go to their own sink, never stdout, so the CLI report stays
readable.
"""

import json
import os
import sys


class StructuredLogger:
    def __init__(self, path=None, stream=None, enabled=True, fields=None):
        self._enabled = enabled
        self._fields = dict(fields or {})
        self._stream = stream
        self._owns_stream = False

        if enabled and stream is None:
            if path:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                self._stream = open(path, "w")
                self._owns_stream = True
            else:
                self._stream = sys.stderr

    def bind(self, **fields):
        """Child logger carrying extra default fields (e.g. correlation_id)."""
        child = StructuredLogger(enabled=self._enabled, stream=self._stream,
                                 fields={**self._fields, **fields})
        child._owns_stream = False
        return child

    def log(self, event, level="info", **fields):
        if not self._enabled or self._stream is None:
            return
        record = {"level": level, "event": event, **self._fields, **fields}
        self._stream.write(json.dumps(record, default=str) + "\n")

    def info(self, event, **fields):
        self.log(event, level="info", **fields)

    def warn(self, event, **fields):
        self.log(event, level="warn", **fields)

    def error(self, event, **fields):
        self.log(event, level="error", **fields)

    def close(self):
        if self._owns_stream and self._stream:
            self._stream.close()
            self._stream = None
