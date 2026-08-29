"""A minimal Razorpay REST client over the standard library.

No SDK: the whole surface this project needs is four endpoints, and adding a
dependency to reach them would break the repo's stdlib-only promise for no gain.

Two properties worth pointing at:

* **Test mode is the default and live mode is opt-in.** A key id that does not
  start with `rzp_test_` is refused unless `RAZORPAY_ALLOW_LIVE=1` is set. The
  adapters below can capture payments; the cost of a mis-set environment
  variable is somebody's real card, so the safe direction is the default one.
* **Transport is injectable.** `RazorpayClient(transport=...)` takes any
  callable with urllib's shape, so the adapters are testable end to end without
  a network, real keys, or mocking `urllib` itself.
"""

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from ...errors import ConfigError

BASE_URL = "https://api.razorpay.com/v1"
TEST_KEY_PREFIX = "rzp_test_"


class RazorpayError(Exception):
    """A call reached Razorpay and came back as an error.

    Carries the parsed body so callers can branch on Razorpay's own error codes
    rather than on a status code alone -- the payment-link adapter needs exactly
    that to recognise its own replayed request.
    """

    def __init__(self, status, code="", description="", body=None):
        super().__init__(f"razorpay {status}: {code or 'error'} {description}".strip())
        self.status = status
        self.code = code
        self.description = description
        self.body = body or {}


def _urllib_transport(method, url, headers, body, timeout):
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        # A 4xx from Razorpay is an answer, not a transport failure: the body
        # carries the error code the caller needs. Read it and hand it back.
        return exc.code, exc.read()


class RazorpayClient:
    def __init__(self, key_id, key_secret, base_url=BASE_URL, timeout=10.0,
                 transport=None, allow_live=False):
        if not key_id or not key_secret:
            raise ConfigError("Razorpay credentials are required (key id and secret)")
        if not key_id.startswith(TEST_KEY_PREFIX) and not allow_live:
            raise ConfigError(
                f"refusing to use a non-test Razorpay key ({key_id[:12]}...): this "
                f"adapter can capture payments, so live mode must be deliberate. "
                f"Set RAZORPAY_ALLOW_LIVE=1 if that is genuinely what you want."
            )

        self.key_id = key_id
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.test_mode = key_id.startswith(TEST_KEY_PREFIX)
        self._transport = transport or _urllib_transport
        token = base64.b64encode(f"{key_id}:{key_secret}".encode()).decode()
        self._auth = f"Basic {token}"

    @classmethod
    def from_env(cls, **kwargs):
        return cls(
            key_id=os.environ.get("RAZORPAY_KEY_ID", ""),
            key_secret=os.environ.get("RAZORPAY_KEY_SECRET", ""),
            allow_live=os.environ.get("RAZORPAY_ALLOW_LIVE") == "1",
            **kwargs,
        )

    # ------------------------------------------------------------ verbs ----
    def get(self, path, params=None):
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        return self._call("GET", url, None)

    def post(self, path, payload):
        return self._call("POST", f"{self.base_url}{path}",
                          json.dumps(payload).encode())

    def _call(self, method, url, body):
        headers = {"Authorization": self._auth, "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"

        status, raw = self._transport(method, url, headers, body, self.timeout)
        try:
            parsed = json.loads(raw.decode() or "{}")
        except ValueError:
            parsed = {}

        if status >= 400:
            error = parsed.get("error") or {}
            raise RazorpayError(status, error.get("code", ""),
                                error.get("description", ""), parsed)
        return parsed
