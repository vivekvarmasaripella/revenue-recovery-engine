"""Razorpay adapters -- the ports, wired to a real processor.

These are peers of `adapters/simulation/`, not replacements for it. The engine
cannot tell them apart, which is the property `tests/test_layering.py` exists to
keep true. Swapping them in is an edit to `src/runner.py` and nothing else.

Standard library only, like the rest of the repo: the REST calls are hand-rolled
over `urllib` rather than pulling in the official SDK, so `requirements.txt`
stays empty and the adapter has no supply chain of its own.

Credentials come from the environment (`RAZORPAY_KEY_ID` / `RAZORPAY_KEY_SECRET`).
The client refuses a live-mode key unless `RAZORPAY_ALLOW_LIVE=1` is set
explicitly -- see `client.RazorpayClient`.
"""
