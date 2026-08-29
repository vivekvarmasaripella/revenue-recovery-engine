"""The Razorpay adapters, driven through an injected transport.

No network, no credentials, no mocking of `urllib` -- `RazorpayClient` takes a
transport callable, so the adapters can be exercised end to end against scripted
responses. That is the same property INTEGRATION.md asks of anyone writing a new
adapter: it should pass the shape of test the simulator passes.

The tests that matter most here are the ones about NOT doing something -- not
charging a case with no payment behind it, not substituting a channel we cannot
deliver, not sending into quiet hours, not double-charging on replay.
"""

import json
import time
import unittest

from src import config, runner
from src.adapters.razorpay.channel import RazorpayMessageChannel
from src.adapters.razorpay.client import RazorpayClient, RazorpayError
from src.adapters.razorpay.gateway import RazorpayPaymentGateway
from src.errors import ConfigError
from src.ports.message_channel import DeliveryReceipt, MessageChannel, MessageRequest
from src.ports.payment_gateway import PaymentGateway, RetryRequest


def transport(responses):
    """Scripted transport. `responses` maps a URL fragment to (status, body)."""
    calls = []

    def _t(method, url, headers, body, timeout):
        calls.append({"method": method, "url": url,
                      "body": json.loads(body) if body else None})
        for fragment, (status, payload) in responses.items():
            if fragment in url:
                return status, json.dumps(payload).encode()
        return 200, b"{}"

    _t.calls = calls
    return _t


def error_transport(code, description, status=400):
    return transport({"": (status, {"error": {"code": code,
                                              "description": description}})})


def client(t=None, **kwargs):
    return RazorpayClient("rzp_test_key", "secret",
                          transport=t or transport({}), **kwargs)


def retry(key="k0", case="case:agent", amount=1234.56):
    return RetryRequest(idempotency_key=key, case_ref=case, customer_ref="cust",
                        action="retry_now", amount=amount, currency="INR",
                        requested_day=0, correlation_id="corr")


def message(action="card_update_prompt", channel="hosted_link", hour=10,
            key="m0", customer="cust"):
    return MessageRequest(idempotency_key=key, case_ref="case:agent",
                          customer_ref=customer, action=action, channel=channel,
                          amount=500.0, currency="INR", send_day=0,
                          send_hour=hour, correlation_id="corr")


class CredentialSafetyTests(unittest.TestCase):
    """This adapter can capture payments. A mis-set environment variable would
    charge somebody's real card, so live mode has to be deliberate."""

    def test_a_live_key_is_refused_by_default(self):
        with self.assertRaises(ConfigError) as caught:
            RazorpayClient("rzp_live_key", "secret", transport=transport({}))
        self.assertIn("live", str(caught.exception).lower())

    def test_a_live_key_is_allowed_only_when_asked_for_explicitly(self):
        live = RazorpayClient("rzp_live_key", "secret", transport=transport({}),
                              allow_live=True)
        self.assertFalse(live.test_mode)

    def test_a_test_key_needs_no_ceremony(self):
        self.assertTrue(client().test_mode)

    def test_missing_credentials_are_a_config_error_not_a_crash(self):
        with self.assertRaises(ConfigError):
            RazorpayClient("", "", transport=transport({}))


class GatewayTests(unittest.TestCase):
    def test_it_satisfies_the_port(self):
        self.assertIsInstance(RazorpayPaymentGateway(client()), PaymentGateway)

    def test_a_case_with_no_payment_behind_it_is_never_charged(self):
        """The property that makes pointing live services at a synthetic batch
        safe: `evt_00007:agent` corresponds to nothing at Razorpay, so the
        adapter declines instead of inventing a payment to capture."""
        t = transport({})
        gateway = RazorpayPaymentGateway(client(t))
        receipt = gateway.submit_retry(retry())

        self.assertFalse(receipt.accepted)
        self.assertIn("nothing was charged", receipt.detail)
        self.assertEqual(t.calls, [], "no API call should have been made at all")

    def test_a_payment_link_id_is_not_capturable(self):
        gateway = RazorpayPaymentGateway(client(), payment_refs={"case:agent": "plink_1"})
        receipt = gateway.submit_retry(retry())
        self.assertFalse(receipt.accepted)
        self.assertIn("not a capturable payment", receipt.detail)

    def test_capture_sends_minor_units(self):
        """Razorpay bills in paise. Sending rupees would undercharge by 100x."""
        t = transport({"/capture": (200, {"id": "pay_1", "status": "captured"})})
        gateway = RazorpayPaymentGateway(client(t), payment_refs={"case:agent": "pay_1"})
        gateway.submit_retry(retry(amount=1234.56))
        self.assertEqual(t.calls[-1]["body"]["amount"], 123456)

    def test_a_replayed_key_does_not_capture_twice(self):
        t = transport({"/capture": (200, {"id": "pay_1", "status": "captured"})})
        gateway = RazorpayPaymentGateway(client(t), payment_refs={"case:agent": "pay_1"})
        gateway.submit_retry(retry(key="same"))
        gateway.submit_retry(retry(key="same"))
        self.assertEqual(sum(1 for c in t.calls if "/capture" in c["url"]), 1)

    def test_a_distinct_key_is_a_distinct_capture(self):
        t = transport({"/capture": (200, {"id": "pay_1", "status": "captured"})})
        gateway = RazorpayPaymentGateway(client(t), payment_refs={"case:agent": "pay_1"})
        gateway.submit_retry(retry(key="a"))
        gateway.submit_retry(retry(key="b"))
        self.assertEqual(sum(1 for c in t.calls if "/capture" in c["url"]), 2)

    def test_already_captured_is_a_duplicate_not_a_failure(self):
        """Razorpay's own idempotency signal for capture. A crash between our
        ledger claim and this call must replay cleanly."""
        gateway = RazorpayPaymentGateway(
            client(error_transport("BAD_REQUEST_ERROR",
                                   "This payment has already been captured")),
            payment_refs={"case:agent": "pay_1"})
        receipt = gateway.submit_retry(retry())
        self.assertTrue(receipt.accepted)
        self.assertIn("duplicate", receipt.detail)

    def test_a_business_decline_is_an_outcome_not_an_exception(self):
        gateway = RazorpayPaymentGateway(
            client(error_transport("BAD_REQUEST_ERROR", "Payment failed")),
            payment_refs={"case:agent": "pay_1"})
        receipt = gateway.submit_retry(retry())
        self.assertFalse(receipt.accepted)
        self.assertIn("Payment failed", receipt.detail)

    def test_an_infrastructure_fault_does_raise(self):
        """The port draws this line: a decline is data, a 5xx is a fault."""
        gateway = RazorpayPaymentGateway(
            client(error_transport("SERVER_ERROR", "upstream down", status=500)),
            payment_refs={"case:agent": "pay_1"})
        with self.assertRaises(RazorpayError):
            gateway.submit_retry(retry())

    def test_captured_is_settled_and_authorized_is_not(self):
        for status, expected in (("captured", True), ("authorized", False),
                                 ("failed", False), ("created", False)):
            gateway = RazorpayPaymentGateway(
                client(transport({"/payments/pay_1": (200, {"id": "pay_1", "status": status})})),
                payment_refs={"case:agent": "pay_1"})
            state = gateway.get_payment_state(case_ref="case:agent", as_of_day=3,
                                              correlation_id="corr")
            self.assertEqual(state.settled, expected, f"status '{status}'")

    def test_a_refunded_payment_is_not_recovered_revenue(self):
        gateway = RazorpayPaymentGateway(
            client(transport({"/payments/": (200, {"id": "pay_1", "status": "refunded"})})),
            payment_refs={"case:agent": "pay_1"})
        self.assertFalse(gateway.get_payment_state(
            case_ref="case:agent", as_of_day=9, correlation_id="corr").settled)

    def test_a_paid_payment_link_counts_as_settlement(self):
        gateway = RazorpayPaymentGateway(
            client(transport({"/payment_links/": (200, {"id": "plink_1", "status": "paid"})})),
            payment_refs={"case:agent": "plink_1"})
        self.assertTrue(gateway.get_payment_state(
            case_ref="case:agent", as_of_day=5, correlation_id="corr").settled)

    def test_a_terminal_state_is_not_refetched_on_every_decision_day(self):
        """INTEGRATION.md's warning: a 2,000-case batch polling each decision day
        would issue 10,000 calls. Once a payment is terminal it cannot change."""
        t = transport({"/payments/": (200, {"id": "pay_1", "status": "captured"})})
        gateway = RazorpayPaymentGateway(client(t), payment_refs={"case:agent": "pay_1"})
        for day in (0, 3, 6, 9, 12):
            gateway.get_payment_state(case_ref="case:agent", as_of_day=day,
                                      correlation_id="corr")
        self.assertEqual(len(t.calls), 1)

    def test_an_unknown_payment_id_reports_unsettled_rather_than_crashing(self):
        gateway = RazorpayPaymentGateway(
            client(error_transport("NOT_FOUND", "no such id", status=404)),
            payment_refs={"case:agent": "pay_gone"})
        state = gateway.get_payment_state(case_ref="case:agent", as_of_day=3,
                                          correlation_id="corr")
        self.assertFalse(state.settled)

    def test_settled_on_day_can_be_supplied_by_a_real_settlement_clock(self):
        """A poll only knows 'settled by now'. Production reads the true day from
        a webhook store; that is what `settlement_clock` is for."""
        gateway = RazorpayPaymentGateway(
            client(transport({"/payments/": (200, {"id": "pay_1", "status": "captured"})})),
            payment_refs={"case:agent": "pay_1"},
            settlement_clock=lambda case_ref, entity: 2)
        state = gateway.get_payment_state(case_ref="case:agent", as_of_day=9,
                                          correlation_id="corr")
        self.assertEqual(state.settled_on_day, 2)


class ChannelTests(unittest.TestCase):
    CUSTOMERS = {"cust": {"contact": "9999999999", "email": "a@example.com",
                          "name": "A Customer"}}

    def _channel(self, t=None, **kwargs):
        return RazorpayMessageChannel(client(t), customers=dict(self.CUSTOMERS),
                                      **kwargs)

    def test_it_satisfies_the_port(self):
        self.assertIsInstance(self._channel(), MessageChannel)

    def test_supported_channels_excludes_what_it_cannot_deliver(self):
        """INTEGRATION.md: declare honestly. WhatsApp is a separate Razorpay
        product, not a payment-link notify option."""
        self.assertEqual(self._channel().supported_channels(),
                         frozenset({"sms", "email", "hosted_link"}))

    def test_an_undeliverable_channel_is_declined_not_substituted(self):
        t = transport({})
        receipt = self._channel(t).send(message(action="whatsapp_nudge",
                                                channel="whatsapp"))
        self.assertFalse(receipt.accepted)
        self.assertIn("will not substitute", receipt.detail)
        self.assertEqual(t.calls, [], "nothing should have been sent")

    def test_a_send_inside_quiet_hours_is_declined(self):
        """The gate time-shifts sends to a legal hour. This adapter cannot
        schedule, so honouring that means refusing, not sending late."""
        t = transport({})
        receipt = self._channel(t).send(message(hour=23))
        self.assertFalse(receipt.accepted)
        self.assertIn("quiet hours", receipt.detail)
        self.assertEqual(t.calls, [])

    def test_the_agents_chosen_send_hour_is_accepted(self):
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        self.assertTrue(self._channel(t).send(
            message(hour=config.AGENT_SEND_HOUR)).accepted)

    def test_a_customer_with_no_address_is_declined(self):
        receipt = self._channel().send(message(customer="ghost"))
        self.assertFalse(receipt.accepted)
        self.assertIn("no contact details", receipt.detail)

    def test_the_idempotency_key_becomes_the_unique_reference(self):
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        self._channel(t).send(message(key="abc123"))
        self.assertEqual(t.calls[-1]["body"]["reference_id"], "abc123")

    def test_a_duplicate_reference_is_treated_as_an_already_sent_message(self):
        """Razorpay enforces reference_id uniqueness, which is what makes the
        port's idempotency contract hold without an idempotency header."""
        receipt = self._channel(error_transport(
            "BAD_REQUEST_ERROR",
            "Payment link with given reference_id already exists")).send(message())
        self.assertTrue(receipt.accepted)
        self.assertIn("duplicate", receipt.detail)

    def test_a_replayed_key_creates_one_link(self):
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        channel = self._channel(t)
        channel.send(message(key="same"))
        channel.send(message(key="same"))
        self.assertEqual(len(t.calls), 1)

    def test_notification_routes_match_the_action(self):
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        channel = self._channel(t)
        channel.send(message(action="sms_nudge", channel="sms", key="a"))
        self.assertEqual(t.calls[-1]["body"]["notify"], {"sms": True, "email": False})
        channel.send(message(action="email_nudge", channel="email", key="b"))
        self.assertEqual(t.calls[-1]["body"]["notify"], {"sms": False, "email": True})

    def test_it_never_asks_razorpay_to_notify_a_route_it_has_no_address_for(self):
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        channel = RazorpayMessageChannel(client(t),
                                         customers={"cust": {"email": "a@example.com"}})
        channel.send(message(action="card_update_prompt"))
        self.assertEqual(t.calls[-1]["body"]["notify"], {"sms": False, "email": True})

    def test_an_action_needing_a_route_the_customer_lacks_is_declined(self):
        t = transport({})
        channel = RazorpayMessageChannel(client(t),
                                         customers={"cust": {"email": "a@example.com"}})
        receipt = channel.send(message(action="sms_nudge", channel="sms"))
        self.assertFalse(receipt.accepted)
        self.assertEqual(t.calls, [])

    def test_the_link_outlives_the_response_window(self):
        """RESPONSE_DECAY models customers acting days later. A link that expires
        first would make that model wrong."""
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        self._channel(t, now_epoch=1_700_000_000).send(message())
        ttl = t.calls[-1]["body"]["expire_by"] - 1_700_000_000
        self.assertGreater(ttl, config.HORIZON_DAYS * 24 * 3600)

    def test_an_expiry_is_set_even_when_no_clock_is_injected(self):
        """`now_epoch` exists so tests can pin the clock, not so production can
        skip the expiry. Omitting it used to leave links alive forever, which is
        a different promise from the one the module documents."""
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        self._channel(t).send(message())
        self.assertIn("expire_by", t.calls[-1]["body"])
        self.assertGreater(t.calls[-1]["body"]["expire_by"], time.time())

    def test_the_case_is_traceable_from_razorpays_side(self):
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        self._channel(t).send(message())
        notes = t.calls[-1]["body"]["notes"]
        self.assertEqual(notes["case_ref"], "case:agent")
        self.assertEqual(notes["correlation_id"], "corr")

    def test_razorpay_does_not_own_the_cadence(self):
        """The engine decides when to touch a customer. Letting Razorpay send its
        own reminders would put a second, unmodelled policy in the loop."""
        t = transport({"/payment_links": (200, {"id": "plink_1", "status": "created"})})
        self._channel(t).send(message())
        self.assertFalse(t.calls[-1]["body"]["reminder_enable"])

    def test_a_receipt_is_returned_for_every_refusal(self):
        """No refusal path may return None -- the executor reads `.accepted`."""
        channel = self._channel()
        for request in (message(action="whatsapp_nudge", channel="whatsapp"),
                        message(hour=23, key="q"),
                        message(customer="ghost", key="g")):
            self.assertIsInstance(channel.send(request), DeliveryReceipt)


class LiveProbeTests(unittest.TestCase):
    """`--live-probe` is the demo that proves the ports are not paper.

    Stubbing only the transport means the probe, the composition root, the
    Executor and both adapters are all really running -- the only thing replaced
    is the socket.
    """

    def setUp(self):
        self._original = runner.build_live_services
        runner.build_live_services = lambda **kw: self._original(
            client=RazorpayClient("rzp_test_demo", "secret", transport=self._t))
        self._t = transport({"/payments": (200, {"count": 3, "items": []})})

    def tearDown(self):
        runner.build_live_services = self._original

    def _steps(self, **kwargs):
        return dict(runner.live_probe(**kwargs))

    def test_the_probe_reports_which_mode_the_key_is(self):
        self.assertIn("TEST mode", self._steps()["credentials"])

    def test_the_probe_authenticates_before_anything_else(self):
        self.assertIn("ok", self._steps()["authenticated"])

    def test_the_real_executor_dispatches_through_the_real_gateway(self):
        """The claim the probe exists to support: no engine code changed."""
        self.assertIn("RazorpayPaymentGateway", self._steps()["engine->gateway"])

    def test_the_probe_charges_nothing_by_default(self):
        steps = self._steps()
        self.assertIn("nothing was charged", steps["engine->gateway"])
        self.assertNotIn("engine->channel", steps,
                         "no message may be sent without --live-send-to")
        self.assertFalse([c for c in self._t.calls if c["method"] == "POST"],
                         "a read-only probe must issue no POST at all")

    def test_supplying_a_recipient_is_what_creates_a_real_link(self):
        self._t = transport({"/payments": (200, {"count": 0, "items": []}),
                             "/payment_links": (200, {"id": "plink_1"})})
        steps = self._steps(send_to="someone@example.com")
        self.assertIn("engine->channel", steps)
        self.assertTrue([c for c in self._t.calls if "/payment_links" in c["url"]])


if __name__ == "__main__":
    unittest.main()
