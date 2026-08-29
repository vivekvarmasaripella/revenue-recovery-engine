"""Composition root: wires concrete adapters into the engine.

This is the ONLY module that imports both `engine` and `adapters`. Swapping the
simulator for a real processor is an edit to this file and nothing else --
`build_simulation_services` and `build_live_services` below are the two sides of
that single seam, and `live_probe` runs the real engine against the real ones.
"""

from .adapters.persistence.memory_store import InMemoryLedgerStore
from .adapters.simulation.channel import SimulatedMessageChannel
from .adapters.simulation.gateway import SimulatedPaymentGateway
from .adapters.simulation.work_queue import SimulatedWorkQueue
from .adapters.simulation.world import SimulatedWorld
from .engine.diagnoser import diagnose
from .engine.executor import Executor
from .engine.orchestrator import RecoveryOrchestrator
from .engine.policies import AgentPolicy, BaselinePolicy, ControlPolicy
from .engine.promise_tracker import NULL_PROMISE_FIELDS, PromiseTracker
from .observability.logging import StructuredLogger
from .ports.message_channel import MessageRequest

POLICIES = {
    "control": ControlPolicy,
    "baseline": BaselinePolicy,
    "agent": AgentPolicy,
}


# ------------------------------------------------------------- the seam ----
def build_simulation_services(seed, model_error=None, model_bias=None):
    """Today: everything behind the ports is simulated."""
    world = SimulatedWorld(seed, model_error=model_error, model_bias=model_bias)
    return (world, SimulatedPaymentGateway(world),
            SimulatedMessageChannel(world), SimulatedWorkQueue(world))


def build_live_services(client=None, **kwargs):
    """Tomorrow: the same three ports, backed by Razorpay's real API.

    Imported lazily so the default simulated path never constructs an HTTP
    client, and so a missing credential is an error only for the person who
    asked for live mode.

    Returns `(client, gateway, channel)`. There is no Razorpay work queue --
    human tasks belong in Zendesk or a console, which is a different vendor and
    a different port; the caller supplies one.
    """
    from .adapters.razorpay.channel import RazorpayMessageChannel
    from .adapters.razorpay.client import RazorpayClient
    from .adapters.razorpay.gateway import RazorpayPaymentGateway

    client = client or RazorpayClient.from_env()
    return (client,
            RazorpayPaymentGateway(client, **kwargs.get("gateway", {})),
            RazorpayMessageChannel(client, **kwargs.get("channel", {})))


# ------------------------------------------------------------- the batch ----
def run_batch(events, seed, ledger, logger, arms=("control", "baseline", "agent"),
              model_error=None, model_bias=None, promises=False):
    world, gateway, channel, work_queue = build_simulation_services(
        seed, model_error=model_error, model_bias=model_bias)

    executor = Executor(gateway, channel, work_queue, ledger, logger)
    orchestrator = RecoveryOrchestrator(gateway, executor, logger)
    # Off by default: the promise DUE DATE is modelled rather than observed (see
    # engine/promise_tracker.py), so it stays opt-in and cannot quietly move the
    # headline of a run nobody asked to include it in.
    tracker = PromiseTracker(gateway, executor, logger) if promises else None

    for arm in arms:
        policy = POLICIES[arm]()
        for event in events:
            case_ref = f"{event.event_id}:{arm}"
            world.open_case(case_ref, event)

            diagnosis = diagnose(event)
            record = orchestrator.run_case(
                event=event, diagnosis=diagnosis, policy=policy,
                arm=arm, case_ref=case_ref,
            )

            # The promise loop runs after the case stops, because that is when a
            # handoff has happened and there is a commitment to check. It reads
            # settlement through the same port the orchestrator does.
            if tracker is not None:
                tracker.attach(record, event=event, case_ref=case_ref,
                               correlation_id=case_ref)
            else:
                record.update(NULL_PROMISE_FIELDS)

            # Ground truth is attached HERE, outside the engine, purely for
            # reporting. The policy never had access to any of it. In
            # production these three fields come from a real holdout arm
            # instead of an oracle.
            truth = world.counterfactual(case_ref)
            record["true_root_cause"] = truth["true_root_cause"]
            record["counterfactual_cure_day"] = truth["cure_day"]
            record["would_self_cure"] = truth["would_self_cure"]
            record["attributed_to"] = world.attribution(case_ref)
            record["diagnosis_correct"] = (
                record["diagnosis_top_cause"] == truth["true_root_cause"]
            )

            ledger.append(record)

    return ledger.records()


# -------------------------------------------------------------- the proof ----
def live_probe(*, send_to=None, logger=None):
    """Run the REAL engine against the REAL Razorpay adapters.

    The point is to show the ports are not interfaces on paper: the same
    `Executor` that drives every simulated batch is handed Razorpay-backed
    services and dispatches through them unmodified.

    Read-only by default. Steps 1-3 create nothing and charge nothing:

      1. authenticate, and confirm the key is a test-mode key
      2. ask the channel adapter what it can honestly deliver
      3. drive `Executor.execute` for a retry on a case with no registered
         payment reference -- the gateway declines it without charging anything,
         which is the safety property that makes pointing live services at a
         synthetic batch harmless

    Only when `send_to` is supplied does step 4 create a real payment link and
    notify a real address. That is an outward-facing side effect and is why it
    needs an explicit flag and an explicit recipient.

    Returns a list of `(step, detail)` for the caller to print.
    """
    log = logger or StructuredLogger(enabled=False)
    steps = []

    client, gateway, channel = build_live_services()
    steps.append(("credentials",
                  f"key {client.key_id[:16]}... "
                  f"({'TEST mode' if client.test_mode else 'LIVE MODE'})"))

    account = client.get("/payments", {"count": 1})
    steps.append(("authenticated",
                  f"GET /payments ok, {account.get('count', 0)} payment(s) visible"))
    steps.append(("channels",
                  f"declared: {sorted(channel.supported_channels())} "
                  f"(whatsapp deliberately absent -- separate product)"))

    ledger = InMemoryLedgerStore()
    # No Razorpay work queue exists and the probe raises no human task, so the
    # simulated one stands in. It only touches its world for recovery actions,
    # which this probe never dispatches.
    work_queue = SimulatedWorkQueue(world=None)
    executor = Executor(gateway, channel, work_queue, ledger, log)

    probe_event = _ProbeEvent()
    execution = executor.execute(
        event=probe_event, case_ref="probe:live", action="retry_now", day=0,
        attempt_n=0, cost=0.0, correlation_id="probe:live", send_hour=10,
    )
    steps.append(("engine->gateway",
                  f"Executor dispatched retry_now through RazorpayPaymentGateway; "
                  f"status={execution.status} (no payment reference registered, so "
                  f"nothing was charged)"))

    state = gateway.get_payment_state(case_ref="probe:live", as_of_day=0,
                                      correlation_id="probe:live")
    steps.append(("engine->settlement",
                  f"get_payment_state -> settled={state.settled}"))

    if send_to:
        channel.register("probe_customer",
                         contact=send_to if send_to.isdigit() else None,
                         email=None if send_to.isdigit() else send_to,
                         name="Recovery probe")
        receipt = channel.send(MessageRequest(
            idempotency_key="probe_live_link_0001", case_ref="probe:live",
            customer_ref="probe_customer", action="card_update_prompt",
            channel="hosted_link", amount=100.0, currency="INR",
            send_day=0, send_hour=10, correlation_id="probe:live",
        ))
        steps.append(("engine->channel",
                      f"accepted={receipt.accepted} ref={receipt.reference} "
                      f"{receipt.detail}"))

    return steps


class _ProbeEvent:
    """The minimum an `Executor` reads off an event. Not a real case."""
    event_id = "probe"
    customer_id = "probe_customer"
    amount = 100.0
    currency = "INR"
