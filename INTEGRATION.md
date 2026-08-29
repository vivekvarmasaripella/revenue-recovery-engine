# Integration guide — replacing the simulation

Batches in this repo run against a simulator. Two of the four ports now also
have **real Razorpay adapters** (`src/adapters/razorpay/`), and
`python3 main.py --live-probe` drives the real engine through them; the other
two — `WorkQueue` and `LedgerStore` — are still simulated or local-file only.
No batch has been run against real money.

What was never simulated is the shape of the code. The engine talks to four
interfaces and has no idea what is behind them. This document says, for each
one, what a real implementation must provide — and what changes in the engine
when you swap it. Sections 1 and 2 now double as a description of what the
Razorpay adapters actually do, and where they fall short.

**The answer to "what changes in the engine" is: nothing.** Not as an
aspiration — it is enforced by `tests/test_layering.py`, which parses the
import graph and fails the build if any module under `src/engine/` imports an
adapter, and asserts that exactly one module (`src/runner.py`) is allowed to
know both sides exist.

---

## The seam

```
        src/engine/          depends only on ports, config, models
              |
              v
        src/ports/           four ABCs + frozen request/response dataclasses
              ^
              |
      src/adapters/          simulation today, real services tomorrow
              ^
              |
        src/runner.py        the ONLY module that wires the two together
```

To go live you edit `src/runner.py`. That is the whole change, and both sides
of it are already written:

```python
# src/runner.py -- the simulated composition
def build_simulation_services(seed, model_error=None, model_bias=None):
    world = SimulatedWorld(seed, ...)
    return world, SimulatedPaymentGateway(world), \
        SimulatedMessageChannel(world), SimulatedWorkQueue(world)

# src/runner.py -- the real one
def build_live_services(client=None, **kwargs):
    client = client or RazorpayClient.from_env()
    return client, RazorpayPaymentGateway(client, ...), \
        RazorpayMessageChannel(client, ...)
```

Nothing else moves. Not the diagnoser, the constraint gate, the ranker, the
orchestrator, the promise tracker, the metrics, or the ledger schema.
`live_probe()` in the same file demonstrates it: it hands the Razorpay services
to the *same* `Executor` every simulated batch uses, and dispatches through it
unmodified.

The remaining vendors are unwritten, not unspecified:

```python
work_queue = ZendeskQueue(subdomain=..., group_id=...)     # not built
ledger     = PostgresLedgerStore(dsn=...)                  # not built
```

---

## 1. `PaymentGateway`

`src/ports/payment_gateway.py` — current implementation:
`src/adapters/simulation/gateway.py`

### `submit_retry(request: RetryRequest) -> RetryReceipt`

A real implementation must:

| Requirement | Why |
|---|---|
| Be **idempotent on `request.idempotency_key`** | The engine claims the key durably *before* dispatch, then relies on you to swallow a duplicate if it crashes and replays. Stripe/Adyen/Razorpay all accept an idempotency key header — pass ours straight through, do not generate your own. |
| Honour `requested_day` scheduling | `retry_scheduled` is the highest-value action in the whole policy. If you can only retry immediately, its uplift is not what the config claims and you must retune `ACTION_UPLIFT`. |
| Return `accepted=False` rather than raising, for business declines | A hard decline is an outcome, not an error. Raise only for genuine infrastructure failure — the engine logs `execution.rejected` and moves on. |
| Respect card-network retry rules | The gate enforces `MAX_RETRIES` / `NETWORK_RETRY_CAP`, but the network's rules are the real authority. Reject anything that would breach them. |

### `get_payment_state(case_ref, as_of_day, correlation_id) -> PaymentState`

Must report settlement **by any route** — your retry, a nudge the customer
acted on, a bank transfer, a manual payment. The engine deliberately cannot
tell which, and must not be able to: attribution is a reporting concern, not
a policy input.

The hard part in production is that this is a *poll* against an
*event-driven* world. Real shape: a webhook consumer writes settlement events
to a store, and this method reads that store. Do not call the processor's API
per case per decision day — a 2,000-case batch would issue 10,000 calls.

`as_of_day` is a day offset from case open. Map it to wall-clock at the
boundary; the engine's clock is relative on purpose so a batch can be
replayed.

---

## 2. `MessageChannel`

`src/ports/message_channel.py` — current implementation:
`src/adapters/simulation/channel.py`

| Requirement | Why |
|---|---|
| **Idempotent on `idempotency_key`** | Same contract as the gateway. A replayed batch must not double-text a customer. |
| Declare `supported_channels()` honestly | The executor maps actions to channels (`sms_nudge` → `sms`, `card_update_prompt` → `hosted_link`). Return `accepted=False` for anything you cannot deliver rather than silently substituting. |
| Send at `request.send_hour` **local to the customer** | The gate time-shifts sends out of quiet hours and guarantees a legal hour. If you ignore it and fire at a fixed UTC slot, you reintroduce exactly the violations the `baseline` arm exists to demonstrate. |
| Carry `correlation_id` into your provider's metadata | So a delivery failure in Twilio's logs joins back to the case that caused it. |
| Own templates and localisation | The engine sends an *action name*, never copy. Rendering is your side of the line. |

`card_update_prompt` and `reattempt_link` imply a hosted page that outlives
the message. Link lifetime must exceed `HORIZON_DAYS`, or the response-window
model in `config.RESPONSE_DECAY` is wrong.

---

## 3. `WorkQueue`

`src/ports/work_queue.py` — current implementation:
`src/adapters/simulation/work_queue.py`

A separate port from `MessageChannel` on purpose: an escalation reaches a
colleague, not a customer. Different destination, different SLA, and it must
not consume the customer's contact budget.

| Requirement | Why |
|---|---|
| **Idempotent on `idempotency_key`** | Same contract. Duplicate tickets are their own kind of incident. |
| Respect `priority` | `high` is used for disputes and for low-confidence high-value cases. These are the two paths where the engine has explicitly declined to act alone. |
| Surface `reason` to the human | It carries *why* the policy stepped back — "dispute or chargeback filed", "ambiguous diagnosis on INR 24,310.00". A ticket without it is unactionable. |

`promise_followup` is the third action that arrives here, raised by
`engine/promise_tracker.py` when a commitment made to a human is not honoured by
its due day. It carries `priority="high"` and a reason naming the amount and the
date promised, because a follow-up ticket without those is unactionable.

**Known gap, stated plainly:** the engine creates work items but never reads
their resolution. A human clearing a fraud block is invisible to the policy. The
promise tracker narrows this — a broken promise now produces a *new* task rather
than silence — but it still only ever writes. Closing the loop needs a fifth
method (`get_resolution`) and a decision about whether the orchestrator blocks
on it. Not built, not pretended.

---

## 4. `LedgerStore`

`src/ports/ledger_store.py` — implementations:
`adapters/persistence/jsonl_store.py` (default), `memory_store.py` (tests)

Idempotency lives on this port rather than beside it, deliberately: the
claimed-key set must be **as durable as the audit record**. Split them across
two systems and a crash in between lets a replay re-charge a customer.

| Requirement | Why |
|---|---|
| `record_idempotency_key` durable **before returning** | The executor calls it before any side effect. If it returns before the write lands, the guarantee is void. The JSONL adapter `fsync`s for this reason. |
| `append` never overwrites | It is the audit trail. Regulators and the replay feature both depend on it being append-only. |
| Survive process restart | `JsonlLedgerStore(path, resume=True)` replays the key file on construction. A Postgres implementation gets this free; anything in-memory does not and must not be used in production. |
| Tolerate a torn final record | A crash mid-write leaves a partial line. The JSONL adapter skips it rather than refusing to start — see `test_a_torn_final_line_does_not_break_resume`. |

A production implementation is a table with a unique index on
`idempotency_key` and an insert-on-conflict-do-nothing claim. `has_key` /
`record_key` collapse into one atomic statement, which is strictly better
than the two-step the file adapter is forced into.

---

## What genuinely changes when you go live

Nothing in the engine — but four things outside it become your problem:

1. **The clock stops being a loop.** `RecoveryOrchestrator.run_case` walks
   day 0 → 14 in one process. In production a case is long-lived: persist
   `LiveState` between decisions and drive them from a scheduler. The
   orchestrator's structure survives; its `while` loop does not.
2. **`config.ACTION_UPLIFT` is currently invented.** Every number is
   illustrative. Ship with the policy in shadow mode, log decisions without
   executing, and fit these from observed outcomes before trusting a single
   figure the report prints.
3. **The counterfactual disappears.** `SimulatedWorld.counterfactual()` is an
   oracle no production system has. Incremental recovery then requires a real
   randomised holdout — assign cases to `control` on ingest and never touch
   them. The reporting code already reads a `control` arm, so this is a
   wiring change; but without it, every "incremental" number becomes
   unmeasurable, and you are back to reporting gross.
4. **Ground truth for diagnosis disappears too.** `diagnosis_accuracy` is
   scored against `true_root_cause`, which only the simulator knows. In
   production you would proxy it from downstream outcomes or manual review
   samples.

---

## Testing an adapter you write

The port ABCs are the contract; the simulation adapters are worked examples.
A new implementation should be able to pass the same shape of test as
`tests/test_infrastructure.py::IdempotencyTests` with your class substituted:

- executing the same `(case_ref, action, attempt_n)` twice performs the side
  effect once
- the key is durable before the side effect, verified by injecting a
  dispatcher that raises
- a distinct `attempt_n` is a distinct key

If your adapter passes those three, the engine will not be able to tell it
from the simulator — which is the entire point of the seam.

`tests/test_razorpay_adapter.py` is the worked example of doing this for a real
vendor: 41 tests, no network and no credentials, because `RazorpayClient` takes
an injectable `transport` callable. Build yours the same way and the tests that
matter — the ones asserting you did *not* charge, did *not* substitute a
channel, did *not* send into quiet hours — stay runnable in CI.
