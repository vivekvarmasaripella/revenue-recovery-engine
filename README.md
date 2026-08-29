# AI Revenue Recovery — recovery policy engine

A recovery policy engine for failed card payments. It diagnoses the root
cause under genuine uncertainty, picks the highest **net-value** intervention
under a hard compliance gate, executes it over a 14-day clock, and reports
**incremental recovery against a holdout control arm** — with a replayable,
append-only audit ledger.

Batches run against a simulator by default. The architecture is not simulated:
the engine talks to four ports and cannot see what is behind them, and two of
those ports have **real Razorpay test-mode adapters** you can point it at with
`--live-probe`. See [INTEGRATION.md](INTEGRATION.md).

## Quickstart

```bash
python3 main.py --n 2000 --seed 42       # batch report
python3 main.py --explain evt_00007      # full decision trace for one case
python3 main.py --promise-demo           # + promise-to-pay tracking
python3 main.py --live-probe             # run the engine on real Razorpay adapters
python3 -m unittest discover -s tests -t .
```

Python 3.9+, standard library only.

| Flag | Meaning |
|---|---|
| `--n` | batch size (default 2000) |
| `--seed` | RNG seed (default 42) |
| `--explain EVENT_ID` | drill into one case: posterior, candidates, gate, timeline |
| `--resume` | append to an existing ledger, skipping already-executed actions |
| `--ledger-out` / `--log-out` | output paths |
| `--no-log` | disable structured logging |
| `--model-error` | sigma of symmetric belief-vs-truth scatter (default 0 = oracle) |
| `--model-bias` | scales true intervention effectiveness; 0.7 = they really work 30% less well than believed |
| `--promise-demo` | record a promise to pay on every human-handled case, verify it, re-escalate breaks |
| `--live-probe` | run the real engine against real Razorpay test-mode adapters (read-only) |
| `--live-send-to` | with `--live-probe`, also create a real payment link and notify an address. Refused without `--live-probe` rather than ignored — it is the one flag that reaches a person |

## Why "incremental", not "gross"

A large share of failed payments self-cure — the customer pays anyway,
unprompted. Reporting "we sent emails and ₹X arrived" counts money that was
coming regardless. Three design choices follow from taking that seriously:

**1. Self-cure is a hazard, not a coin flip.** Each case gets a *cure day*
sampled from a per-cause daily hazard (`config.CURE_HAZARD`) — insufficient
funds spikes around payday; an expired card essentially never cures. Actions
resolve over a *response window*, not instantly. So an intervention genuinely
races the cure: contacting on day 2 when the customer was going to pay on day
3 is a false positive we **discover**, not one assumed away at setup.

**2. Every arm runs on the same clock.** Control is a real holdout that polls
the same gateway over the same 14 days. If control resolved instantly while
the agent took two weeks, the uplift number would compare two different worlds.

**3. Outcomes and spend are partitioned, not averaged.** Recovery splits into
*incremental* (money that was not coming otherwise — the only number ours to
claim) and *accelerated* (they were paying anyway; we got there first — real
value, but not incremental). Spend splits three ways: *productive*, *wasted on
customers who paid regardless*, and *bought nothing*. Every rupee lands in
exactly one bucket.

An earlier version reported a false-positive **contact rate** instead. It was
withdrawn because it contradicted its own flagship case: it counted only
contact actions, so a baseline burning three retries on a self-curer scored
zero, and its denominator was touches, which flattered whichever arm contacted
late — after the early self-curers had already paid and closed. Currency has
neither failure mode.

**4. Waiting is a priced option.** The recovery term is exactly neutral to
delay (survival telescopes), so what decides timing is the intervention cost
*saved* when a customer cures before we spend, against a per-day delay cost.
Nothing instructs the engine to wait; it acts on day 0 for a dead card and
waits past the payday spike for insufficient funds because the arithmetic says
so.

## Confidence that means something

The engine never sees the true cause. It sees a decline code, which is a
**noisy emission** of it (`config.EMISSION`), and inverts it by Bayes:

```
P(cause | code)  ∝  P(code | cause) · P(cause)
```

`expired_card` is emitted by one cause, so it collapses to ~1.0 confidence.
`do_not_honor` is emitted by three — insufficient funds, an issuer fraud
rule, and a velocity block — and lands near `{funds .40, velocity .35, fraud
.25}`. The confidence number moves because the ambiguity is real.

The ranker does **not** threshold that posterior and route. It scores every
action against every plausible cause, weighted by belief:

```
E[net_value(a)] = Σ_c P(c|code) · [ uplift(c,a)·P(not self-cure|c)·amount − risk(c,a)·amount ] − costs
```

Retrying is excellent for a velocity block and invites chargebacks on a
genuine fraud block. Under an ambiguous code that action is penalised
automatically — conservative behaviour falls out of the arithmetic rather
than being bolted on. A confidence threshold survives only as a *second*
gate: genuinely unsure **and** a lot of money → a human looks at it.

## Architecture

```
src/
  ports/            PaymentGateway · MessageChannel · WorkQueue · LedgerStore
  engine/           diagnoser → candidates → constraint gate → ranker
                    → executor → orchestrator          (ports only, no adapters)
                    promise_tracker                    (ports only)
  adapters/
    simulation/     SimulatedWorld + the three simulated services
    razorpay/       real test-mode PaymentGateway + MessageChannel
    persistence/    JSONL (default) · in-memory (tests)
  observability/    structured logging, correlation id threaded end to end
  runner.py         composition root — the only module that wires both sides
```

`tests/test_layering.py` parses the import graph and fails the build if
engine code imports an adapter, if an adapter imports the engine, or if any
module other than `runner.py` knows about both sides.

### The real adapters

`src/adapters/razorpay/` implements two of the four ports against Razorpay's
actual REST API, in the standard library — no SDK, so `requirements.txt` stays
empty. `submit_retry` captures an authorised payment; `get_payment_state` reads
settlement; the channel creates a Payment Link, which is both the hosted page
and the SMS/email that carries it.

Swapping them in is the edit INTEGRATION.md promises and nothing else — the two
factories in `runner.py`:

```python
build_simulation_services(seed)   # SimulatedWorld + three simulated services
build_live_services()             # RazorpayClient + gateway + channel
```

`python3 main.py --live-probe` runs that swap end to end: it authenticates,
prints what the channel can honestly deliver, and drives the **same `Executor`
every simulated batch uses** through the Razorpay gateway. Needs
`RAZORPAY_KEY_ID` / `RAZORPAY_KEY_SECRET`.

Four things worth knowing before pointing it at anything:

- **Read-only by default.** The probe creates nothing and charges nothing.
  `--live-send-to EMAIL_OR_PHONE` is required before a real link is created and
  a real message sent.
- **Live keys are refused.** A key id that is not `rzp_test_…` raises unless
  `RAZORPAY_ALLOW_LIVE=1`. The adapter can capture payments; the cost of a
  mis-set environment variable is somebody's real card.
- **A case with no payment behind it is never charged.** Synthetic ids like
  `evt_00007:agent` correspond to nothing at Razorpay, so `submit_retry`
  declines with a reason instead of inventing a payment. That is what makes
  pointing live services at a simulated batch harmless.
- **The channel refuses what it cannot do.** WhatsApp is a separate Razorpay
  product, so it is not in `supported_channels()` and `whatsapp_nudge` is
  declined rather than quietly delivered as an SMS. Payment Links also cannot be
  scheduled, so a send whose hour falls inside quiet hours is declined rather
  than fired early — the gate went to the trouble of time-shifting it and this
  adapter will not undo that.

`tests/test_razorpay_adapter.py` drives all of it through an injected transport:
41 tests, no network, no credentials.

### Promise to pay

A case that reaches a person usually produces a commitment — *I'll pay by
Thursday*. Nothing was remembering it: the ticket closed, the money was never
checked for, and a broken promise vanished. `src/engine/promise_tracker.py`
closes that loop — record, wait out the window, ask the gateway, and re-escalate
a break as a high-priority task through the same `Executor` (so a replayed batch
cannot raise the same follow-up twice).

Off by default, because **the due date is modelled, not observed** — nothing
here talks to a support agent. The *outcome* is not modelled: whether the money
arrives is read from the gateway like any other settlement.

**The due date is priced, not picked.** A commitment only tests anything once
the customer has stopped being someone who might have paid anyway, so it falls
due on the first day the *remaining* self-cure risk drops below
`PROMISE_DUE_SELFCURE_FLOOR` — marginalised over the diagnosis posterior, the
same survival model that decides every other timing question:

| observed code | falls due | why |
|---|---|---|
| `expired_card` | day 2 | never self-cures, so nothing to wait for |
| `3ds_abandon` | day 2 | the ones who re-attempt do it immediately |
| `generic_decline` | day 5 | mixed belief |
| `do_not_honor` | day 8 | part insufficient-funds, part fraud/velocity |
| `insufficient_funds` | day 13 | wait out the payday spike |

Note the direction. Asking instead *"have many of them cured by now"* pushes the
due date to the **end** of the horizon for precisely the customers who were
never going to pay unprompted — backwards. And it is computed from the
posterior, never `true_root_cause`: that is oracle data the policy may not see,
and using it here would smuggle the "beliefs correct by construction" defect
back in through a module nobody would think to check.
`test_it_never_reads_the_true_cause` greps the module to keep it out.

A customer who breaks `MAX_BROKEN_PROMISES` is no longer offered the lever —
the same stopping-rule shape as the contact and retry caps. It is unit-tested
but **does not bind in this batch**: the synthetic generator gives every event a
distinct customer, so no customer ever gets a second promise. It is doing no
work in any number below.

`--promise-demo` on the standard batch:

```
promises recorded         83          kept 14          broken 69
broken and re-escalated   69          breaks caught    100.0%
```

**Read the 17% keep rate correctly.** It is a fact about *which* cases reach a
human — disputes and fraud holds, whose causes barely self-cure by
construction. No policy change here would move that number, and a tracker
reporting a high keep rate would be telling you it only recorded the easy ones.

The number this feature is accountable for is the other one: **100% of broken
promises raised a follow-up task** instead of being silently lost. That is the
leak it closes. It costs ₹8,280 in follow-up time on this batch, which is
counted in the arm's spend rather than hidden beside it.

### Constraint gate

Hard, deterministic, runs **before** pricing. Caps are checked against
`LiveState`, which accumulates as the agent acts — so "max 4 contacts / 14
days" binds against this run's own touches, not a snapshot frozen at ingest.

Opt-out · quiet hours · contact cap · retry + network caps · **concession
ceiling → approval task raised on the work queue and the case halts** ·
**dispute filed → all automated activity halted, straight to mandatory human
review**.

Both human-routing paths create a real work item and stop the case. An earlier
version set a `human_review` flag for the concession ceiling, wrote a rationale
saying an approval task had been raised, and then dispatched the ranker's
next-best action anyway — so a case the ledger recorded as awaiting review ran
on fully automated. `tests/test_temporal.py::ConcessionApprovalHaltTests`
asserts the work item exists, not just the flag.

Quiet hours is where the arms diverge instructively: the agent *time-shifts*
into a legal send hour, while the fixed-slot baseline fires anyway and the
violation is recorded. Hence `compliance violations: baseline 1,263 · agent 0`.

### Idempotency

Keys derive from `(case_ref, action, attempt_n)` and are **claimed in the
ledger before the side effect**. A crash between claim and dispatch loses one
retry; a crash between dispatch and claim would double-charge a customer — the
cheaper failure is the one we choose. Ports are independently required to be
idempotent on the same key, so the layers cover each other. `--resume`
replays the key file on startup, so a batch killed mid-run re-executes nothing.

**What `--resume` does not do.** It restores the claimed-key set, not the case.
`LiveState` advances only on a fresh execution, so a resumed case rebuilds its
contact and retry counters from zero, and its ledger record reports
`n_touches = 0` and `cost = 0` for work the first run really performed. The
safety property holds — nothing is dispatched twice — but a report produced
from a resumed batch understates effort and spend, and should not be compared
against a clean run. Restoring the rest needs the per-touch detail read back out
of the ledger, which nothing currently does (see below).

The promise tracker inherits that limitation exactly. It looks for a handoff in
`record["touches"]` to know when a commitment was made; on a resumed batch no
touch is re-executed, so every case reports `promise_skipped_reason =
"no_handoff_touch"` and **the promise section disappears rather than showing a
degraded number**. That is the intended direction — silence beats a break-rate
computed from a replay — but it means `--resume --promise-demo` is not a
combination to demo from.

### Config validation

`config.validate()` runs before anything else and raises `ConfigError` on a
missing hazard row, a wrong-length hazard, a probability outside [0,1], priors
that do not sum to 1, an uplift keyed to a typo'd action name, a send hour
inside quiet hours, or a customer-facing action with no price. These would not
crash — they would silently read as `0.0` and quietly bias every reported
number. That is the failure mode being prevented.

## Example run (`--n 2000 --seed 42`)

```
metric                                   control      baseline         agent
gross recovered                       416,682.95    572,836.11  1,124,751.51
  of which incremental                      0.00    156,153.16    708,068.56
cost incurred                               0.00     51,916.60     41,026.80
contacts per recovery                       0.00          4.09          1.43
wasted: spent on self-curers                0.00      7,175.40      4,684.41
compliance violations                          0          1263             0
constraint-gate blocks                         0             0          2308
diagnosis accuracy                         82.4%         82.4%         82.4%
------------------------------------------------------------------------------
NET INCREMENTAL                             0.00    104,236.56    667,041.76
```

### Read this honestly

**`ACTION_UPLIFT` is invented.** A 0.55 conditional success rate for one
card-update prompt is generous, and compounding it across repeats produces
the ~68% recovery on expired cards seen above. The arithmetic is internally
consistent; the inputs are not fitted to anything real. Every absolute number
here is a demonstration of the machinery, not a forecast.

**The delay cost is a judgement call.** `DELAY_COST_PER_DAY_RATE` decides
every timing decision the engine makes, and it is set to a plausible figure
rather than a measured one. Raise it and the engine acts sooner everywhere;
lower it and it waits. That single constant deserves scrutiny before anyone
reads meaning into the timing histograms.

## Is the number real?

Two separate objections. Only one is answered by re-running.

### Is seed 42 a lucky sample?

Twenty independent batches, arms plotted separately, because a ratio hides
which side moved:

| arm | median net incremental | spread (CV) |
|---|---|---|
| agent | Rs 6,25,161 | **5.8%** |
| baseline | Rs 98,175 | **12.3%** |

The agent/baseline ratio ranges 4.97x-8.04x, which looks alarmingly wide until
the arms are separated: the baseline swings **2.1x wider** than the agent. The
ratio band is denominator noise, not agent instability. The agent beats the
baseline on all twenty seeds.

### Does the agent win because its beliefs are correct by construction?

This is the one that invalidates rather than qualifies, and until recently the
answer was yes. The simulated world resolved outcomes by reading the very same
`ACTION_UPLIFT` and `CURE_HAZARD` the ranker prices with, so the agent did not
estimate the outcome model -- it *had* it, exactly, for free. Every figure was
an upper bound available only to an oracle.

The world now takes its own parameters (`config.build_world_parameters`),
perturbed away from what the engine believes. Median agent net incremental
across the same twenty seeds:

| world vs belief | agent median | vs oracle |
|---|---|---|
| beliefs exact (oracle) | Rs 6,25,161 | — |
| symmetric scatter, sigma 0.25 | Rs 6,19,332 | -1% |
| **interventions really 30% weaker** | Rs 4,74,521 | **-24%** |
| **interventions really 50% weaker** | Rs 3,31,967 | **-47%** |

Symmetric scatter barely registers, and that is not robustness -- it is a
weak test. Scatter mostly preserves the *order* of actions, and a ranker only
needs the order; cells that jitter up help as much as cells that jitter down.
**Systematic optimism is the real exposure**, and it costs up to half the
headline. A team setting these constants from published benchmarks does not
make symmetric errors; it makes optimistic ones, which is exactly how the
constants here were set.

Two things survive that: the agent still beats the baseline in every scenario,
and it beats it by *more* under optimism (6.4x to 13.6x), because when
interventions are weaker than believed, being selective about which ones to
buy matters more, not less. Reproduce with
`--model-error 0.25 --model-bias 0.5`.

## What is deliberately not built

- **A full live run** — the Razorpay adapters are real and tested, and
  `--live-probe` drives the engine through them, but no end-to-end batch has
  been run against real money. `WorkQueue` and `LedgerStore` still have no real
  implementations; the seams are specified in [INTEGRATION.md](INTEGRATION.md).
- **Work-item resolution loop** — the engine creates human tasks and now
  re-escalates a broken promise, but still never reads a ticket's *resolution*.
  A human clearing a fraud block remains invisible to the policy.
- **Long-lived cases** — the orchestrator walks 14 days in one process rather
  than persisting `LiveState` between scheduler-driven decisions.
- **Learning loop** — `ACTION_UPLIFT` is static. See below for exactly where it
  would plug in.
- **B2B receivables** — promise-to-pay is built; the wider AR state machine
  (invoice ageing, dunning by segment, partial settlement) is not.
- **Policy-vs-policy replay CLI** — the determinism it needs already exists
  and is tested; the comparison tooling is not written.
- **A ledger reader** — `decision_ledger.jsonl` is written and never read back.
  "Replayable" here means deterministic re-execution from the seed, which is
  real and tested; reconstructing a run from its ledger is not built. Only the
  keys file is re-read, on `--resume`.

### Where the learning loop plugs in

Not built, but the shape is fixed by what already exists, so it is worth being
precise rather than gesturing at "we'd add ML".

Every ledger record already pairs a decision with its outcome: the posterior the
choice was made under, the action, the day, the cost, and whether the money
arrived. That is exactly a contextual-bandit training row — the missing piece is
not data, it is that `config.ACTION_UPLIFT` is a constant rather than a
posterior.

The seam is `ranker.value_under_cause`, which reads one number:

```python
uplift = config.ACTION_UPLIFT.get(cause, {}).get(action, 0.0)
```

Replace that lookup with a `Beta(α, β)` per `(cause, action)` cell, seeded at
today's constants as the prior, and updated from ledger outcomes:

- **success** — settlement inside the response window, and the counterfactual
  says the customer would not have self-cured. That second condition is what the
  holdout arm is for, and it is why the control arm has to survive into
  production rather than being a simulation convenience.
- **failure** — the window closed unpaid.
- **neither** — the customer self-cured first. Not evidence about the action;
  dropping these rows is the difference between learning uplift and learning
  which customers were going to pay anyway.

Sample a value per decision instead of reading the mean and the ranker becomes
Thompson sampling with no change to its arithmetic — the marginalisation over
the posterior, the survival term, the option value of waiting, and the
constraint gate all price a sampled uplift exactly as they price a constant one.
Exploration is then bounded by the gate rather than by an ε parameter, which
matters: a bandit is allowed to try a worse action, never a non-compliant one.

Two things would have to be built alongside it, and both are real work: the
ledger reader that does not exist yet, and a shadow-mode deployment to fit the
priors before any of it is trusted — `ACTION_UPLIFT`'s current values are
invented, and a bandit seeded with an invented prior converges faster to
somewhere wrong.

## Dashboard

`dashboard.html` is a self-contained results page: the three-arm ledger, the
spend partition, first-touch timing per cause, and a case inspector built
around a 14-day race track showing each arm against the self-cure day the
policy never sees. Eight cases cover distinct behaviours — waiting out a
payday spike, pure restraint, a dispute halt, the low-confidence gate, an
opt-out block, and spend that bought nothing.

Two panels answer the questions a reader asks before believing any of it:

- **Is the number real?** — the seed sweep, plus agent *and* baseline plotted
  together across the belief-error scenarios. The agent's headline falls 47%
  under systematic optimism while its multiple over the baseline *widens* from
  6.4x to 13.6x. That chart is the answer to "isn't it just winning because you
  rigged the simulation", and it is now on the page rather than buried in this
  file.
- **Promises to pay** — the record → kept/broken → re-escalated funnel, the
  spread of due dates across the horizon (evidence they are derived per case,
  not a fixed window), and the kept share by true root cause, which is what
  explains the low keep rate.

Regenerate after any engine change. This rewrites both the sidecar JSON and the
payload embedded in `dashboard.html` itself:

```bash
python3 tools/export_dashboard_data.py     # ~85s: the robustness sweep is 80 batches
SKIP_ROBUSTNESS=1 python3 tools/export_dashboard_data.py   # ~3s, hides that panel
```
