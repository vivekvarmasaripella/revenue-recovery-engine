"""Build the JSON payload the dashboard embeds."""
import json
import statistics
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.adapters.persistence.memory_store import InMemoryLedgerStore
from src.generator import generate_events
from src.metrics import action_breakdown, recovery_rate_by_cause, summarize
from src.observability.logging import StructuredLogger
from src.runner import run_batch

SEED, N = 42, 2000

LANDING_CASE = "evt_00019"
EXPECTED_CASES = 8

LABELS = {
    "evt_00019": "Agent waits out the payday spike",
}
NOTES = {
    "evt_00019": "The baseline burns four touches on a customer who pays on day 12 "
                 "regardless. The agent declines to act three times — you can see "
                 "the option value of waiting ranked second — then acts once on day 9.",
}
FALLBACK_LABEL = [
    "Restraint: never touched, paid anyway",
    "Dispute filed — all automation halted",
    "Ambiguous diagnosis on a large balance",
    "Dead card: act immediately, no reason to wait",
    "One code, three possible causes",
    "Opted out — every contact blocked",
    "Nothing works: spend that bought nothing",
]
FALLBACK_NOTE = [
    "Every candidate action priced below the option value of doing nothing, so the "
    "engine spent nothing. The money arrived on its own.",
    "A chargeback halts every automated path. The only survivors of the gate are "
    "no_action and a mandatory human review.",
    "Confidence sits below the threshold and the balance is large, so the second gate "
    "overrides the ranker and routes it to a person.",
    "An expired card essentially never self-cures, so waiting buys nothing and the "
    "engine acts on day zero.",
    "The decline code is emitted by three different causes. The engine scores each "
    "action against all three, weighted by belief.",
    "The customer has opted out. Every customer-facing action is removed before "
    "ranking; only internal review remains.",
    "The engine acted, the actions failed, and the customer never paid. This spend "
    "sits in the bought-nothing bucket.",
]


def build_payload(seed=SEED, n=N, robustness=True):
    """The dashboard's embedded data. Returns the dict rather than writing it,
    so the case selectors can be tested without a file side effect."""
    records = run_batch(generate_events(n, seed=seed), seed,
                        InMemoryLedgerStore(), StructuredLogger(enabled=False))

    by_event = {}
    for r in records:
        by_event.setdefault(r["event_id"], {})[r["arm"]] = r

    def pick(predicate, limit=1, exclude=()):
        out = []
        for eid, arms in by_event.items():
            if eid in exclude or len(arms) < 3:
                continue
            if predicate(arms):
                out.append(eid)
                if len(out) >= limit:
                    break
        return out

    chosen = []
    chosen += [LANDING_CASE]
    # Pure restraint: agent never touches, customer pays anyway.
    chosen += pick(lambda a: a["agent"]["n_touches"] == 0 and a["agent"]["would_self_cure"]
                   and a["baseline"]["cost_incurred"] > 15, exclude=chosen)
    # Dispute -> mandatory human review.
    chosen += pick(lambda a: "dispute_filed" in " ".join(a["agent"]["constraints_blocked"]),
                   exclude=chosen)
    # Ambiguous code, high value -> low-confidence human gate.
    chosen += pick(lambda a: a["agent"]["human_review"] and a["agent"]["diagnosis_confidence"] < 0.55
                   and a["agent"]["amount_at_risk"] > 8000, exclude=chosen)
    # Expired card: acts immediately, wins money control never sees.
    chosen += pick(lambda a: a["agent"]["true_root_cause"] == "expired_card"
                   and not a["agent"]["would_self_cure"] and a["agent"]["recovered"]
                   and a["agent"]["touches"] and a["agent"]["touches"][0]["day"] == 0
                   and a["agent"]["amount_at_risk"] > 3000, exclude=chosen)
    # Ambiguous do_not_honor where marginalisation steers the choice.
    chosen += pick(lambda a: a["agent"]["observed_code"] == "do_not_honor"
                   and a["agent"]["n_touches"] > 0 and not a["agent"]["human_review"]
                   and a["agent"]["amount_at_risk"] > 2000, exclude=chosen)
    # Opted out: gate blocks every contact.
    chosen += pick(lambda a: "opted_out" in " ".join(a["agent"]["constraints_blocked"])
                   and a["agent"]["amount_at_risk"] > 1500, exclude=chosen)
    # Nothing works.
    chosen += pick(lambda a: not a["agent"]["recovered"] and a["agent"]["n_touches"] >= 2,
                   exclude=chosen)
    cases = []
    for i, eid in enumerate(chosen):
        arms = by_event[eid]
        ref = arms["agent"]
        label = LABELS.get(eid, FALLBACK_LABEL[i - 1] if i >= 1 else "Case")
        note = NOTES.get(eid, FALLBACK_NOTE[i - 1] if i >= 1 else "")
        cases.append({
            "event_id": eid,
            "label": label,
            "note": note,
            "amount": ref["amount_at_risk"],
            "currency": ref["currency"],
            "observed_code": ref["observed_code"],
            "true_root_cause": ref["true_root_cause"],
            "posterior": ref["diagnosis_posterior"],
            "confidence": ref["diagnosis_confidence"],
            "diagnosis_correct": ref["diagnosis_correct"],
            "cure_day": ref["counterfactual_cure_day"],
            "would_self_cure": ref["would_self_cure"],
            "blocked": sorted(set(ref["constraints_blocked"])),
            "gate_notes": sorted(set(ref["gate_notes"])),
            "human_review": ref["human_review"],
            "arms": {
                arm: {
                    "touches": [{
                        "day": t["day"], "action": t["action"],
                        "ev": t["expected_value"], "cost": t["cost"],
                        "candidates": t.get("candidates", [])[:5],
                    } for t in arms[arm]["touches"]],
                    "recovered": arms[arm]["recovered"],
                    "recovery_day": arms[arm]["recovery_day"],
                    "cost": arms[arm]["cost_incurred"],
                    "attributed_to": arms[arm]["attributed_to"],
                    "stop_reason": arms[arm]["stop_reason"],
                } for arm in ("control", "baseline", "agent")
            },
        })

    # First-touch timing per cause, agent arm.
    timing = {}
    for cause in config.TRUE_ROOT_CAUSES:
        rows = [r for r in records if r["arm"] == "agent" and r["true_root_cause"] == cause]
        hist = {}
        for r in rows:
            key = r["touches"][0]["day"] if r["touches"] else "none"
            hist[str(key)] = hist.get(str(key), 0) + 1
        timing[cause] = {"hist": hist, "n": len(rows),
                         "cure_total": round(config.CURE_TOTAL[cause], 4)}

    payload = {
        "robustness": build_robustness(n) if robustness else None,
        "meta": {"n": n, "seed": seed, "horizon": config.HORIZON_DAYS,
                 "cadence": config.DECISION_CADENCE_DAYS,
                 "currency": "INR"},
        "summary": {arm: summarize(records, arm) for arm in ("control", "baseline", "agent")},
        "by_cause": {arm: recovery_rate_by_cause(records, arm)
                     for arm in ("control", "baseline", "agent")},
        "actions": action_breakdown(records, "agent"),
        "timing": timing,
        "cases": cases,
    }

    return payload


def build_robustness(n, n_seeds=20):
    """Two questions the headline cannot answer on its own:

      1. Is seed 42 a lucky sample?  -> sweep seeds, plot the arms separately.
         A ratio hides which side moved; three lines do not.
      2. Does the agent only win because its beliefs are correct by
         construction?  -> perturb the world away from what the engine believes.

    Skippable with SKIP_ROBUSTNESS=1 during fast iteration; the dashboard hides
    the panel rather than showing stale numbers.
    """
    if os.environ.get("SKIP_ROBUSTNESS") == "1":
        return None

    seeds_rows = []
    for seed in range(1, n_seeds + 1):
        records = run_batch(generate_events(n, seed=seed), seed,
                            InMemoryLedgerStore(), StructuredLogger(enabled=False))
        s = {a: summarize(records, a) for a in ("control", "baseline", "agent")}
        seeds_rows.append({"seed": seed,
                           "control": round(s["control"]["net_incremental"], 2),
                           "baseline": round(s["baseline"]["net_incremental"], 2),
                           "agent": round(s["agent"]["net_incremental"], 2)})

    scenarios = []
    for label, model_error, model_bias in (("beliefs exact", 0.0, 1.0),
                                           ("scatter s=0.25", 0.25, 1.0),
                                           ("optimistic x0.7", 0.25, 0.7),
                                           ("optimistic x0.5", 0.25, 0.5)):
        agent_vals, base_vals = [], []
        for seed in range(1, n_seeds + 1):
            records = run_batch(generate_events(n, seed=seed), seed,
                                InMemoryLedgerStore(), StructuredLogger(enabled=False),
                                model_error=model_error, model_bias=model_bias)
            agent_vals.append(summarize(records, "agent")["net_incremental"])
            base_vals.append(summarize(records, "baseline")["net_incremental"])
        scenarios.append({
            "label": label, "model_error": model_error, "model_bias": model_bias,
            "agent_median": round(statistics.median(agent_vals), 2),
            "baseline_median": round(statistics.median(base_vals), 2),
            "agent_min": round(min(agent_vals), 2),
            "agent_max": round(max(agent_vals), 2),
        })

    return {"seeds": seeds_rows, "scenarios": scenarios, "n_seeds": n_seeds}


def main():
    payload = build_payload()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "ledger_output", "dashboard_data.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {out}")
    print("cases:", [(c['event_id'], c['label']) for c in payload['cases']])


if __name__ == "__main__":
    main()
