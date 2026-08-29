import collections
import statistics

from . import config


def _rows(records, arm):
    return [r for r in records if r["arm"] == arm]


def summarize(records, arm):
    rows = _rows(records, arm)
    n = len(rows)

    recovered_rows = [r for r in rows if r["recovered"]]
    recovered_amount = sum(r["recovered_amount"] for r in recovered_rows)
    cost = sum(r["cost_incurred"] for r in rows)

    # Incremental: recovered AND the customer would NOT have paid unprompted.
    # This is the only number that is ours to claim.
    incremental_rows = [r for r in recovered_rows if not r["would_self_cure"]]
    incremental_amount = sum(r["recovered_amount"] for r in incremental_rows)

    # Accelerated: they were going to pay anyway, we just got there first.
    # Real value (cash timing, churn) but NOT incremental recovery.
    accelerated = [
        r for r in recovered_rows
        if r["would_self_cure"] and r["recovery_day"] is not None
        and r["counterfactual_cure_day"] is not None
        and r["recovery_day"] < r["counterfactual_cure_day"]
    ]
    days_saved = [r["counterfactual_cure_day"] - r["recovery_day"] for r in accelerated]

    contacts = sum(r["n_contacts"] for r in rows)

    # Spend partitioned by what it actually bought. Every event falls in
    # exactly one bucket, and the three sum to total cost.
    #
    # This replaces an earlier "false-positive contact rate", which was
    # unusable for two reasons: it counted only CONTACT actions, so a
    # baseline burning three retries on a self-curer scored zero; and its
    # denominator was touches, so an arm that contacts late -- after the
    # early self-curers have already paid and closed -- looked restrained
    # when it was merely lucky about ordering. Currency has neither problem.
    productive_spend = sum(
        r["cost_incurred"] for r in rows if r["recovered"] and not r["would_self_cure"])
    wasted_self_cure = sum(
        r["cost_incurred"] for r in rows if r["would_self_cure"])
    wasted_no_recovery = sum(
        r["cost_incurred"] for r in rows if not r["recovered"] and not r["would_self_cure"])

    touched = [r for r in rows if r["n_touches"] > 0]
    touched_self_curers = [r for r in touched if r["would_self_cure"]]

    # Promise to pay. `.get` throughout, because these fields only exist on a
    # run started with --promise-demo and the report must not require them.
    #
    # The number this feature is accountable for is the LAST one. A low keep
    # rate is a fact about customers who are mid-dispute or mid-fraud-review --
    # the causes that reach a human barely self-cure by construction -- and no
    # policy change here would move it. What the tracker controls is whether a
    # broken promise produces a follow-up task or is silently lost, and that is
    # break_detection_rate.
    promised = [r for r in rows if r.get("promise_status")]
    kept = [r for r in promised if r["promise_status"] == "kept"]
    broken = [r for r in promised if r["promise_status"] == "broken"]
    reescalated = [r for r in broken if r.get("promise_followup_raised")]

    violations = sum(r["compliance_violation_count"] for r in rows)
    blocks = sum(r["constraints_blocked_count"] for r in rows)
    human = sum(1 for r in rows if r["human_review"])
    no_touch = sum(1 for r in rows if r["n_touches"] == 0)
    diag_correct = sum(1 for r in rows if r.get("diagnosis_correct"))
    confidences = [r["diagnosis_confidence"] for r in rows]
    recovery_days = [r["recovery_day"] for r in recovered_rows if r["recovery_day"] is not None]

    return {
        "arm": arm,
        "n": n,
        "amount_at_risk": sum(r["amount_at_risk"] for r in rows),
        "recovered_amount": recovered_amount,
        "recovered_count": len(recovered_rows),
        "recovery_rate": len(recovered_rows) / n if n else 0.0,
        "incremental_amount": incremental_amount,
        "incremental_count": len(incremental_rows),
        "cost": cost,
        "net_incremental": incremental_amount - cost,
        "accelerated_count": len(accelerated),
        "median_days_saved": statistics.median(days_saved) if days_saved else 0.0,
        "touches": sum(r["n_touches"] for r in rows),
        "contacts": contacts,
        "contacts_per_recovery": (contacts / len(recovered_rows)) if recovered_rows else 0.0,
        "productive_spend": productive_spend,
        "wasted_spend_self_cure": wasted_self_cure,
        "wasted_spend_no_recovery": wasted_no_recovery,
        "wasted_spend_total": wasted_self_cure + wasted_no_recovery,
        "events_touched": len(touched),
        "events_touched_that_self_cured": len(touched_self_curers),
        "touched_self_cure_rate": (len(touched_self_curers) / len(touched)) if touched else 0.0,
        "cost_per_incremental": (cost / incremental_amount) if incremental_amount else 0.0,
        "promises_recorded": len(promised),
        "promises_kept": len(kept),
        "promises_broken": len(broken),
        "promises_reescalated": len(reescalated),
        "promise_keep_rate": (len(kept) / len(promised)) if promised else 0.0,
        "promise_break_detection_rate": (len(reescalated) / len(broken)) if broken else 0.0,
        "promise_followup_cost": sum(r.get("promise_followup_cost", 0.0) for r in rows),
        "promises_skipped": sum(1 for r in rows if r.get("promise_skipped_reason")),
        "compliance_violations": violations,
        "constraint_blocks": blocks,
        "human_review": human,
        "human_review_rate": human / n if n else 0.0,
        "no_touch_rate": no_touch / n if n else 0.0,
        "diagnosis_accuracy": diag_correct / n if n else 0.0,
        "mean_confidence": (sum(confidences) / n) if n else 0.0,
        "median_days_to_recovery": statistics.median(recovery_days) if recovery_days else 0.0,
    }


def recovery_rate_by_cause(records, arm):
    rows = _rows(records, arm)
    agg = {}
    for r in rows:
        d = agg.setdefault(r["true_root_cause"], {"n": 0, "rec": 0})
        d["n"] += 1
        d["rec"] += 1 if r["recovered"] else 0
    return {c: (v["rec"] / v["n"] if v["n"] else 0.0) for c, v in agg.items()}


def action_breakdown(records, arm):
    counts = {}
    for r in _rows(records, arm):
        if not r["touches"]:
            counts["(no touch)"] = counts.get("(no touch)", 0) + 1
        for t in r["touches"]:
            counts[t["action"]] = counts.get(t["action"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def print_report(records):
    control = summarize(records, "control")
    baseline = summarize(records, "baseline")
    agent = summarize(records, "agent")
    arms = (control, baseline, agent)

    money = lambda x: f"{x:,.2f}"          # noqa: E731
    pct = lambda x: f"{x * 100:.1f}%"      # noqa: E731
    num = lambda x: f"{x:.0f}"             # noqa: E731
    dec = lambda x: f"{x:.2f}"             # noqa: E731

    print("=" * 80)
    print("REVENUE RECOVERY -- BATCH RESULTS")
    print(f"(14-day horizon, decisions every {config.DECISION_CADENCE_DAYS} days, "
          f"all arms on the same clock)")
    print("=" * 80)
    print(f'{"metric":36}{"control":>14}{"baseline":>14}{"agent":>14}')
    print("-" * 80)

    spec = [
        ("events", "n", num),
        ("amount at risk", "amount_at_risk", money),
        ("", None, None),
        ("gross recovered", "recovered_amount", money),
        ("  of which incremental", "incremental_amount", money),
        ("recovery rate", "recovery_rate", pct),
        ("cost incurred", "cost", money),
        ("", None, None),
        ("touches sent", "touches", num),
        ("customer contacts", "contacts", num),
        ("contacts per recovery", "contacts_per_recovery", dec),
        ("cases never touched", "no_touch_rate", pct),
        ("", None, None),
        ("productive spend", "productive_spend", money),
        ("wasted: spent on self-curers", "wasted_spend_self_cure", money),
        ("wasted: bought nothing", "wasted_spend_no_recovery", money),
        ("events touched that self-cured", "touched_self_cure_rate", pct),
        ("", None, None),
        ("accelerated recoveries", "accelerated_count", num),
        ("median days saved (accelerated)", "median_days_saved", dec),
        ("median days to recovery", "median_days_to_recovery", dec),
        ("", None, None),
        ("compliance violations", "compliance_violations", num),
        ("constraint-gate blocks", "constraint_blocks", num),
        ("human review rate", "human_review_rate", pct),
        ("diagnosis accuracy", "diagnosis_accuracy", pct),
    ]

    # Only shown when the tracker actually ran, so a default batch prints the
    # same table it always has rather than four rows of structural zeroes.
    if any(a["promises_recorded"] for a in arms):
        spec += [
            ("", None, None),
            ("promises recorded", "promises_recorded", num),
            ("  kept", "promises_kept", num),
            ("  broken", "promises_broken", num),
            ("  broken and re-escalated", "promises_reescalated", num),
        ]

    for label, key, fmt in spec:
        if key is None:
            print()
            continue
        vals = [fmt(a[key]) for a in arms]
        print(f"{label:36}{vals[0]:>14}{vals[1]:>14}{vals[2]:>14}")

    print("-" * 80)
    print(f'{"NET INCREMENTAL (incremental - cost)":36}'
          f'{money(control["net_incremental"]):>14}'
          f'{money(baseline["net_incremental"]):>14}'
          f'{money(agent["net_incremental"]):>14}')
    print(f'{"UPLIFT vs control":36}{"":>14}'
          f'{money(baseline["net_incremental"] - control["net_incremental"]):>14}'
          f'{money(agent["net_incremental"] - control["net_incremental"]):>14}')
    print("=" * 80)

    if agent["promises_recorded"]:
        # Say the uncomfortable number out loud, with the reason, rather than
        # letting a reader discover a 6% keep rate on their own and assume it is
        # a defect. It is not the metric this feature is accountable for.
        print("\nPromise to pay (agent arm):")
        print(f"  {'kept':44}{pct(agent['promise_keep_rate']):>16}")
        print(f"  {'broken promises detected and re-escalated':44}"
              f"{pct(agent['promise_break_detection_rate']):>16}")
        print(f"  {'follow-up spend (included in cost above)':44}"
              f"{money(agent['promise_followup_cost']):>16}")
        print("  The keep rate is low because of WHICH cases reach a human:")
        print("  disputes and fraud holds, whose causes barely self-cure. That")
        print("  is a fact about the customers, not a policy this can improve.")
        print("  The number the tracker is accountable for is the second one --")
        print("  a broken promise that raises no task is revenue silently lost.")

    print("\nWhere the uplift comes from (agent arm):")
    print("  Uplift may only come from events the control arm never recovers.")
    print("  If any of it came from elsewhere, the attribution rule would be")
    print("  crediting the agent for races won against a cure that was coming anyway.")
    agent_rows = _rows(records, "agent")
    buckets = {
        "recovered, control would NOT have  (incremental)":
            sum(r["recovered_amount"] for r in agent_rows
                if r["recovered"] and not r["would_self_cure"]),
        "recovered, control WOULD have too  (excluded)":
            sum(r["recovered_amount"] for r in agent_rows
                if r["recovered"] and r["would_self_cure"]),
        "not recovered                      (zero)": 0.0,
    }
    for label, amount in buckets.items():
        print(f"  {label:52}{money(amount):>16}")
    control_gross = control["recovered_amount"]
    agent_gross = agent["recovered_amount"]
    print(f"  {'-' * 52}{'-' * 16}")
    print(f"  {'cross-check: agent gross - control gross':52}"
          f"{money(agent_gross - control_gross):>16}")
    print(f"  {'                       counted as incremental':52}"
          f"{money(agent['incremental_amount']):>16}")
    delta = abs((agent_gross - control_gross) - agent["incremental_amount"])
    print(f"  {'                                     mismatch':52}"
          f"{money(delta):>16}"
          + ("   OK" if delta < 0.01 else "   <-- ATTRIBUTION BUG"))

    print("\nRecovery rate by TRUE root cause:")
    print(f'{"true_root_cause":24}{"control":>10}{"baseline":>10}{"agent":>10}')
    by_arm = [recovery_rate_by_cause(records, a) for a in ("control", "baseline", "agent")]
    for cause in sorted(config.TRUE_ROOT_CAUSES):
        print(f"{cause:24}" + "".join(pct(b.get(cause, 0.0)).rjust(10) for b in by_arm))

    print("\nTouches sent (agent arm):")
    for action, count in action_breakdown(records, "agent").items():
        print(f"  {action:24}{count:>7}")


def print_case_explanation(records, event_id):
    """Full decision trace for one case -- the demo drill-down."""
    rows = [r for r in records if r["event_id"] == event_id]
    if not rows:
        print(f"No records for event {event_id}")
        return

    by_arm = {r["arm"]: r for r in rows}
    ref = by_arm.get("agent") or rows[0]

    print("=" * 80)
    print(f"CASE {event_id}   {ref['currency']} {ref['amount_at_risk']:,.2f}")
    print("=" * 80)
    print(f"observed decline code : {ref['observed_code']}")
    print(f"true root cause       : {ref['true_root_cause']}   (hidden from the policy)")
    print(f"would self-cure       : {ref['would_self_cure']}"
          f"   cure day: {ref['counterfactual_cure_day']}")
    print("\nDiagnosis posterior P(cause | code):")
    for cause, p in sorted(ref["diagnosis_posterior"].items(), key=lambda kv: -kv[1]):
        marker = "  <- true" if cause == ref["true_root_cause"] else ""
        print(f"  {cause:24}{p:>8.3f}{marker}")
    print(f"  confidence = {ref['diagnosis_confidence']:.3f}"
          f"   correct = {ref['diagnosis_correct']}")

    # The gate re-evaluates on every decision day, so the same block recurs.
    # Collapse for readability, keeping the count so nothing is hidden.
    if ref["constraints_blocked"]:
        print("\nConstraint gate blocked:")
        for item, count in collections.Counter(ref["constraints_blocked"]).most_common():
            suffix = f"   (x{count} across decision days)" if count > 1 else ""
            print(f"  - {item}{suffix}")
    for note, count in collections.Counter(ref["gate_notes"]).most_common():
        suffix = f"   (x{count})" if count > 1 else ""
        print(f"  note: {note}{suffix}")

    for arm in ("control", "baseline", "agent"):
        r = by_arm.get(arm)
        if not r:
            continue
        print(f"\n--- {arm.upper()} ---")
        if not r["touches"]:
            print("  (no touches)")
        for t in r["touches"]:
            print(f"  day {t['day']:>2}  {t['action']:22} "
                  f"EV={t['expected_value']:>10,.2f}  cost={t['cost']:>7,.2f}")
            for c in t["candidates"][:4]:
                if c["action"] == t["action"]:
                    continue
                print(f"           ...ranked below: {c['action']:20} EV={c['expected_value']:>10,.2f}")
        print(f"  outcome: recovered={r['recovered']} day={r['recovery_day']} "
              f"attributed_to={r['attributed_to']} cost={r['cost_incurred']:,.2f} "
              f"stop={r['stop_reason']}")
