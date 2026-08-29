import argparse
import sys

from src import config
from src.adapters.persistence.jsonl_store import JsonlLedgerStore
from src.errors import ConfigError
from src.generator import generate_events
from src.metrics import print_case_explanation, print_report
from src.observability.logging import StructuredLogger
from src.runner import live_probe, run_batch


def main():
    parser = argparse.ArgumentParser(description="AI Revenue Recovery -- batch simulation")
    parser.add_argument("--n", type=int, default=2000, help="number of synthetic events")
    parser.add_argument("--seed", type=int, default=config.SEED_DEFAULT)
    parser.add_argument("--ledger-out", default="ledger_output/decision_ledger.jsonl")
    parser.add_argument("--log-out", default="ledger_output/engine.log.jsonl")
    parser.add_argument("--explain", metavar="EVENT_ID",
                        help="print the full decision trace for one case")
    parser.add_argument("--resume", action="store_true",
                        help="append to an existing ledger and skip already-executed actions")
    parser.add_argument("--no-log", action="store_true", help="disable structured logging")
    parser.add_argument("--model-error", type=float, default=config.MODEL_ERROR_DEFAULT,
                        help="sigma of the gap between the engine's beliefs and the "
                             "world's true parameters (0 = oracle, 0.25 calibrated, "
                             "0.5 guessing)")
    parser.add_argument("--model-bias", type=float, default=config.MODEL_BIAS_DEFAULT,
                        help="scales the world's TRUE intervention effectiveness; 0.7 "
                             "means interventions really work 30%% less well than the "
                             "engine believes. This is the stress test that matters -- "
                             "symmetric scatter mostly preserves action order, "
                             "systematic optimism does not")
    parser.add_argument("--promise-demo", action="store_true",
                        help="enable the promise-to-pay tracker: record a commitment on "
                             "every human-handled case, verify it on its due day, and "
                             "re-escalate the broken ones")
    parser.add_argument("--live-probe", action="store_true",
                        help="run the real engine against the real Razorpay test-mode "
                             "adapters. Read-only: creates nothing, charges nothing. "
                             "Needs RAZORPAY_KEY_ID / RAZORPAY_KEY_SECRET")
    parser.add_argument("--live-send-to", metavar="EMAIL_OR_PHONE",
                        help="with --live-probe, additionally create a REAL Razorpay "
                             "payment link and notify this address. This sends a "
                             "message; test-mode keys only unless RAZORPAY_ALLOW_LIVE=1")
    args = parser.parse_args()

    # Fail loudly before touching anything: every constant below feeds a
    # reported number, and a silent default would quietly bias all of them.
    try:
        config.validate()
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    # --live-send-to is the only flag here that reaches a real person. Silently
    # ignoring it would leave someone believing a message went out.
    if args.live_send_to and not args.live_probe:
        print("--live-send-to only applies with --live-probe. Nothing was sent.",
              file=sys.stderr)
        return 2

    if args.live_probe:
        return _run_live_probe(args)

    events = generate_events(args.n, seed=args.seed)

    logger = StructuredLogger(path=None if args.no_log else args.log_out,
                              enabled=not args.no_log)
    ledger = JsonlLedgerStore(args.ledger_out, resume=args.resume)

    try:
        records = run_batch(events, args.seed, ledger, logger,
                            model_error=args.model_error,
                            model_bias=args.model_bias,
                            promises=args.promise_demo)
    finally:
        ledger.close()
        logger.close()

    if args.explain:
        print_case_explanation(records, args.explain)
    else:
        print_report(records)
        print(f"\nLedger : {args.ledger_out} ({len(records)} records)")
        if not args.no_log:
            print(f"Logs   : {args.log_out}")
    return 0


def _run_live_probe(args):
    """Prove the ports are real by running the engine against Razorpay."""
    try:
        steps = live_probe(send_to=args.live_send_to)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:                       # noqa: BLE001 -- a probe reports
        print(f"live probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("=" * 78)
    print("LIVE PROBE -- the real engine, the real Razorpay adapters")
    print("=" * 78)
    for step, detail in steps:
        print(f"{step:20} {detail}")
    print("-" * 78)
    print("The Executor above is the same one every simulated batch uses. Nothing")
    print("in src/engine/ changed to reach Razorpay -- only which objects")
    print("src/runner.py handed it.")
    if not args.live_send_to:
        print("\nRead-only: nothing was created or charged. Pass --live-send-to")
        print("EMAIL_OR_PHONE to also create a real payment link and notify it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
