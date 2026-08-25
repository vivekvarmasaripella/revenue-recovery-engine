import argparse
import sys

from src import config
from src.adapters.persistence.jsonl_store import JsonlLedgerStore
from src.errors import ConfigError
from src.generator import generate_events
from src.metrics import print_case_explanation, print_report
from src.observability.logging import StructuredLogger
from src.runner import run_batch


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
    args = parser.parse_args()

    # Fail loudly before touching anything: every constant below feeds a
    # reported number, and a silent default would quietly bias all of them.
    try:
        config.validate()
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    events = generate_events(args.n, seed=args.seed)

    logger = StructuredLogger(path=None if args.no_log else args.log_out,
                              enabled=not args.no_log)
    ledger = JsonlLedgerStore(args.ledger_out, resume=args.resume)

    try:
        records = run_batch(events, args.seed, ledger, logger,
                            model_error=args.model_error)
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


if __name__ == "__main__":
    raise SystemExit(main())
