"""Command line entry point. Run python -m psylens --help for usage."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .adapter import choose_adapter
from .cases import generate_dataset
from .harness import (Harness, build_report, evaluate_saved_answers,
                      report_csv, report_json, report_markdown)
from .imageguard import ImageRejected, prepare_path
from .prompt import build_prompt
from .schema import SchemaError, load_cases


def _load_cases(path: str):
    with open(path, encoding="utf-8") as handle:
        return load_cases(handle.read())


def _write(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="psylens",
        description="PsyLens prototype harness for local VisionPsy2 reading of everyday paper.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="Validate one image and print its report")
    p.add_argument("image")

    p = sub.add_parser("dataset", help="Generate the synthetic tricky case dataset")
    p.add_argument("--root", default="data")

    p = sub.add_parser("prompt", help="Print the exact prompt for one case")
    p.add_argument("--cases", default="data/cases.json")
    p.add_argument("--case", required=True)

    p = sub.add_parser("doctor", help="Report whether a local model runtime is ready")
    p.add_argument("--adapter", choices=["none", "llamacpp", "transformers"], default="llamacpp")
    p.add_argument("--endpoint", default="http://127.0.0.1:8080")

    p = sub.add_parser("run", help="Run cases through a local model runtime")
    p.add_argument("--cases", default="data/cases.json")
    p.add_argument("--adapter", choices=["none", "llamacpp", "transformers"], default="llamacpp")
    p.add_argument("--endpoint", default="http://127.0.0.1:8080")
    p.add_argument("--device", default="not recorded yet")
    p.add_argument("--out", default="results")
    p.add_argument("--cache", default=".psylens_cache")

    p = sub.add_parser("evaluate", help="Score saved model answers from a JSON file")
    p.add_argument("--cases", default="data/cases.json")
    p.add_argument("--answers", required=True,
                   help="JSON object mapping case id to raw model answer text")
    p.add_argument("--device", default="not recorded yet")
    p.add_argument("--out", default="results")

    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            prepared = prepare_path(args.image)
            print(json.dumps(prepared.report.to_dict(), indent=2))
            return 0
        if args.command == "dataset":
            cases = generate_dataset(args.root)
            print(f"Wrote {len(cases)} synthetic cases under {args.root}")
            return 0
        if args.command == "prompt":
            cases = _load_cases(args.cases)
            match = [c for c in cases if c.case_id == args.case]
            if not match:
                print(f"No case named {args.case}", file=sys.stderr)
                return 2
            print(build_prompt(match[0]))
            return 0
        if args.command == "doctor":
            adapter = choose_adapter(args.adapter, args.endpoint)
            print(json.dumps(adapter.describe(), indent=2))
            return 0
        if args.command == "run":
            cases = _load_cases(args.cases)
            adapter = choose_adapter(args.adapter, args.endpoint)
            base = os.path.dirname(os.path.abspath(args.cases))
            harness = Harness(adapter, cache_dir=args.cache,
                              audit_path=os.path.join(args.out, "audit.jsonl"),
                              base_dir=base)
            records = harness.run_all(cases)
            report = build_report(records, adapter.describe(), device=args.device)
        elif args.command == "evaluate":
            cases = _load_cases(args.cases)
            with open(args.answers, encoding="utf-8") as handle:
                answers = json.load(handle)
            if not isinstance(answers, dict):
                print("Answers file must be a JSON object.", file=sys.stderr)
                return 2
            records = evaluate_saved_answers(cases, answers)
            report = build_report(records, {"runtime": "saved answers"},
                                  device=args.device)
        else:  # pragma: no cover
            return 2
    except (ImageRejected, SchemaError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    _write(os.path.join(args.out, "results.json"), report_json(report))
    _write(os.path.join(args.out, "results.csv"), report_csv(report))
    _write(os.path.join(args.out, "RESULTS.md"), report_markdown(report))
    summary = report["summary"]
    print(f"Scored {summary['cases']} cases. Correct {summary['outcomes']['correct']}. "
          f"Accuracy {summary['accuracy']:.1%}. Queued {report['queued_cases']}.")
    print(f"Wrote results under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
