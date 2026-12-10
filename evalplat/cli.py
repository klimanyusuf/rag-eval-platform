"""CLI for CI.

  python -m evalplat.cli run --dataset data/cases.jsonl --corpus data/corpus.json --baseline baselines/main.json
  python -m evalplat.cli run ... --update-baseline     # accept the current run as the new baseline

Exit code 0 = no regression, 1 = regression, 2 = usage or dataset error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import DatasetError, load_dataset
from .regression import compare
from .runner import run_eval
from .reference_system import KeywordRAG


def report_markdown(result: dict, regressions: list[dict]) -> str:
    lines = [f"# Eval report: {result['dataset']} @ {result['dataset_version']}", "",
             "| metric | value |", "|---|---|"]
    lines += [f"| {m} | {v} |" for m, v in result["metrics"].items()]
    lines += ["", "**Regressions:** " + ("none" if not regressions else ""), ]
    for r in regressions:
        lines.append(f"- {r['metric']}: {r['baseline']} -> {r['current']} (drop {r['drop']} > {r['tolerance']})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalplat")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--corpus", required=True)
    r.add_argument("--baseline", required=True)
    r.add_argument("--report", default="eval-report.md")
    r.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args(argv)

    try:
        ds = load_dataset(args.dataset)
    except (DatasetError, OSError, ValueError) as e:
        print(f"dataset error: {e}", file=sys.stderr)
        return 2
    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    result = run_eval(ds, KeywordRAG(corpus), corpus)

    base_path = Path(args.baseline)
    regressions: list[dict] = []
    if base_path.exists() and not args.update_baseline:
        try:
            regressions = compare(result, json.loads(base_path.read_text(encoding="utf-8")))
        except ValueError as e:
            print(f"baseline error: {e}", file=sys.stderr)
            return 2
    if args.update_baseline or not base_path.exists():
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    Path(args.report).write_text(report_markdown(result, regressions), encoding="utf-8")
    print(json.dumps(result["metrics"]))
    for reg in regressions:
        print(f"REGRESSION {reg['metric']}: {reg['baseline']} -> {reg['current']}")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
