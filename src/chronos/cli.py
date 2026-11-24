"""Local CHRONOS commands."""

import argparse
import json
from pathlib import Path

from chronos.timeqa import SOURCES, SPLITS, fetch_dataset, inspect_dataset


def _data(args: argparse.Namespace) -> None:
    sources = tuple(source for source in SOURCES if source.split in args.splits)
    if args.action == "fetch":
        fetch_dataset(args.raw_dir, sources)
        print(f"Verified {len(sources)} sources in {args.raw_dir}")
        return
    report = inspect_dataset(args.raw_dir, sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Inspected {report['totals']['rows']} rows. Report: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="chronos")
    command = parser.add_subparsers(dest="command", required=True)
    data = command.add_parser("data").add_subparsers(dest="action", required=True)
    for action in ("fetch", "inspect"):
        sub = data.add_parser(action)
        sub.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
        sub.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
        sub.set_defaults(run=_data)
    data.choices["inspect"].add_argument(
        "--output", type=Path, default=Path("data/processed/source_manifest.json")
    )
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"chronos: {exc}\n")
