"""Local CHRONOS commands."""

import argparse
import json
from pathlib import Path

from chronos.benchmark import configure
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


def _index(args: argparse.Namespace) -> None:
    from chronos.artifacts import build_index, verify_index

    if args.action == "verify":
        report = verify_index(args.directory)
        print(json.dumps({key: report[key] for key in (
            "corpus_version", "counts", "duration_seconds", "artifact_bytes"
        )}, indent=2))
        return
    sources = tuple(source for source in SOURCES if source.split in args.splits)
    directory = build_index(
        args.raw_dir, args.artifact_dir, sources,
        limit_per_file=args.limit_per_file,
        cases={tuple(case) for case in args.case} if args.case else None,
        batch_size=args.batch_size, device=args.device,
        progress=lambda message: print(message, flush=True),
    )
    print(directory)


def main() -> None:
    parser = argparse.ArgumentParser(prog="chronos")
    command = parser.add_subparsers(dest="command", required=True)
    configure(command.add_parser("benchmark"))
    data = command.add_parser("data").add_subparsers(dest="action", required=True)
    for action in ("fetch", "inspect"):
        sub = data.add_parser(action)
        sub.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
        sub.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
        sub.set_defaults(run=_data)
    data.choices["inspect"].add_argument(
        "--output", type=Path, default=Path("data/processed/source_manifest.json")
    )
    index = command.add_parser("index").add_subparsers(dest="action", required=True)
    build = index.add_parser("build")
    build.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    build.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    build.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    selection = build.add_mutually_exclusive_group()
    selection.add_argument("--limit-per-file", type=int)
    selection.add_argument(
        "--case", metavar=("SPLIT", "LEVEL", "IDX"), nargs=3, action="append",
        help="Index the context of an official TimeQA case. Repeat for multiple cases.",
    )
    build.add_argument("--batch-size", type=int, default=8)
    build.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    build.set_defaults(run=_index)
    verify = index.add_parser("verify")
    verify.add_argument("directory", type=Path)
    verify.set_defaults(run=_index)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"chronos: {exc}\n")
