"""CLI entrypoint for arab-nlp-bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .formatters import format_json, format_markdown, format_text
from .metrics import benchmark_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arab-nlp-bench",
        description="Evaluate and compare Arabic sentiment/classification models from CSV predictions.",
    )
    parser.add_argument("csv_file", help="Path to evaluation CSV with gold and model prediction columns.")
    parser.add_argument("--gold-col", default="gold", help="Name of the gold label column (default: gold).")
    parser.add_argument("--models", default="", help="Comma-separated model prediction columns (auto-detected if omitted).")
    parser.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    parser.add_argument("--min-f1", type=float, default=0.0, help="Fail (exit 1) if best Macro-F1 is below this threshold (0.0-1.0).")
    parser.add_argument("--no-alias-map", action="store_true", help="Disable Arabic/English sentiment label alias normalization.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"error: file not found: {csv_path}", file=sys.stderr)
        return 2

    model_cols = [c.strip() for c in args.models.split(",") if c.strip()] or None
    try:
        reports = benchmark_csv(
            csv_path,
            gold_col=args.gold_col,
            model_cols=model_cols,
            map_aliases=not args.no_alias_map,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(format_json(reports))
    elif args.format == "markdown":
        print(format_markdown(reports))
    else:
        print(format_text(reports))

    if args.min_f1 > 0 and reports[0].macro_f1 < args.min_f1:
        print(f"error: best Macro-F1 ({reports[0].macro_f1:.3f}) is below threshold ({args.min_f1:.3f}).", file=sys.stderr)
        return 1
    return 0
