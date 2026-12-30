"""Output formatters for arab-nlp-bench (text, Markdown, JSON)."""

from __future__ import annotations

import json

from . import __version__
from .metrics import ModelReport


def format_text(reports: list[ModelReport]) -> str:
    lines: list[str] = ["arab-nlp-bench Leaderboard", "=" * 72]
    header = f"{'Rank':<5} {'Model':<22} {'Acc':>7} {'MacroF1':>8} {'W-F1':>8} {'Avg(ms)':>9} {'P95(ms)':>9}"
    lines.append(header)
    lines.append("-" * 72)

    for rank, r in enumerate(reports, start=1):
        avg_s = f"{r.avg_latency_ms:.1f}" if r.avg_latency_ms is not None else "-"
        p95_s = f"{r.p95_latency_ms:.1f}" if r.p95_latency_ms is not None else "-"
        lines.append(
            f"{rank:<5} {r.model:<22} {r.accuracy * 100:>6.1f}% {r.macro_f1 * 100:>7.1f}% {r.weighted_f1 * 100:>7.1f}% {avg_s:>9} {p95_s:>9}"
        )

    best = reports[0]
    lines.append("")
    lines.append(f"Best model: {best.model} ({best.correct}/{best.total} correct, Macro-F1 {best.macro_f1 * 100:.1f}%)")
    lines.append("Confusion Matrix (rows=gold, cols=pred):")
    lbls = best.labels
    lines.append("  " + f"{'':<12}" + "".join(f"{l:>10}" for l in lbls))
    for g in lbls:
        lines.append("  " + f"{g:<12}" + "".join(f"{best.confusion[g][p]:>10}" for p in lbls))
    return "\n".join(lines)


def format_markdown(reports: list[ModelReport]) -> str:
    lines = [
        "## arab-nlp-bench Leaderboard",
        "",
        "| Rank | Model | Accuracy | Macro-F1 | Weighted-F1 | Avg Latency (ms) | P95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(reports, start=1):
        avg_s = f"{r.avg_latency_ms:.1f}" if r.avg_latency_ms is not None else "—"
        p95_s = f"{r.p95_latency_ms:.1f}" if r.p95_latency_ms is not None else "—"
        lines.append(
            f"| {rank} | `{r.model}` | {r.accuracy * 100:.1f}% | **{r.macro_f1 * 100:.1f}%** | {r.weighted_f1 * 100:.1f}% | {avg_s} | {p95_s} |"
        )
    return "\n".join(lines)


def format_json(reports: list[ModelReport]) -> str:
    payload = {
        "tool": "arab-nlp-bench",
        "version": __version__,
        "leaderboard": [r.to_dict() for r in reports],
    }
    return json.dumps(payload, indent=2)
