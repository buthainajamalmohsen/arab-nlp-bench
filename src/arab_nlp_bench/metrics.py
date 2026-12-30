"""Metrics calculation, label normalization, and confusion matrix for Arabic NLP evaluation."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

LABEL_ALIASES: dict[str, str] = {
    "positive": "positive",
    "pos": "positive",
    "+1": "positive",
    "ايجابي": "positive",
    "إيجابي": "positive",
    "negative": "negative",
    "neg": "negative",
    "-1": "negative",
    "سلبي": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "0": "neutral",
    "محايد": "neutral",
}

_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def normalize_label(raw: str, map_aliases: bool = True) -> str:
    s = (raw or "").strip().lower()
    s = _DIACRITICS_RE.sub("", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    if map_aliases and s in LABEL_ALIASES:
        return LABEL_ALIASES[s]
    return s


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


@dataclass
class ClassMetrics:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class ModelReport:
    model: str
    total: int
    correct: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    labels: list[str]
    per_class: list[ClassMetrics] = field(default_factory=list)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    avg_latency_ms: float | None = None
    p95_latency_ms: float | None = None

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2) if self.avg_latency_ms is not None else None,
            "p95_latency_ms": round(self.p95_latency_ms, 2) if self.p95_latency_ms is not None else None,
            "per_class": [
                {
                    "label": c.label,
                    "precision": round(c.precision, 4),
                    "recall": round(c.recall, 4),
                    "f1": round(c.f1, 4),
                    "support": c.support,
                }
                for c in self.per_class
            ],
            "confusion_matrix": self.confusion,
        }


def evaluate_predictions(
    model: str,
    y_true: list[str],
    y_pred: list[str],
    latencies_ms: list[float] | None = None,
) -> ModelReport:
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch for model '{model}': {len(y_true)} vs {len(y_pred)}")
    total = len(y_true)
    if total == 0:
        raise ValueError(f"No rows to evaluate for model '{model}'.")

    labels = sorted(set(y_true) | set(y_pred))
    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in labels} for g in labels}
    correct = 0

    for g, p in zip(y_true, y_pred):
        confusion[g][p] += 1
        if g == p:
            correct += 1

    per_class: list[ClassMetrics] = []
    macro_p = macro_r = macro_f1 = weighted_f1 = 0.0
    for lbl in labels:
        tp = confusion[lbl][lbl]
        fp = sum(confusion[g][lbl] for g in labels if g != lbl)
        fn = sum(confusion[lbl][p] for p in labels if p != lbl)
        support = tp + fn
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        per_class.append(ClassMetrics(lbl, prec, rec, f1, support))
        macro_p += prec
        macro_r += rec
        macro_f1 += f1
        weighted_f1 += f1 * support

    n_cls = len(labels)
    avg_lat = p95_lat = None
    if latencies_ms:
        avg_lat = sum(latencies_ms) / len(latencies_ms)
        p95_lat = _percentile(latencies_ms, 95)

    return ModelReport(
        model=model,
        total=total,
        correct=correct,
        accuracy=correct / total,
        macro_precision=macro_p / n_cls,
        macro_recall=macro_r / n_cls,
        macro_f1=macro_f1 / n_cls,
        weighted_f1=weighted_f1 / total,
        labels=labels,
        per_class=per_class,
        confusion=confusion,
        avg_latency_ms=avg_lat,
        p95_latency_ms=p95_lat,
    )


def benchmark_csv(
    csv_path: Path,
    gold_col: str = "gold",
    model_cols: list[str] | None = None,
    map_aliases: bool = True,
) -> list[ModelReport]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV file '{csv_path}' has no header row.")
        if gold_col not in reader.fieldnames:
            raise ValueError(f"Gold column '{gold_col}' not found in {reader.fieldnames}.")

        rows = list(reader)
        if not rows:
            raise ValueError(f"CSV file '{csv_path}' contains no data rows.")

        # Auto-detect prediction columns: any column not metadata or *_ms latency
        if model_cols:
            preds = model_cols
        else:
            reserved = {gold_col, "id", "text", "notes", "source", "dialect"}
            preds = [
                c for c in reader.fieldnames
                if c not in reserved and not c.endswith("_ms")
            ]

        if not preds:
            raise ValueError("No model prediction columns detected. Use --models col1,col2.")

        y_true = [normalize_label(r.get(gold_col, ""), map_aliases=map_aliases) for r in rows]
        reports: list[ModelReport] = []
        for col in preds:
            y_pred = [normalize_label(r.get(col, ""), map_aliases=map_aliases) for r in rows]
            lat_col = f"{col}_ms"
            lats: list[float] | None = None
            if lat_col in reader.fieldnames:
                parsed: list[float] = []
                for r in rows:
                    val = (r.get(lat_col) or "").strip()
                    if val:
                        try:
                            parsed.append(float(val))
                        except ValueError:
                            pass
                if parsed:
                    lats = parsed
            reports.append(evaluate_predictions(col, y_true, y_pred, latencies_ms=lats))

        reports.sort(key=lambda rep: (-rep.macro_f1, -rep.accuracy, rep.model))
        return reports
