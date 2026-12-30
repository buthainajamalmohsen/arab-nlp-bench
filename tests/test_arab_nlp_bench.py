"""Unit tests for arab-nlp-bench."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from arab_nlp_bench.cli import main
from arab_nlp_bench.formatters import format_json, format_markdown, format_text
from arab_nlp_bench.metrics import benchmark_csv, normalize_label

ROOT = Path(__file__).resolve().parent.parent


class TestArabNlpBench(unittest.TestCase):
    def test_label_normalization_ar_en(self) -> None:
        self.assertEqual(normalize_label("إيجابي"), "positive")
        self.assertEqual(normalize_label("ايجابي"), "positive")
        self.assertEqual(normalize_label("سلبي"), "negative")
        self.assertEqual(normalize_label("مُحَايِد"), "neutral")
        self.assertEqual(normalize_label("POS"), "positive")

    def test_benchmark_demo_csv(self) -> None:
        reports = benchmark_csv(ROOT / "examples" / "sentibank_demo.csv")
        self.assertEqual([r.model for r in reports], ["gemini_flash", "arabert_v2", "camel_bert"])
        best = reports[0]
        self.assertAlmostEqual(best.accuracy, 1.0)
        self.assertAlmostEqual(best.macro_f1, 1.0)
        self.assertIsNotNone(best.avg_latency_ms)
        self.assertIsNotNone(best.p95_latency_ms)

    def test_formatters(self) -> None:
        reports = benchmark_csv(ROOT / "examples" / "sentibank_demo.csv")
        self.assertIn("Leaderboard", format_text(reports))
        self.assertIn("| Rank |", format_markdown(reports))
        data = json.loads(format_json(reports))
        self.assertEqual(data["tool"], "arab-nlp-bench")
        self.assertEqual(len(data["leaderboard"]), 3)

    def test_cli_exit_codes(self) -> None:
        demo = str(ROOT / "examples" / "sentibank_demo.csv")
        self.assertEqual(main([demo, "--min-f1", "0.9"]), 0)
        self.assertEqual(main([demo, "--models", "camel_bert", "--min-f1", "0.99"]), 1)
        self.assertEqual(main(["missing.csv"]), 2)


if __name__ == "__main__":
    unittest.main()
