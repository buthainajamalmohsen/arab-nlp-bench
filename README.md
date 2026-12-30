# arab-nlp-bench

Fast, **zero-dependency** Python CLI to benchmark and compare Arabic sentiment & text classification models (`CAMeL-BERT`, `AraBERT`, `Gemini`, `DeepSeek`, etc.) from any CSV file.

> Inspired by [Sentibank](https://github.com/buthainajamalmohsen/senitbankps) — Graduation Project (**Grade: 94/100**).

## Features

- Side-by-side leaderboard sorted by **Macro-F1** and **Accuracy**
- Per-class Precision / Recall / F1 / Support + **Confusion Matrix**
- Automatic Arabic/English label normalization (`إيجابي`/`pos` → `positive`, `سلبي`/`neg` → `negative`, `محايد`/`neu` → `neutral`, diacritics stripped)
- Optional latency stats (`avg` and `P95` ms) from `<model>_ms` columns
- CI quality gate with `--min-f1`
- `text`, `markdown`, and `json` outputs + reusable **GitHub Action**

## Quick Start

```bash
# Run on the synthetic demo CSV
PYTHONPATH=src python3 -m arab_nlp_bench examples/sentibank_demo.csv

# Markdown table + CI threshold gate
PYTHONPATH=src python3 -m arab_nlp_bench examples/sentibank_demo.csv --format markdown --min-f1 0.85

# Install as CLI
pip install .
arab-nlp-bench eval_predictions.csv --gold-col gold --models gemini_flash,camel_bert,arabert_v2
```

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

MIT © 2026 [Buthaina Mohsen](https://github.com/buthainajamalmohsen)
