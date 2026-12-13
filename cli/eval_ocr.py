"""Evaluate OCR predictions with exact match, CER, and edit-distance buckets.

Input CSV must contain: gt_text,pred_text,line_type
"""

import argparse
import csv
import json
import logging
from dataclasses import asdict
from pathlib import Path

from eval.ocr_metrics import OCRExample, summarize_by_line_type, summarize_ocr_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for OCR metric evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        required=True,
        help="CSV with gt_text,pred_text,line_type columns",
    )
    parser.add_argument("--output-json", default="artifacts/eval/ocr_metrics_summary.json")
    return parser.parse_args(argv)


def _load_examples(path: Path) -> list[OCRExample]:
    """Load OCR evaluation rows from CSV into typed examples."""
    examples: list[OCRExample] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            examples.append(
                OCRExample(
                    gt_text=(row.get("gt_text") or "").strip(),
                    pred_text=(row.get("pred_text") or "").strip(),
                    line_type=(row.get("line_type") or "unknown").strip(),
                )
            )
    return examples


def main(argv: list[str] | None = None) -> int:
    """Evaluate OCR predictions and write a JSON metrics summary."""
    args = _parse_args(argv)
    _logger.info(f"Evaluating OCR predictions from {args.input_csv}")
    examples = _load_examples(Path(args.input_csv))
    _logger.info(f"Loaded {len(examples)} OCR examples")

    overall = summarize_ocr_metrics(examples)
    # Two-line plates have distinct OCR error patterns, so split metrics by line type.
    by_line_type = summarize_by_line_type(examples)

    payload = {
        "overall": asdict(overall),
        "by_line_type": {k: asdict(v) for k, v in by_line_type.items()},
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _logger.info(f"OCR metric summary written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
