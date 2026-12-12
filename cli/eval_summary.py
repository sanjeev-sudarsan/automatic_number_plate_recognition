"""Build a consolidated evaluation summary from detector and OCR metric JSON files.

Usage:
    anpr-eval-summary \
    --detector-json artifacts/eval/detector_metrics_summary.json \
    --ocr-json artifacts/eval/ocr_metrics_summary.json
"""

import argparse
import json
import logging
from pathlib import Path

from eval.evaluation_summary import build_evaluation_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for consolidated summary generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-json", default="artifacts/eval/detector_metrics_summary.json")
    parser.add_argument("--ocr-json", default="artifacts/eval/ocr_metrics_summary.json")
    parser.add_argument("--output-json", default="artifacts/eval/evaluation_summary.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write a combined evaluation summary JSON from detector and OCR summaries."""

    args = _parse_args(argv)
    detector_json_path = Path(args.detector_json)
    ocr_json_path = Path(args.ocr_json)

    _logger.info(
        f"Building evaluation summary from detector={detector_json_path} and ocr={ocr_json_path}"
    )
    summary = build_evaluation_summary(
        detector_summary_path=detector_json_path,
        ocr_summary_path=ocr_json_path,
    )

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _logger.info(f"Evaluation summary written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
