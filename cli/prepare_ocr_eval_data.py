"""Prepare OCR evaluation CSV from ground-truth records and model predictions.

Usage:
    anpr-prepare-ocr-eval \
    --predictions-csv artifacts/eval/ocr_predictions_raw.csv \
    --output-csv artifacts/eval/ocr_predictions.csv
"""

import argparse
import logging
from pathlib import Path

from data.config import load_dataset_config
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from eval.ocr_eval_input import build_ocr_eval_rows, load_prediction_map, write_ocr_eval_csv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OCR evaluation-input generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-csv", default="artifacts/eval/ocr_predictions.csv")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--pred-path-col", default="file_path")
    parser.add_argument("--pred-text-col", default="pred_text")
    parser.add_argument("--missing-prediction", choices=["empty", "skip"], default="empty")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate ``gt_text,pred_text,line_type`` CSV consumable by ``anpr-eval-ocr``."""

    args = _parse_args(argv)
    config = load_dataset_config(data_root_override=args.data_root)
    parse_result = parse_plate_detection_ocr_dataset(config)
    records = list(parse_result.records)

    prediction_map = load_prediction_map(
        Path(args.predictions_csv),
        path_column=args.pred_path_col,
        prediction_column=args.pred_text_col,
    )
    rows = build_ocr_eval_rows(
        records,
        prediction_map,
        missing_prediction=args.missing_prediction,
    )

    output_csv_path = Path(args.output_csv)
    write_ocr_eval_csv(rows, output_csv_path)
    _logger.info(
        "OCR eval input written to "
        f"{output_csv_path} with {len(rows)} rows from {len(records)} images"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
