"""Run fast-plate-ocr on parsed plate crops and write evaluation CSV.

Usage:
    anpr-run-ocr --model-path models/ocr/fast_plate_ocr_model.json \
        --output-csv artifacts/eval/ocr_predictions.csv
"""

import argparse
import csv
import logging
from pathlib import Path

from data.config import load_dataset_config
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from models.fast_plate_ocr_model import (
    create_fast_plate_recognizer_from_spec,
    load_fast_plate_ocr_spec,
    predict_plate_text,
)
from train.ocr_training import (
    build_ocr_samples,
    sample_to_rgb_array,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OCR prediction generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-csv", default="artifacts/eval/ocr_predictions.csv")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--include-invalid-format", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run OCR model over parsed plate crops and write eval-ready predictions CSV."""

    args = _parse_args(argv)
    # Resolve OCR backend/model from saved training/inference spec.
    model_spec = load_fast_plate_ocr_spec(Path(args.model_path))
    recognizer = create_fast_plate_recognizer_from_spec(
        model_spec,
        device_override=(args.device if args.device != "auto" else None),
    )

    # Parse ANPR dataset and flatten into OCR-ready crop samples.
    dataset_config = load_dataset_config(data_root_override=args.data_root)
    parse_result = parse_plate_detection_ocr_dataset(dataset_config)
    samples = build_ocr_samples(
        parse_result.records,
        only_valid_format=not args.include_invalid_format,
    )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    corrected_rows: list[dict[str, str]] = []
    for sample in samples:
        # Crop each plate region and run OCR on the crop.
        image_array = sample_to_rgb_array(sample)
        pred_text = predict_plate_text(recognizer, image_array)
        corrected_rows.append(
            {
                "gt_text": sample.plate_text,
                "pred_text": pred_text,
                "line_type": sample.line_type,
            }
        )

    # Persist in evaluator-compatible schema: gt_text,pred_text,line_type.
    with output_path.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=["gt_text", "pred_text", "line_type"])
        writer.writeheader()
        writer.writerows(corrected_rows)

    _logger.info(f"OCR predictions written to {output_path} ({len(corrected_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
