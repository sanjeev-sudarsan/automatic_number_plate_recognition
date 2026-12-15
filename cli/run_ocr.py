"""Run fast-plate-ocr on a prepared dataset split and write evaluation CSV.

Usage:
    anpr-run-ocr --model-path models/ocr/fast_plate_ocr_model.json \
    --prepared-dataset-dir training_data/prepared_dataset \
        --output-csv artifacts/eval/ocr_predictions.csv
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from data.parsers.plate_heuristics import classify_line_count
from data.schemas import BoundingBox
from models.fast_plate_ocr_model import (
    create_fast_plate_recognizer_from_spec,
    load_fast_plate_ocr_spec,
    predict_plate_text,
)

_LINE_TYPE_ASPECT_RATIO_MAX = 2.2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OCR prediction generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prepared-dataset-dir", required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--output-csv", default="artifacts/eval/ocr_predictions.csv")
    parser.add_argument("--device", default="auto")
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

    # Read the exported crop annotations directly; no source parsing or recropping.
    dataset_dir = Path(args.prepared_dataset_dir)
    split_name = "val" if args.split == "validation" else "train"
    annotations_path = dataset_dir / f"{split_name}_annotations.csv"

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    corrected_rows: list[dict[str, str]] = []
    with annotations_path.open("r", encoding="utf-8", newline="") as annotations_file:
        reader = csv.DictReader(annotations_file)
        required_columns = {"image_path", "plate_text"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Prepared annotations CSV must contain columns: "
                f"{', '.join(sorted(required_columns))}"
            )

        for row in reader:
            image_path = dataset_dir / (row["image_path"] or "")
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image_array = np.asarray(image, dtype=np.uint8)
                bbox = BoundingBox(0, 0, image.width, image.height)
            line_type = classify_line_count(
                bbox,
                aspect_ratio_max=_LINE_TYPE_ASPECT_RATIO_MAX,
            ).value

            plate_text = (row["plate_text"] or "").strip()
            pred_text = predict_plate_text(recognizer, image_array)
            corrected_rows.append(
                {
                    "gt_text": plate_text,
                    "pred_text": pred_text,
                    "line_type": line_type,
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
