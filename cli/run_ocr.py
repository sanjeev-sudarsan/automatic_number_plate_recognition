"""Run trained OCR model on parsed plate crops and write evaluation CSV.

Usage:
    anpr-run-ocr --model-path models/ocr/crnn_ocr.pt --output-csv eval/ocr_predictions.csv
"""

import argparse
import csv
import logging
from pathlib import Path

from data.config import load_dataset_config
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from models.ocr_model import OCRCodec, load_ocr_checkpoint
from train.ocr_training import (
    build_ocr_samples,
    predict_text,
    resolve_inference_device,
    sample_to_tensor,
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
    parser.add_argument("--output-csv", default="eval/ocr_predictions.csv")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--include-invalid-format", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run OCR model over parsed plate crops and write eval-ready predictions CSV."""

    args = _parse_args(argv)
    model, metadata = load_ocr_checkpoint(Path(args.model_path))
    codec = OCRCodec(metadata.charset)
    device = resolve_inference_device(args.device)
    model.to(device)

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
        image_tensor = sample_to_tensor(
            sample,
            image_width=metadata.image_width,
            image_height=metadata.image_height,
        )
        pred_text = predict_text(model, codec, image_tensor, device=device)
        corrected_rows.append(
            {
                "gt_text": sample.plate_text,
                "pred_text": pred_text,
                "line_type": sample.line_type,
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=["gt_text", "pred_text", "line_type"])
        writer.writeheader()
        writer.writerows(corrected_rows)

    _logger.info(f"OCR predictions written to {output_path} ({len(corrected_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
