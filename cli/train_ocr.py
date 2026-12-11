"""Train OCR CRNN model from plate image crops and ground-truth labels.

Usage:
    anpr-train-ocr --config configs/ocr_training.yaml
"""

import argparse
import logging
from pathlib import Path

from data.config import load_dataset_config
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from train.ocr_training import build_ocr_samples, train_ocr_crnn_model
from train.ocr_training_config import apply_ocr_training_overrides, load_ocr_training_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OCR model training."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ocr_training.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--model-output", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Train OCR model and persist checkpoint artifact."""

    args = _parse_args(argv)
    training_config = load_ocr_training_config(Path(args.config))
    training_config = apply_ocr_training_overrides(
        training_config,
        model_output_path=Path(args.model_output) if args.model_output else None,
    )

    dataset_config = load_dataset_config(data_root_override=args.data_root)
    parse_result = parse_plate_detection_ocr_dataset(dataset_config)

    samples = build_ocr_samples(
        parse_result.records,
        only_valid_format=training_config.only_valid_format,
    )
    _logger.info(
        f"Training OCR model_type={training_config.model_type} with {len(samples)} plate samples"
    )
    train_ocr_crnn_model(samples, training_config)
    _logger.info(f"OCR model artifact written to {training_config.model_output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
