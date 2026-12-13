"""Prepare YOLO-compatible datasets for training.

Usage:
    python -m cli.prepare_training_data --output-dir training_data
    anpr-prepare-data --output-dir training_data
"""

import argparse
import logging
from pathlib import Path

from data.config import load_dataset_config
from data.yolo_export import export_local_training_datasets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for YOLO training-data preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override dataset root directory (defaults to ANPR_DATA_ROOT env var or config).",
    )
    parser.add_argument(
        "--output-dir",
        default="training_data",
        help="Directory where YOLO datasets and YAML files are written.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio in [0,1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic split seed.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Export local datasets into YOLO training format and report output paths."""
    args = _parse_args(argv)
    _logger.info(
        "Preparing training datasets with output_dir=%s, val_ratio=%.3f, seed=%d",
        args.output_dir,
        args.val_ratio,
        args.seed,
    )

    if not (0.0 <= args.val_ratio < 1.0):
        raise ValueError("--val-ratio must satisfy 0.0 <= val_ratio < 1.0")

    config = load_dataset_config(data_root_override=args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Create output path early so permission/path failures are surfaced immediately.

    vehicle, plate = export_local_training_datasets(
        config,
        output_dir=output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    _logger.info(f"Vehicle YOLO YAML: {vehicle.yaml_path}")
    _logger.info(f"Plate YOLO YAML: {plate.yaml_path}")
    _logger.info(
        "Exported images: "
        f"vehicle={vehicle.n_train_images + vehicle.n_val_images}, "
        f"plate={plate.n_train_images + plate.n_val_images}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
