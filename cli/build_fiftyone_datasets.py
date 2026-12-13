"""CLI entrypoint for building ANPR FiftyOne datasets.

Usage:
    python -m cli.build_fiftyone_datasets --dataset all
    python -m cli.build_fiftyone_datasets --dataset vehicle --overwrite
"""

import argparse
import logging
import time

from data.config import load_dataset_config
from data.fiftyone_datasets import (
    PLATE_DATASET_NAME,
    VEHICLE_DATASET_NAME,
    build_or_load,
    build_plate_dataset,
    build_vehicle_dataset,
)
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from data.parsers.uvh26_coco import parse_uvh26_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the FiftyOne dataset build workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["vehicle", "plate", "all"],
        default="all",
        help="Which dataset(s) to build/load in FiftyOne (default: all).",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override the dataset root directory (defaults to ANPR_DATA_ROOT env var "
        "or configs/dataset_paths.yaml).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild FiftyOne datasets from scratch if they already exist.",
    )
    return parser.parse_args(argv)


def _build_vehicle(config, *, overwrite: bool):
    """Build or load the UVH-26 vehicle dataset in FiftyOne."""
    _logger.info("[vehicle] Parsing UVH-26-Val COCO annotations")
    t0 = time.time()
    records = parse_uvh26_dataset(config)
    _logger.info(f"[vehicle] Parsed {len(records)} images in {time.time() - t0:.1f}s")

    dataset, build_summary = build_or_load(
        VEHICLE_DATASET_NAME,
        lambda: build_vehicle_dataset(records),
        overwrite=overwrite,
    )
    _logger.info(
        f"[vehicle] FiftyOne dataset '{VEHICLE_DATASET_NAME}': "
        f"{build_summary.n_samples_added} samples added, "
        f"{build_summary.n_skipped_missing_file} skipped (missing file)"
    )
    return dataset


def _build_plate(config, *, overwrite: bool):
    """Build or load the plate/OCR dataset in FiftyOne."""
    _logger.info("[plate] Parsing plate_detection_ocr Pascal-VOC annotations")
    t0 = time.time()
    plate_detection_ocr_result = parse_plate_detection_ocr_dataset(config)
    _logger.info(
        f"[plate] Parsed {len(plate_detection_ocr_result.records)} images "
        f"({len(plate_detection_ocr_result.orphaned_annotations)} orphaned) "
        f"in {time.time() - t0:.1f}s"
    )

    dataset, build_summary = build_or_load(
        PLATE_DATASET_NAME,
        lambda: build_plate_dataset(plate_detection_ocr_result),
        overwrite=overwrite,
    )
    _logger.info(
        f"[plate] FiftyOne dataset '{PLATE_DATASET_NAME}': "
        f"{build_summary.n_samples_added} samples added"
    )
    return dataset


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entrypoint and return a process exit code."""
    args = _parse_args(argv)
    _logger.info(f"Starting FiftyOne dataset pipeline for dataset={args.dataset}")
    config = load_dataset_config(data_root_override=args.data_root)
    _logger.info(f"Using dataset root: {config.root}")

    if args.dataset in ("vehicle", "all"):
        _build_vehicle(config, overwrite=args.overwrite)
    if args.dataset in ("plate", "all"):
        _build_plate(config, overwrite=args.overwrite)

    _logger.info("FiftyOne datasets are ready")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
