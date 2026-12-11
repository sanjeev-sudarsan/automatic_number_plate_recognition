"""Train baseline YOLO detectors.

Usage:
    python -m cli.train_detectors --config configs/detector_training.yaml
    anpr-train-detectors --config configs/detector_training.yaml
"""

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

from train.detector_training_config import apply_training_overrides, load_training_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for config-driven detector training."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector_training.yaml")
    parser.add_argument("--detector", choices=["vehicle", "plate", "both"], default=None)
    parser.add_argument("--prepared-dir", default=None)
    parser.add_argument("--project-dir", default=None)
    return parser.parse_args(argv)


def _validate_prepared_yaml(path: Path, dataset_name: str) -> Path:
    """Validate that a prepared YOLO YAML exists for the requested dataset."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared {dataset_name} dataset YAML not found at {path}. "
            f"Run anpr-prepare-data --output-dir {path.parent.parent.parent} first."
        )
    return path


def main(argv: list[str] | None = None) -> int:
    """Train detectors using existing prepared YOLO datasets and a YAML configuration."""

    args = _parse_args(argv)
    training_config = load_training_config(Path(args.config))
    training_config = apply_training_overrides(
        training_config,
        detector=args.detector,
        prepared_dir=Path(args.prepared_dir) if args.prepared_dir else None,
        project_dir=Path(args.project_dir) if args.project_dir else None,
    )

    _logger.info(
        "Training setup: "
        f"detector={training_config.detector}, epochs={training_config.epochs}, "
        f"imgsz={training_config.imgsz}, batch={training_config.batch}, "
        f"device={training_config.device}"
    )

    prepared_dir = training_config.prepared_dir
    project_dir = training_config.project_dir
    project_dir.mkdir(parents=True, exist_ok=True)

    detector_configs = {
        "vehicle": {
            "yaml": prepared_dir / "vehicle_detection" / "dataset_vehicle.yaml",
            "model": training_config.vehicle_model,
            "run_name": "vehicle_detector",
        },
        "plate": {
            "yaml": prepared_dir / "plate_detection" / "dataset_plate.yaml",
            "model": training_config.plate_model,
            "run_name": "plate_detector",
        },
    }
    selected_detectors = (
        ["vehicle", "plate"] if training_config.detector == "both" else [training_config.detector]
    )

    for detector_name in selected_detectors:
        detector_config = detector_configs[detector_name]
        yaml_path = _validate_prepared_yaml(detector_config["yaml"], detector_name)
        _logger.info(f"Starting {detector_name} detector training from {detector_config['model']}")
        model = YOLO(detector_config["model"])
        model.train(
            data=str(yaml_path),
            epochs=training_config.epochs,
            imgsz=training_config.imgsz,
            batch=training_config.batch,
            project=str(project_dir),
            name=detector_config["run_name"],
            exist_ok=True,
            device=training_config.device,
        )

    _logger.info("Detector training runs completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
