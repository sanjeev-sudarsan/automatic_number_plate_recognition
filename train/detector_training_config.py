"""Configuration helpers for detector training.

This module loads and validates the YAML configuration used by the detector
training CLI, so training runs can be reproduced without long CLI invocations.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_TRAINING_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "detector_training.yaml"
)
_ALLOWED_DETECTORS = {"vehicle", "plate", "both"}


@dataclass(frozen=True)
class TrainingConfig:
    """Typed settings required for detector training from prepared datasets."""

    detector: str
    prepared_datasets_dir: Path
    project_dir: Path
    epochs: int
    imgsz: int
    batch: int
    device: str
    detector_model: str
    plate_model: str


def _load_raw_training_config(config_path: Path) -> dict[str, Any]:
    """Load a raw training-config mapping from YAML."""

    with open(config_path, encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle) or {}


def _resolve_path(path_value: str, *, base_dir: Path) -> Path:
    """Resolve a configured path string into an absolute ``Path``."""

    candidate = Path(path_value).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def _validate_config(config: TrainingConfig) -> None:
    """Validate key invariants for training configuration values."""

    if config.detector not in _ALLOWED_DETECTORS:
        raise ValueError(
            f"Invalid detector '{config.detector}'. Expected one of: {sorted(_ALLOWED_DETECTORS)}"
        )
    if config.epochs <= 0:
        raise ValueError(f"epochs must be positive; got {config.epochs}")
    if config.imgsz <= 0:
        raise ValueError(f"imgsz must be positive; got {config.imgsz}")
    if config.batch <= 0:
        raise ValueError(f"batch must be positive; got {config.batch}")


def load_training_config(
    config_path: Path = _DEFAULT_TRAINING_CONFIG_PATH,
) -> TrainingConfig:
    """Load and validate detector training settings from YAML."""

    resolved_config_path = config_path.expanduser().resolve()
    config_dir = resolved_config_path.parent
    raw = _load_raw_training_config(resolved_config_path)

    config = TrainingConfig(
        detector=str(raw.get("detector", "both")),
        prepared_datasets_dir=_resolve_path(
            str(raw.get("prepared_datasets_dir", "training_data")),
            base_dir=config_dir,
        ),
        project_dir=_resolve_path(
            str(raw.get("project_dir", "models/training_runs")),
            base_dir=config_dir,
        ),
        epochs=int(raw.get("epochs", 30)),
        imgsz=int(raw.get("imgsz", 960)),
        batch=int(raw.get("batch", 8)),
        device=str(raw.get("device", "0")),
        detector_model=str(raw.get("detector_model", raw.get("vehicle_model", "yolov8n.pt"))),
        plate_model=str(raw.get("plate_model", "yolov8n.pt")),
    )

    _validate_config(config)
    return config


def apply_training_overrides(
    config: TrainingConfig,
    *,
    detector: str | None = None,
    prepared_datasets_dir: Path | None = None,
    project_dir: Path | None = None,
) -> TrainingConfig:
    """Apply optional CLI overrides on top of a loaded training config."""

    updated = replace(
        config,
        detector=detector or config.detector,
        prepared_datasets_dir=(
            prepared_datasets_dir.expanduser().resolve()
            if prepared_datasets_dir
            else config.prepared_datasets_dir
        ),
        project_dir=(project_dir.expanduser().resolve() if project_dir else config.project_dir),
    )
    _validate_config(updated)
    return updated
