"""Configuration helpers for OCR training workflows."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_OCR_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "ocr_training.yaml"


@dataclass(frozen=True)
class OCRTrainingConfig:
    """Typed settings required for fast-plate-ocr fine-tuning workflows."""

    model_type: str
    model_output_path: Path
    prepared_dataset_dir: Path
    training_output_dir: Path
    model_config_path: Path
    plate_config_path: Path
    weights_path: Path
    model_config_url: str | None
    plate_config_url: str | None
    weights_url: str | None
    val_split: float
    split_seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    label_smoothing: float
    validation_mode: str
    device: str
    keras_backend: str
    tf_cpp_min_log_level: str
    only_valid_format: bool


def _resolve_path(path_value: str, *, base_dir: Path) -> Path:
    """Resolve a configured path string into an absolute ``Path``."""

    candidate = Path(path_value).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def _load_raw_config(path: Path) -> dict[str, Any]:
    """Read raw OCR training config mapping from YAML."""

    with open(path, encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle) or {}


def _validate_config(config: OCRTrainingConfig) -> None:
    """Validate key invariants for OCR training configuration."""

    if config.model_type != "fast-plate-ocr":
        raise ValueError(f"Unsupported model_type '{config.model_type}'. Expected 'fast-plate-ocr'")
    if config.val_split <= 0 or config.val_split >= 1:
        raise ValueError(f"val_split must be between 0 and 1 (exclusive); got {config.val_split}")
    if config.epochs <= 0:
        raise ValueError(f"epochs must be positive; got {config.epochs}")
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {config.batch_size}")
    if config.learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive; got {config.learning_rate}")
    if config.weight_decay < 0:
        raise ValueError(f"weight_decay must be non-negative; got {config.weight_decay}")
    if config.label_smoothing < 0:
        raise ValueError(f"label_smoothing must be non-negative; got {config.label_smoothing}")
    if config.validation_mode not in {"off", "warn", "error"}:
        raise ValueError(
            f"validation_mode must be one of off/warn/error; got {config.validation_mode}"
        )
    if config.device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"device must be one of auto/cpu/cuda; got {config.device}")
    if config.keras_backend != "tensorflow":
        raise ValueError(
            f"keras_backend must be 'tensorflow' for this workflow; got {config.keras_backend}"
        )
    if config.tf_cpp_min_log_level not in {"0", "1", "2", "3"}:
        raise ValueError(
            "tf_cpp_min_log_level must be one of '0', '1', '2', '3'; "
            f"got {config.tf_cpp_min_log_level}"
        )


def load_ocr_training_config(config_path: Path = _DEFAULT_OCR_CONFIG_PATH) -> OCRTrainingConfig:
    """Load and validate OCR training settings from YAML."""

    resolved_config_path = config_path.expanduser().resolve()
    config_dir = resolved_config_path.parent
    raw = _load_raw_config(resolved_config_path)

    config = OCRTrainingConfig(
        model_type=str(raw.get("model_type", "fast-plate-ocr")),
        model_output_path=_resolve_path(
            str(raw.get("model_output_path", "training_runs/ocr/fast_plate_ocr_model.json")),
            base_dir=config_dir,
        ),
        prepared_dataset_dir=_resolve_path(
            str(raw.get("prepared_dataset_dir", "training_data/ocr_prepared")),
            base_dir=config_dir,
        ),
        training_output_dir=_resolve_path(
            str(raw.get("training_output_dir", "training_runs/ocr/trained_models")),
            base_dir=config_dir,
        ),
        model_config_path=_resolve_path(
            str(
                raw.get(
                    "model_config_path",
                    "training_runs/ocr/assets/cct_xs_v1_global_model_config.yaml",
                )
            ),
            base_dir=config_dir,
        ),
        plate_config_path=_resolve_path(
            str(
                raw.get(
                    "plate_config_path",
                    "training_runs/ocr/assets/cct_xs_v1_global_plate_config.yaml",
                )
            ),
            base_dir=config_dir,
        ),
        weights_path=_resolve_path(
            str(raw.get("weights_path", "training_runs/ocr/assets/cct_xs_v1_global.keras")),
            base_dir=config_dir,
        ),
        model_config_url=(
            str(raw["model_config_url"]).strip() if raw.get("model_config_url") else None
        ),
        plate_config_url=(
            str(raw["plate_config_url"]).strip() if raw.get("plate_config_url") else None
        ),
        weights_url=(str(raw["weights_url"]).strip() if raw.get("weights_url") else None),
        val_split=float(raw.get("val_split", 0.1)),
        split_seed=int(raw.get("split_seed", 42)),
        epochs=int(raw.get("epochs", 30)),
        batch_size=int(raw.get("batch_size", 32)),
        learning_rate=float(raw.get("learning_rate", 0.0005)),
        weight_decay=float(raw.get("weight_decay", 0.0005)),
        label_smoothing=float(raw.get("label_smoothing", 0.0)),
        validation_mode=str(raw.get("validation_mode", "warn")),
        device=str(raw.get("device", "auto")),
        keras_backend=str(raw.get("keras_backend", "tensorflow")),
        tf_cpp_min_log_level=str(raw.get("tf_cpp_min_log_level", "2")),
        only_valid_format=bool(raw.get("only_valid_format", True)),
    )
    _validate_config(config)
    return config


def apply_ocr_training_overrides(
    config: OCRTrainingConfig,
    *,
    model_output_path: Path | None = None,
    training_output_dir: Path | None = None,
) -> OCRTrainingConfig:
    """Apply optional CLI overrides on top of a loaded OCR training config."""

    updated = replace(
        config,
        model_output_path=(
            model_output_path.expanduser().resolve()
            if model_output_path
            else config.model_output_path
        ),
        training_output_dir=(
            training_output_dir.expanduser().resolve()
            if training_output_dir
            else config.training_output_dir
        ),
    )
    _validate_config(updated)
    return updated
