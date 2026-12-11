"""Configuration helpers for OCR training workflows."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_OCR_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "ocr_training.yaml"


@dataclass(frozen=True)
class OCRTrainingConfig:
    """Typed settings required for OCR training."""

    model_type: str
    model_output_path: Path
    charset: str
    image_width: int
    image_height: int
    max_label_length: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    device: str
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

    if config.model_type != "crnn-ctc":
        raise ValueError(f"Unsupported model_type '{config.model_type}'. Expected 'crnn-ctc'")
    if not config.charset:
        raise ValueError("charset must not be empty")
    if config.image_width <= 0:
        raise ValueError(f"image_width must be positive; got {config.image_width}")
    if config.image_height <= 0:
        raise ValueError(f"image_height must be positive; got {config.image_height}")
    if config.max_label_length <= 0:
        raise ValueError(f"max_label_length must be positive; got {config.max_label_length}")
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {config.batch_size}")
    if config.epochs <= 0:
        raise ValueError(f"epochs must be positive; got {config.epochs}")
    if config.learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive; got {config.learning_rate}")
    if config.weight_decay < 0:
        raise ValueError(f"weight_decay must be non-negative; got {config.weight_decay}")


def load_ocr_training_config(config_path: Path = _DEFAULT_OCR_CONFIG_PATH) -> OCRTrainingConfig:
    """Load and validate OCR training settings from YAML."""

    resolved_config_path = config_path.expanduser().resolve()
    config_dir = resolved_config_path.parent
    raw = _load_raw_config(resolved_config_path)

    config = OCRTrainingConfig(
        model_type=str(raw.get("model_type", "crnn-ctc")),
        model_output_path=_resolve_path(
            str(raw.get("model_output_path", "models/ocr/crnn_ocr.pt")),
            base_dir=config_dir,
        ),
        charset=str(raw.get("charset", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")),
        image_width=int(raw.get("image_width", 128)),
        image_height=int(raw.get("image_height", 32)),
        max_label_length=int(raw.get("max_label_length", 12)),
        batch_size=int(raw.get("batch_size", 32)),
        epochs=int(raw.get("epochs", 8)),
        learning_rate=float(raw.get("learning_rate", 0.001)),
        weight_decay=float(raw.get("weight_decay", 0.0001)),
        device=str(raw.get("device", "auto")),
        only_valid_format=bool(raw.get("only_valid_format", True)),
    )
    _validate_config(config)
    return config


def apply_ocr_training_overrides(
    config: OCRTrainingConfig,
    *,
    model_output_path: Path | None = None,
) -> OCRTrainingConfig:
    """Apply optional CLI overrides on top of a loaded OCR training config."""

    updated = replace(
        config,
        model_output_path=(
            model_output_path.expanduser().resolve()
            if model_output_path
            else config.model_output_path
        ),
    )
    _validate_config(updated)
    return updated
