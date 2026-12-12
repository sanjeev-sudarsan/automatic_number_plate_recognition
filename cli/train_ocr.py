"""Fine-tune fast-plate-ocr model from parsed plate crops.

Usage:
    anpr-train-ocr --config configs/ocr_training.yaml
"""

import argparse
import importlib
import logging
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

from data.config import load_dataset_config
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from models.fast_plate_ocr_model import (
    FastPlateOCRSpec,
    save_fast_plate_ocr_spec,
)
from train.ocr_training import build_ocr_samples, export_fast_plate_ocr_dataset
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
    parser.add_argument("--training-output-dir", default=None)
    return parser.parse_args(argv)


def _ensure_file_from_url(path: Path, url: str | None) -> Path:
    """Ensure a required training asset exists locally, downloading if configured."""

    if path.is_file():
        return path
    if not url:
        raise FileNotFoundError(
            f"Required training asset not found at {path}. "
            "Set the corresponding *_url in OCR config or provide the file locally."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    _logger.info(f"Downloading training asset {path.name} from {url}")
    urllib.request.urlretrieve(url, path)
    return path


def _run_fast_plate_ocr_command(args: list[str], env: dict[str, str]) -> None:
    """Execute fast-plate-ocr CLI command with PATH and module fallbacks."""

    executable = shutil.which("fast-plate-ocr")
    if executable:
        command = [executable, *args]
    else:
        try:
            importlib.import_module("fast_plate_ocr.cli.cli")
        except ModuleNotFoundError as error:
            raise FileNotFoundError(
                "fast-plate-ocr CLI was not found on PATH and Python module import failed. "
                "Install with: pip install 'fast-plate-ocr[train,onnx]'"
            ) from error
        command = [
            sys.executable,
            "-c",
            ("from fast_plate_ocr.cli.cli import main_cli; import sys; sys.exit(main_cli())"),
            *args,
        ]

    _logger.info("Running command: %s", " ".join(command))
    subprocess.run(command, env=env, check=True)


def _find_latest_training_run(training_output_dir: Path) -> Path:
    """Find the newest run directory containing a ``best.keras`` checkpoint."""

    # Preferred path: fast-plate-ocr creates timestamped run subdirectories here.
    if training_output_dir.exists():
        candidate_dirs = [child for child in training_output_dir.iterdir() if child.is_dir()]
        # A valid run must contain the exported best Keras checkpoint.
        candidate_dirs = [child for child in candidate_dirs if (child / "best.keras").is_file()]
        if candidate_dirs:
            # Pick the most recently modified run as the latest training output.
            return max(candidate_dirs, key=lambda path: path.stat().st_mtime)

    # Fallback: some environments write outputs in cwd or adjacent folders.
    fallback_roots = [Path.cwd(), training_output_dir.parent, training_output_dir]
    best_files: list[Path] = []
    for root in fallback_roots:
        if not root.exists():
            continue
        # Recursively search for checkpoint markers to recover the run directory.
        best_files.extend(root.rglob("best.keras"))

    if not best_files:
        raise FileNotFoundError(
            "No fast-plate-ocr training artifacts found (best.keras). "
            f"Checked {training_output_dir} and nearby roots under {Path.cwd()}."
        )

    # Resolve the run directory from the newest discovered checkpoint file.
    latest_best = max(best_files, key=lambda path: path.stat().st_mtime)
    return latest_best.parent


def _build_training_env(
    *,
    keras_backend: str,
    tf_cpp_min_log_level: str,
    device: str,
) -> dict[str, str]:
    """Build subprocess environment for Keras backend and device selection."""

    env = os.environ.copy()
    env["KERAS_BACKEND"] = keras_backend
    env["TF_CPP_MIN_LOG_LEVEL"] = tf_cpp_min_log_level
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    elif device == "cuda":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def _assert_finetune_dependencies() -> None:
    """Validate that required fine-tuning Python dependencies are importable."""

    missing: list[str] = []
    for package in ("keras", "albumentations"):
        try:
            importlib.import_module(package)
        except ModuleNotFoundError:
            missing.append(package)

    if missing:
        raise ModuleNotFoundError(
            "Missing OCR fine-tuning dependencies: "
            f"{', '.join(missing)}. Install with: pip install 'fast-plate-ocr[train,onnx]' "
            "and a TensorFlow backend (for example: pip install 'tensorflow>=2.16,<3')."
        )


def _build_dataset_tuned_plate_config(
    *,
    base_plate_config_path: Path,
    output_dir: Path,
    samples,
) -> Path:
    """Create a plate-config variant aligned to dataset max length/charset."""

    payload = yaml.safe_load(base_plate_config_path.read_text(encoding="utf-8")) or {}

    max_length = max(len(sample.plate_text.strip()) for sample in samples) if samples else 1
    current_slots = int(payload.get("max_plate_slots", 0) or 0)
    if current_slots < max_length:
        _logger.info(
            "Increasing max_plate_slots in training plate config from %d to %d",
            current_slots,
            max_length,
        )
        payload["max_plate_slots"] = max_length

    existing_alphabet = str(payload.get("alphabet", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"))
    pad_char = str(payload.get("pad_char", "_"))
    dataset_chars = {
        char
        for sample in samples
        for char in sample.plate_text.strip().upper()
        if char and not char.isspace()
    }
    alphabet_chars = set(existing_alphabet)
    missing_chars = sorted(dataset_chars - alphabet_chars)
    if missing_chars:
        _logger.info(
            "Extending alphabet in training plate config with %d missing chars: %s",
            len(missing_chars),
            "".join(missing_chars),
        )
        payload["alphabet"] = existing_alphabet + "".join(missing_chars)
    else:
        payload["alphabet"] = existing_alphabet

    if pad_char not in payload["alphabet"]:
        payload["alphabet"] = payload["alphabet"] + pad_char
    payload["pad_char"] = pad_char

    output_dir.mkdir(parents=True, exist_ok=True)
    tuned_path = output_dir / "plate_config_tuned.yaml"
    tuned_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return tuned_path


def main(argv: list[str] | None = None) -> int:
    """Fine-tune fast-plate-ocr model and persist Keras-based model spec."""

    args = _parse_args(argv)
    # Load OCR training config and apply optional CLI path overrides.
    training_config = load_ocr_training_config(Path(args.config))
    training_config = apply_ocr_training_overrides(
        training_config,
        model_output_path=Path(args.model_output) if args.model_output else None,
        training_output_dir=(Path(args.training_output_dir) if args.training_output_dir else None),
    )

    _assert_finetune_dependencies()

    # Resolve/download upstream fine-tuning assets.
    model_config_path = _ensure_file_from_url(
        training_config.model_config_path,
        training_config.model_config_url,
    )
    plate_config_path = _ensure_file_from_url(
        training_config.plate_config_path,
        training_config.plate_config_url,
    )
    weights_path = _ensure_file_from_url(
        training_config.weights_path,
        training_config.weights_url,
    )

    dataset_config = load_dataset_config(data_root_override=args.data_root)
    parse_result = parse_plate_detection_ocr_dataset(dataset_config)

    # Build OCR samples from parsed annotations.
    samples = build_ocr_samples(
        parse_result.records,
        only_valid_format=training_config.only_valid_format,
    )
    _logger.info(
        f"Preparing OCR fine-tune model_type={training_config.model_type} "
        f"with {len(samples)} reference samples"
    )

    prepared = export_fast_plate_ocr_dataset(
        samples,
        dataset_dir=training_config.prepared_dataset_dir,
        val_split=training_config.val_split,
        split_seed=training_config.split_seed,
    )

    # Create a plate config aligned to dataset text length/charset constraints.
    tuned_plate_config_path = _build_dataset_tuned_plate_config(
        base_plate_config_path=plate_config_path,
        output_dir=training_config.prepared_dataset_dir,
        samples=samples,
    )
    _logger.info(
        "Prepared OCR training dataset at %s (train=%d, val=%d)",
        prepared.dataset_dir,
        prepared.train_samples,
        prepared.val_samples,
    )

    train_env = _build_training_env(
        keras_backend=training_config.keras_backend,
        tf_cpp_min_log_level=training_config.tf_cpp_min_log_level,
        device=training_config.device,
    )

    # Validate generated train/val CSVs and print data stats before training.
    _run_fast_plate_ocr_command(
        [
            "validate-dataset",
            "--annotations-file",
            str(prepared.train_csv_path),
            "--plate-config-file",
            str(tuned_plate_config_path),
            "--export-fixed",
            "train_annotations_fixed.csv",
            "--warn-only",
        ],
        train_env,
    )

    _run_fast_plate_ocr_command(
        [
            "validate-dataset",
            "--annotations-file",
            str(prepared.val_csv_path),
            "--plate-config-file",
            str(tuned_plate_config_path),
            "--export-fixed",
            "val_annotations_fixed.csv",
            "--warn-only",
        ],
        train_env,
    )

    _run_fast_plate_ocr_command(
        [
            "dataset-stats",
            "--annotations",
            str(prepared.train_csv_path),
            "--plate-config-file",
            str(tuned_plate_config_path),
        ],
        train_env,
    )

    # Launch fast-plate-ocr fine-tuning with the configured hyperparameters.
    _run_fast_plate_ocr_command(
        [
            "train",
            "--model-config-file",
            str(model_config_path),
            "--plate-config-file",
            str(tuned_plate_config_path),
            "--annotations",
            str(prepared.train_csv_path),
            "--val-annotations",
            str(prepared.val_csv_path),
            "--validate-dataset",
            training_config.validation_mode,
            "--epochs",
            str(training_config.epochs),
            "--batch-size",
            str(training_config.batch_size),
            "--output-dir",
            str(training_config.training_output_dir),
            "--weights-path",
            str(weights_path),
            "--label-smoothing",
            str(training_config.label_smoothing),
            "--weight-decay",
            str(training_config.weight_decay),
            "--lr",
            str(training_config.learning_rate),
            "--seed",
            str(training_config.split_seed),
        ],
        train_env,
    )

    # Resolve newest run and persist a local model spec for downstream tooling.
    latest_run_dir = _find_latest_training_run(training_config.training_output_dir)
    best_keras_model = latest_run_dir / "best.keras"
    if not best_keras_model.is_file():
        raise FileNotFoundError(f"Expected Keras training artifact not found at {best_keras_model}")

    save_fast_plate_ocr_spec(
        FastPlateOCRSpec(
            model_type=training_config.model_type,
            hub_ocr_model=None,
            device=training_config.device,
            onnx_model_path=None,
            keras_model_path=str(best_keras_model),
            plate_config_path=str(tuned_plate_config_path),
        ),
        training_config.model_output_path,
    )
    _logger.info(
        "OCR fine-tuning completed. model_spec=%s run_dir=%s",
        training_config.model_output_path,
        latest_run_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
