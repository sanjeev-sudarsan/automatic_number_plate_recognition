from pathlib import Path

import pytest

from train.ocr_training_config import apply_ocr_training_overrides, load_ocr_training_config


def test_load_ocr_training_config_reads_yaml_values(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model_type: fast-plate-ocr",
                "model_output_path: artifacts/ocr_model.json",
                "prepared_dataset_dir: artifacts/prepared",
                "training_output_dir: artifacts/trained_models",
                "model_config_path: assets/model_config.yaml",
                "plate_config_path: assets/plate_config.yaml",
                "weights_path: assets/model.keras",
                "val_split: 0.2",
                "split_seed: 123",
                "epochs: 5",
                "batch_size: 16",
                "learning_rate: 0.001",
                "weight_decay: 0.0001",
                "label_smoothing: 0.01",
                "validation_mode: error",
                "device: cpu",
                "keras_backend: tensorflow",
                "tf_cpp_min_log_level: '3'",
                "only_valid_format: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Act
    config = load_ocr_training_config(config_path)

    # Assert
    assert config.model_type == "fast-plate-ocr"
    assert config.prepared_dataset_dir == (tmp_path / "artifacts" / "prepared").resolve()
    assert config.training_output_dir == (tmp_path / "artifacts" / "trained_models").resolve()
    assert config.model_config_path == (tmp_path / "assets" / "model_config.yaml").resolve()
    assert config.plate_config_path == (tmp_path / "assets" / "plate_config.yaml").resolve()
    assert config.weights_path == (tmp_path / "assets" / "model.keras").resolve()
    assert config.val_split == 0.2
    assert config.split_seed == 123
    assert config.epochs == 5
    assert config.batch_size == 16
    assert config.learning_rate == 0.001
    assert config.weight_decay == 0.0001
    assert config.label_smoothing == 0.01
    assert config.validation_mode == "error"
    assert config.device == "cpu"
    assert config.keras_backend == "tensorflow"
    assert config.tf_cpp_min_log_level == "3"
    assert config.only_valid_format is False
    assert config.model_output_path == (tmp_path / "artifacts" / "ocr_model.json").resolve()


def test_apply_ocr_training_overrides_updates_model_output_path(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text("model_type: fast-plate-ocr\n", encoding="utf-8")
    config = load_ocr_training_config(config_path)

    # Act
    updated = apply_ocr_training_overrides(config, model_output_path=tmp_path / "override.json")

    # Assert
    assert updated.model_output_path == (tmp_path / "override.json").resolve()


def test_load_ocr_training_config_rejects_unsupported_model_type(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text("model_type: unsupported\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="Unsupported model_type"):
        load_ocr_training_config(config_path)


def test_load_ocr_training_config_rejects_invalid_val_split(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text("model_type: fast-plate-ocr\nval_split: 1.0\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="val_split"):
        load_ocr_training_config(config_path)


def test_load_ocr_training_config_rejects_invalid_device(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text(
        "model_type: fast-plate-ocr\ndevice: invalid\n",
        encoding="utf-8",
    )

    # Act / Assert
    with pytest.raises(ValueError, match="device"):
        load_ocr_training_config(config_path)


def test_load_ocr_training_config_rejects_invalid_backend(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text(
        "model_type: fast-plate-ocr\nkeras_backend: jax\n",
        encoding="utf-8",
    )

    # Act / Assert
    with pytest.raises(ValueError, match="keras_backend"):
        load_ocr_training_config(config_path)
