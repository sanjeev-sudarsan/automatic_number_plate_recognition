from pathlib import Path

import pytest

from train.ocr_training_config import apply_ocr_training_overrides, load_ocr_training_config


def test_load_ocr_training_config_reads_yaml_values(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model_type: crnn-ctc",
                "model_output_path: artifacts/ocr.pt",
                "charset: ABC123",
                "image_width: 96",
                "image_height: 32",
                "max_label_length: 10",
                "batch_size: 4",
                "epochs: 2",
                "learning_rate: 0.0005",
                "weight_decay: 0.00001",
                "device: cpu",
                "only_valid_format: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Act
    config = load_ocr_training_config(config_path)

    # Assert
    assert config.model_type == "crnn-ctc"
    assert config.charset == "ABC123"
    assert config.image_width == 96
    assert config.image_height == 32
    assert config.max_label_length == 10
    assert config.batch_size == 4
    assert config.epochs == 2
    assert config.learning_rate == 0.0005
    assert config.weight_decay == 0.00001
    assert config.device == "cpu"
    assert config.only_valid_format is False
    assert config.model_output_path == (tmp_path / "artifacts" / "ocr.pt").resolve()


def test_apply_ocr_training_overrides_updates_model_output_path(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text("model_type: crnn-ctc\n", encoding="utf-8")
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


def test_load_ocr_training_config_rejects_empty_charset(tmp_path: Path):
    # Arrange
    config_path = tmp_path / "ocr_training.yaml"
    config_path.write_text("model_type: crnn-ctc\ncharset: ''\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="charset"):
        load_ocr_training_config(config_path)
