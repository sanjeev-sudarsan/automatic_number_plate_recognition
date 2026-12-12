from pathlib import Path

import pytest

from train.detector_training_config import apply_training_overrides, load_training_config


def test_load_training_config_reads_yaml_values(tmp_path: Path):
    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        "\n".join(
            [
                "detector: vehicle",
                "prepared_datasets_dir: outputs/prepared",
                "project_dir: outputs/runs",
                "epochs: 12",
                "imgsz: 640",
                "batch: 4",
                "device: cpu",
                "detector_model: custom_vehicle.pt",
                "plate_model: custom_plate.pt",
            ]
        ),
        encoding="utf-8",
    )

    config = load_training_config(config_path)

    assert config.detector == "vehicle"
    assert config.prepared_datasets_dir == (tmp_path / "outputs" / "prepared").resolve()
    assert config.project_dir == (tmp_path / "outputs" / "runs").resolve()
    assert config.epochs == 12
    assert config.imgsz == 640
    assert config.batch == 4
    assert config.device == "cpu"
    assert config.detector_model == "custom_vehicle.pt"
    assert config.plate_model == "custom_plate.pt"


def test_apply_training_overrides_updates_selected_fields(tmp_path: Path):
    config_path = tmp_path / "training.yaml"
    config_path.write_text("detector: both\n", encoding="utf-8")
    config = load_training_config(config_path)

    updated = apply_training_overrides(
        config,
        detector="plate",
        prepared_datasets_dir=tmp_path / "prepared_override",
    )

    assert updated.detector == "plate"
    assert updated.prepared_datasets_dir == (tmp_path / "prepared_override").resolve()


def test_load_training_config_rejects_invalid_dataset(tmp_path: Path):
    config_path = tmp_path / "training.yaml"
    config_path.write_text("detector: unknown\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid detector"):
        load_training_config(config_path)
