import importlib
import sys
import types
from pathlib import Path


def _write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_train_detectors_cli_trains_only_selected_detector(monkeypatch, tmp_path: Path):
    # Arrange
    prepared_datasets_dir = tmp_path / "prepared"
    project_dir = tmp_path / "runs"
    vehicle_yaml = prepared_datasets_dir / "vehicle_detection" / "dataset_vehicle.yaml"
    plate_yaml = prepared_datasets_dir / "plate_detection" / "dataset_plate.yaml"
    _write_yaml(vehicle_yaml, "path: /tmp\ntrain: images/train\nval: images/val\nnames: [car]\n")
    _write_yaml(plate_yaml, "path: /tmp\ntrain: images/train\nval: images/val\nnames: [plate]\n")

    config_path = tmp_path / "detector_training.yaml"
    _write_yaml(
        config_path,
        "\n".join(
            [
                "detector: both",
                f"prepared_datasets_dir: {prepared_datasets_dir}",
                f"project_dir: {project_dir}",
                "epochs: 3",
                "imgsz: 640",
                "batch: 2",
                "device: cpu",
                "detector_model: vehicle_model.pt",
                "plate_model: plate_model.pt",
            ]
        )
        + "\n",
    )

    train_calls: list[dict] = []

    class FakeYOLO:
        def __init__(self, model: str):
            self.model = model

        def train(self, **kwargs):
            train_calls.append({"model": self.model, **kwargs})

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    train_detectors = importlib.import_module("cli.train_detectors")
    train_detectors = importlib.reload(train_detectors)

    # Act
    exit_code = train_detectors.main(
        [
            "--config",
            str(config_path),
            "--detector",
            "vehicle",
        ]
    )

    # Assert
    assert exit_code == 0
    assert len(train_calls) == 1
    assert train_calls[0]["model"] == "vehicle_model.pt"
    assert train_calls[0]["name"] == "vehicle_detector"
    assert Path(train_calls[0]["data"]).name == "dataset_vehicle.yaml"
