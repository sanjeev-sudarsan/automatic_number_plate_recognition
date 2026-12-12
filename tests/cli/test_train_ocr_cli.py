from pathlib import Path

from data.schemas import BoundingBox, LineCount, PlateAnnotation, PlateImageRecord
from train.ocr_training import OCRPreparedDataset


def test_train_ocr_cli_writes_model_artifact(monkeypatch, tmp_path: Path):
    # Arrange
    output_model = tmp_path / "ocr_model.json"
    training_output_dir = tmp_path / "trained_models"
    latest_run_dir = training_output_dir / "2026-12-12_00-00-00"
    latest_run_dir.mkdir(parents=True, exist_ok=True)
    (latest_run_dir / "best.keras").write_bytes(b"keras")
    (latest_run_dir / "best.onnx").write_bytes(b"onnx")

    model_config_path = tmp_path / "assets" / "model_config.yaml"
    plate_config_path = tmp_path / "assets" / "plate_config.yaml"
    weights_path = tmp_path / "assets" / "model.keras"
    model_config_path.parent.mkdir(parents=True, exist_ok=True)
    model_config_path.write_text("x: 1\n", encoding="utf-8")
    plate_config_path.write_text("x: 1\n", encoding="utf-8")
    weights_path.write_bytes(b"weights")

    class FakeParseResult:
        def __init__(self, records_value):
            self.records = records_value

    records = (
        PlateImageRecord(
            file_path=str(tmp_path / "img1.jpg"),
            source_subset="olx",
            width=100,
            height=50,
            annotations=(
                PlateAnnotation(
                    plate_text="KA01AB1234",
                    bbox=BoundingBox(0, 0, 10, 5),
                    line_count_pred=LineCount.ONE_LINE,
                    is_valid_format=True,
                ),
            ),
        ),
    )

    from cli import train_ocr
    from train.ocr_training_config import OCRTrainingConfig

    monkeypatch.setattr(
        train_ocr,
        "load_ocr_training_config",
        lambda _path: OCRTrainingConfig(
            model_type="fast-plate-ocr",
            model_output_path=output_model,
            prepared_dataset_dir=tmp_path / "prepared_dataset",
            training_output_dir=training_output_dir,
            model_config_path=model_config_path,
            plate_config_path=plate_config_path,
            weights_path=weights_path,
            model_config_url=None,
            plate_config_url=None,
            weights_url=None,
            val_split=0.1,
            split_seed=42,
            epochs=2,
            batch_size=4,
            learning_rate=0.001,
            weight_decay=0.0001,
            label_smoothing=0.0,
            validation_mode="warn",
            device="cpu",
            keras_backend="tensorflow",
            tf_cpp_min_log_level="2",
            only_valid_format=True,
        ),
    )
    monkeypatch.setattr(train_ocr, "load_dataset_config", lambda **_kwargs: object())
    monkeypatch.setattr(
        train_ocr,
        "parse_plate_detection_ocr_dataset",
        lambda _config: FakeParseResult(records),
    )
    monkeypatch.setattr(
        train_ocr,
        "_ensure_file_from_url",
        lambda path, _url: path,
    )
    monkeypatch.setattr(train_ocr, "_assert_finetune_dependencies", lambda: None)
    monkeypatch.setattr(
        train_ocr,
        "export_fast_plate_ocr_dataset",
        lambda *_args, **_kwargs: OCRPreparedDataset(
            dataset_dir=tmp_path / "prepared_dataset",
            train_csv_path=tmp_path / "prepared_dataset" / "train_annotations.csv",
            val_csv_path=tmp_path / "prepared_dataset" / "val_annotations.csv",
            train_samples=1,
            val_samples=1,
        ),
    )
    monkeypatch.setattr(
        train_ocr,
        "_run_fast_plate_ocr_command",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        train_ocr,
        "_find_latest_training_run",
        lambda _path: latest_run_dir,
    )
    monkeypatch.setattr(
        train_ocr,
        "save_fast_plate_ocr_spec",
        lambda _spec, _output: output_model.write_text("{}", encoding="utf-8"),
    )

    # Act
    exit_code = train_ocr.main(["--config", str(tmp_path / "ocr_training.yaml")])

    # Assert
    assert exit_code == 0
    assert output_model.is_file()
