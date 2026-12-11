from pathlib import Path

from data.schemas import BoundingBox, LineCount, PlateAnnotation, PlateImageRecord


def test_train_ocr_cli_writes_model_artifact(monkeypatch, tmp_path: Path):
    # Arrange
    output_model = tmp_path / "ocr_model.pt"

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
            model_type="crnn-ctc",
            model_output_path=output_model,
            charset="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            image_width=128,
            image_height=32,
            max_label_length=12,
            batch_size=2,
            epochs=1,
            learning_rate=0.001,
            weight_decay=0.0001,
            device="cpu",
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
        "train_ocr_crnn_model",
        lambda _samples, config: output_model.write_bytes(b"ocr-checkpoint"),
    )

    # Act
    exit_code = train_ocr.main(["--config", str(tmp_path / "ocr_training.yaml")])

    # Assert
    assert exit_code == 0
    assert output_model.is_file()
