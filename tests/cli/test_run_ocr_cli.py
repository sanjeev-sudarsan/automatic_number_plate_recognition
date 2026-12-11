from pathlib import Path

from cli.run_ocr import main
from data.schemas import BoundingBox
from train.ocr_training import OCRSample


def test_run_ocr_cli_writes_corrected_predictions(monkeypatch, tmp_path: Path):
    # Arrange
    model_path = tmp_path / "ocr_model.pt"
    model_path.write_bytes(b"mock")

    image_path = tmp_path / "img1.jpg"
    image_path.write_bytes(b"img")

    output_csv = tmp_path / "ocr_predictions.csv"

    class FakeModel:
        def to(self, _device):
            return self

    class FakeMetadata:
        charset = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        image_width = 128
        image_height = 32

    monkeypatch.setattr(
        "cli.run_ocr.load_ocr_checkpoint",
        lambda _path: (FakeModel(), FakeMetadata()),
    )
    monkeypatch.setattr("cli.run_ocr.resolve_inference_device", lambda _device: "cpu")
    monkeypatch.setattr("cli.run_ocr.load_dataset_config", lambda **_kwargs: object())
    monkeypatch.setattr(
        "cli.run_ocr.build_ocr_samples",
        lambda _records, only_valid_format: [
            OCRSample(
                file_path=str(image_path),
                plate_text="KA01AB1234",
                bbox=BoundingBox(0, 0, 10, 5),
                line_type="1-line",
            )
        ],
    )
    monkeypatch.setattr(
        "cli.run_ocr.sample_to_tensor",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr("cli.run_ocr.predict_text", lambda *_args, **_kwargs: "KA01AB1234")

    class FakeParseResult:
        records = []

    monkeypatch.setattr(
        "cli.run_ocr.parse_plate_detection_ocr_dataset",
        lambda _config: FakeParseResult(),
    )

    # Act
    exit_code = main(
        [
            "--model-path",
            str(model_path),
            "--output-csv",
            str(output_csv),
        ]
    )

    # Assert
    assert exit_code == 0
    content = output_csv.read_text(encoding="utf-8")
    assert "gt_text,pred_text,line_type" in content
    assert "KA01AB1234" in content
