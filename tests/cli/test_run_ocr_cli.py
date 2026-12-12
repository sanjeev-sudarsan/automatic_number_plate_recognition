from pathlib import Path

from cli.run_ocr import main
from data.schemas import BoundingBox
from models.fast_plate_ocr_model import FastPlateOCRSpec
from train.ocr_training import OCRSample


def test_run_ocr_cli_writes_corrected_predictions(monkeypatch, tmp_path: Path):
    # Arrange
    model_path = tmp_path / "ocr_model.json"
    model_path.write_text("{}", encoding="utf-8")

    image_path = tmp_path / "img1.jpg"
    image_path.write_bytes(b"img")

    output_csv = tmp_path / "ocr_predictions.csv"

    monkeypatch.setattr(
        "cli.run_ocr.load_fast_plate_ocr_spec",
        lambda _path: FastPlateOCRSpec(
            model_type="fast-plate-ocr",
            hub_ocr_model=None,
            device="cpu",
            onnx_model_path=str(tmp_path / "best.onnx"),
            plate_config_path=str(tmp_path / "plate_config.yaml"),
        ),
    )
    monkeypatch.setattr(
        "cli.run_ocr.create_fast_plate_recognizer_from_spec",
        lambda *_args, **_kwargs: object(),
    )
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
        "cli.run_ocr.sample_to_rgb_array",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr("cli.run_ocr.predict_plate_text", lambda *_args, **_kwargs: "KA01AB1234")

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
