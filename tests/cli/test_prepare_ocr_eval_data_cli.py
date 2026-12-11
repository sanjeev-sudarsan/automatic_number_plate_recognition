from pathlib import Path

from data.schemas import BoundingBox, LineCount, PlateAnnotation, PlateImageRecord


def test_prepare_ocr_eval_data_cli_writes_expected_rows(monkeypatch, tmp_path: Path):
    # Arrange
    predictions_csv = tmp_path / "predictions_raw.csv"
    image_path = tmp_path / "img1.jpg"
    predictions_csv.write_text(
        f"file_path,pred_text\n{image_path},KA01AB1234\n",
        encoding="utf-8",
    )

    records = (
        PlateImageRecord(
            file_path=str(image_path),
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

    class FakeParseResult:
        def __init__(self, records_value):
            self.records = records_value

    from cli import prepare_ocr_eval_data

    monkeypatch.setattr(prepare_ocr_eval_data, "load_dataset_config", lambda **_kwargs: object())
    monkeypatch.setattr(
        prepare_ocr_eval_data,
        "parse_plate_detection_ocr_dataset",
        lambda _config: FakeParseResult(records),
    )

    output_csv = tmp_path / "ocr_predictions.csv"

    # Act
    exit_code = prepare_ocr_eval_data.main(
        [
            "--predictions-csv",
            str(predictions_csv),
            "--output-csv",
            str(output_csv),
        ]
    )

    # Assert
    assert exit_code == 0
    content = output_csv.read_text(encoding="utf-8")
    assert "gt_text,pred_text,line_type" in content
    assert "KA01AB1234,KA01AB1234,1-line" in content
