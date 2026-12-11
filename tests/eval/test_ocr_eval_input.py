import csv
from pathlib import Path

from data.schemas import BoundingBox, LineCount, PlateAnnotation, PlateImageRecord
from eval.ocr_eval_input import build_ocr_eval_rows, load_prediction_map, write_ocr_eval_csv


def test_load_prediction_map_reads_requested_columns(tmp_path: Path):
    # Arrange
    predictions_csv = tmp_path / "predictions.csv"
    predictions_csv.write_text(
        f"file_path,pred_text\n{tmp_path / 'img1.jpg'},KA01AB1234\n",
        encoding="utf-8",
    )

    # Act
    mapping = load_prediction_map(
        predictions_csv,
        path_column="file_path",
        prediction_column="pred_text",
    )

    # Assert
    key = str((tmp_path / "img1.jpg").resolve())
    assert mapping[key] == "KA01AB1234"


def test_build_ocr_eval_rows_supports_empty_or_skip_missing_predictions(tmp_path: Path):
    # Arrange
    image_path = tmp_path / "img1.jpg"
    record = PlateImageRecord(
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
    )

    # Act
    rows_empty = build_ocr_eval_rows([record], {}, missing_prediction="empty")
    rows_skip = build_ocr_eval_rows([record], {}, missing_prediction="skip")

    # Assert
    assert len(rows_empty) == 1
    assert rows_empty[0]["pred_text"] == ""
    assert rows_empty[0]["line_type"] == "1-line"
    assert rows_skip == []


def test_write_ocr_eval_csv_writes_expected_columns(tmp_path: Path):
    # Arrange
    output_csv = tmp_path / "ocr_eval.csv"
    rows = [
        {
            "gt_text": "KA01AB1234",
            "pred_text": "KA01AB1234",
            "line_type": "1-line",
        }
    ]

    # Act
    write_ocr_eval_csv(rows, output_csv)

    # Assert
    with output_csv.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        loaded = list(reader)
    assert loaded == rows
