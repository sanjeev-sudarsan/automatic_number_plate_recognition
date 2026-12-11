"""Helpers for building OCR evaluation input CSV files."""

import csv
from pathlib import Path

from data.schemas import PlateImageRecord


def load_prediction_map(
    predictions_csv_path: Path,
    *,
    path_column: str,
    prediction_column: str,
) -> dict[str, str]:
    """Load a mapping from image path to predicted OCR text from a CSV file."""

    mapping: dict[str, str] = {}
    with predictions_csv_path.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        for row in reader:
            path_value = (row.get(path_column) or "").strip()
            if not path_value:
                continue
            resolved_path = str(Path(path_value).expanduser().resolve())
            mapping[resolved_path] = (row.get(prediction_column) or "").strip()

    return mapping


def build_ocr_eval_rows(
    records: list[PlateImageRecord],
    prediction_by_path: dict[str, str],
    *,
    missing_prediction: str,
) -> list[dict[str, str]]:
    """Build OCR evaluation rows with ``gt_text,pred_text,line_type`` columns."""

    rows: list[dict[str, str]] = []
    for record in records:
        resolved_path = str(Path(record.file_path).expanduser().resolve())
        prediction = prediction_by_path.get(resolved_path)
        if prediction is None and missing_prediction == "skip":
            continue

        pred_text = prediction or ""
        for annotation in record.annotations:
            rows.append(
                {
                    "gt_text": annotation.plate_text,
                    "pred_text": pred_text,
                    "line_type": annotation.line_count_pred.value,
                }
            )

    return rows


def write_ocr_eval_csv(rows: list[dict[str, str]], output_csv_path: Path) -> None:
    """Write OCR evaluation rows to CSV with expected metric-cli columns."""

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=["gt_text", "pred_text", "line_type"])
        writer.writeheader()
        writer.writerows(rows)
