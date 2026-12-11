"""Utilities for summarizing detector training run metrics.

These helpers do not recompute detector metrics from predictions/ground truth.
They read metrics that Ultralytics already computes during training and stores
in each run's ``results.csv`` file, then aggregate the final-row values.
"""

import csv
from pathlib import Path


def _to_float_or_none(value: str | None) -> float | None:
    """Convert a CSV value to float, returning ``None`` for empty/non-numeric values."""

    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def _read_last_results_row(results_csv_path: Path) -> dict[str, str]:
    """Return the last non-empty row from a Ultralytics ``results.csv`` file."""

    with results_csv_path.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        rows = [row for row in reader if any((value or "").strip() for value in row.values())]

    if not rows:
        raise ValueError(f"No metric rows found in {results_csv_path}")
    return rows[-1]


def summarize_detector_run(run_dir: Path) -> dict[str, float | int | str | None]:
    """Summarize key metrics from one detector run directory.

    Metrics are read from the run's existing Ultralytics ``results.csv`` and
    are not recalculated by this function.
    """

    results_csv_path = run_dir / "results.csv"
    if not results_csv_path.is_file():
        raise FileNotFoundError(f"Ultralytics results.csv not found at {results_csv_path}")

    final_row = _read_last_results_row(results_csv_path)
    epochs_completed = int(_to_float_or_none(final_row.get("epoch")) or 0) + 1

    metric_fields = [
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
    ]
    metrics = {field: _to_float_or_none(final_row.get(field)) for field in metric_fields}

    return {
        "run_dir": str(run_dir.resolve()),
        "results_csv": str(results_csv_path.resolve()),
        "epochs_completed": epochs_completed,
        **metrics,
    }


def summarize_detector_runs(
    project_dir: Path,
    detector_names: list[str],
) -> dict[str, dict[str, float | int | str | None]]:
    """Summarize metrics for multiple detector runs under one project directory."""

    run_names = {
        "vehicle": "vehicle_detector",
        "plate": "plate_detector",
    }
    summary: dict[str, dict[str, float | int | str | None]] = {}
    for detector_name in detector_names:
        run_dir = project_dir / run_names[detector_name]
        summary[detector_name] = summarize_detector_run(run_dir)
    return summary
