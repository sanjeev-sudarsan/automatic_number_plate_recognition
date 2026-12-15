from pathlib import Path

import pytest

from eval.detector_metrics import summarize_detector_run, summarize_detector_runs


def _write_results_csv(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss",
                "1,0.10,0.20,0.30,0.15,0.90,1.10,0.70",
                "2,0.40,0.50,0.60,0.35,0.70,0.90,0.50",
                "3,0.30,0.40,0.45,0.25,0.80,1.00,0.60",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_summarize_detector_run_uses_best_epoch_row(tmp_path: Path):
    # Arrange
    run_dir = tmp_path / "vehicle_detector"
    run_dir.mkdir(parents=True)
    _write_results_csv(run_dir / "results.csv")

    # Act
    summary = summarize_detector_run(run_dir)

    # Assert
    assert summary["epochs_completed"] == 3
    assert summary["best_epoch"] == 2
    assert summary["metrics/precision(B)"] == 0.4
    assert summary["metrics/recall(B)"] == 0.5
    assert summary["metrics/mAP50(B)"] == 0.6
    assert summary["metrics/mAP50-95(B)"] == 0.35


def test_summarize_detector_runs_handles_vehicle_and_plate(tmp_path: Path):
    # Arrange
    vehicle_dir = tmp_path / "vehicle_detector"
    plate_dir = tmp_path / "plate_detector"
    vehicle_dir.mkdir(parents=True)
    plate_dir.mkdir(parents=True)
    _write_results_csv(vehicle_dir / "results.csv")
    _write_results_csv(plate_dir / "results.csv")

    # Act
    summary = summarize_detector_runs(tmp_path, ["vehicle", "plate"])

    # Assert
    assert set(summary.keys()) == {"vehicle", "plate"}
    assert summary["vehicle"]["epochs_completed"] == 3
    assert summary["plate"]["epochs_completed"] == 3


def test_summarize_detector_run_requires_results_csv(tmp_path: Path):
    # Arrange
    run_dir = tmp_path / "vehicle_detector"
    run_dir.mkdir(parents=True)

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="results.csv"):
        summarize_detector_run(run_dir)
