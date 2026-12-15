import json
from pathlib import Path

from cli.eval_detectors import main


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


def test_eval_detectors_cli_writes_expected_summary(tmp_path: Path):
    # Arrange
    project_dir = tmp_path / "training_runs"
    vehicle_dir = project_dir / "vehicle_detector"
    plate_dir = project_dir / "plate_detector"
    vehicle_dir.mkdir(parents=True)
    plate_dir.mkdir(parents=True)

    _write_results_csv(vehicle_dir / "results.csv")
    _write_results_csv(plate_dir / "results.csv")

    output_json = tmp_path / "detector_metrics_summary.json"

    # Act
    exit_code = main(
        [
            "--project-dir",
            str(project_dir),
            "--detector",
            "both",
            "--output-json",
            str(output_json),
        ]
    )

    # Assert
    assert exit_code == 0
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert set(payload["detectors"].keys()) == {"vehicle", "plate"}
    assert payload["detectors"]["vehicle"]["metrics/mAP50(B)"] == 0.6
    assert payload["detectors"]["vehicle"]["best_epoch"] == 2
    assert payload["detectors"]["plate"]["epochs_completed"] == 3
