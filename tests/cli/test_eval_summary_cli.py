import json
from pathlib import Path

from cli.eval_summary import main


def test_eval_summary_cli_writes_combined_summary(tmp_path: Path):
    # Arrange
    detector_json = tmp_path / "detector_metrics_summary.json"
    detector_json.write_text(
        json.dumps(
            {
                "detectors": {
                    "plate": {
                        "metrics/mAP50(B)": 0.48,
                        "metrics/mAP50-95(B)": 0.27,
                        "metrics/precision(B)": 0.58,
                        "metrics/recall(B)": 0.52,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    ocr_json = tmp_path / "ocr_metrics_summary.json"
    ocr_json.write_text(
        json.dumps(
            {
                "overall": {
                    "exact_match_accuracy": 0.77,
                    "cer": 0.11,
                }
            }
        ),
        encoding="utf-8",
    )

    output_json = tmp_path / "evaluation_summary.json"

    # Act
    exit_code = main(
        [
            "--detector-json",
            str(detector_json),
            "--ocr-json",
            str(ocr_json),
            "--output-json",
            str(output_json),
        ]
    )

    # Assert
    assert exit_code == 0
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["highlights"]["detectors"]["plate"]["mAP50"] == 0.48
    assert payload["highlights"]["ocr"]["cer"] == 0.11
