import json
from pathlib import Path

from eval.evaluation_summary import build_evaluation_summary


def test_build_evaluation_summary_merges_detector_and_ocr(tmp_path: Path):
    # Arrange
    detector_json = tmp_path / "detector.json"
    detector_json.write_text(
        json.dumps(
            {
                "detectors": {
                    "vehicle": {
                        "metrics/mAP50(B)": 0.62,
                        "metrics/mAP50-95(B)": 0.41,
                        "metrics/precision(B)": 0.74,
                        "metrics/recall(B)": 0.70,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    ocr_json = tmp_path / "ocr.json"
    ocr_json.write_text(
        json.dumps(
            {
                "overall": {
                    "exact_match_accuracy": 0.81,
                    "cer": 0.09,
                }
            }
        ),
        encoding="utf-8",
    )

    # Act
    summary = build_evaluation_summary(
        detector_summary_path=detector_json,
        ocr_summary_path=ocr_json,
    )

    # Assert
    assert "detector_metrics" in summary
    assert "ocr_metrics" in summary
    assert summary["highlights"]["detectors"]["vehicle"]["mAP50"] == 0.62
    assert summary["highlights"]["ocr"]["exact_match_accuracy"] == 0.81
