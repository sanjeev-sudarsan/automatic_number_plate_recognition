"""Helpers for building consolidated evaluation summaries."""

import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    """Read and parse a JSON file into a dictionary."""

    return json.loads(path.read_text(encoding="utf-8"))


def build_evaluation_summary(
    *,
    detector_summary_path: Path,
    ocr_summary_path: Path,
) -> dict[str, Any]:
    """Build a single payload that combines detector and OCR evaluation summaries."""

    detector_summary = _read_json(detector_summary_path)
    ocr_summary = _read_json(ocr_summary_path)

    highlights = {
        "detectors": {
            detector_name: {
                "mAP50": detector_metrics.get("metrics/mAP50(B)"),
                "mAP50_95": detector_metrics.get("metrics/mAP50-95(B)"),
                "precision": detector_metrics.get("metrics/precision(B)"),
                "recall": detector_metrics.get("metrics/recall(B)"),
            }
            for detector_name, detector_metrics in detector_summary.get("detectors", {}).items()
        },
        "ocr": {
            "exact_match_accuracy": ocr_summary.get("overall", {}).get("exact_match_accuracy"),
            "cer": ocr_summary.get("overall", {}).get("cer"),
        },
    }

    return {
        "detector_metrics": detector_summary,
        "ocr_metrics": ocr_summary,
        "highlights": highlights,
    }
