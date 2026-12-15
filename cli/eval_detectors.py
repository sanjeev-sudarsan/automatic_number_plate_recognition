"""Summarize detector runs using the best-fitness epoch in Ultralytics results.

This CLI does not compute detection metrics from raw predictions/labels.
It selects the epoch with the highest mAP50-95 from each run's ``results.csv``,
then writes those metrics to a consolidated JSON summary.

Usage:
    anpr-eval-detectors --project-dir training_runs
"""

import argparse
import json
import logging
from pathlib import Path

from eval.detector_metrics import summarize_detector_runs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for detector-run metric summarization."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", default="training_runs")
    parser.add_argument("--detector", choices=["vehicle", "plate", "both"], default="both")
    parser.add_argument("--output-json", default="artifacts/eval/detector_metrics_summary.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write detector metric summary JSON for selected detector run(s)."""

    args = _parse_args(argv)
    project_dir = Path(args.project_dir)
    detector_names = ["vehicle", "plate"] if args.detector == "both" else [args.detector]

    _logger.info(
        f"Summarizing detector runs under {project_dir} for detectors={','.join(detector_names)}"
    )
    summary = summarize_detector_runs(project_dir, detector_names)

    payload = {
        "project_dir": str(project_dir.resolve()),
        "detectors": summary,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _logger.info(f"Detector metric summary written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
