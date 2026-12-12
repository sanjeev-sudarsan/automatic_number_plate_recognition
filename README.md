# ANPR Assignment - Phase 1 (Dataset Sourcing & EDA)

This repository implements **Phase 1 / Task 1** of the Bosch ANPR assignment with a strong EDA focus using a static report pipeline, plus an optional separate **FiftyOne** workflow.

## Scope

- Vehicle detection dataset: `UVH-26-Val` (COCO) from `UVH-26-data`
- Plate localization + OCR dataset: `plate_detection_ocr` (Pascal VOC XML)
- EDA outputs:
  - `reports/eda_report.html` (primary deliverable)
  - `reports/eda_summary.json` (machine-readable summary)
  - `reports/figures/*.png` (chart assets)
- Optional interactive inspection via separate FiftyOne utilities (`scripts/build_fiftyone_datasets.py`, `cli/launch_fiftyone_session.py`)

## Project Structure

- `configs/dataset_paths.yaml`: dataset path config and heuristic threshold
- `data/`: config, schemas, parsers, and FiftyOne dataset builders
- `eda/`: EDA metrics, anomaly checks, plotting/report rendering
- `cli/run_eda.py`: EDA + report generation CLI (no FiftyOne dependency)
- `scripts/build_fiftyone_datasets.py`: FiftyOne dataset build/load
- `cli/launch_fiftyone_session.py`: launch FiftyOne App for an existing dataset
- `tests/`: pytest suite with synthetic fixtures
- `docker/`: Dockerfile for containerized execution

## Setup (Local)

From project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: install the project itself (editable) to use packaged CLI commands:

```bash
pip install -e .
```

Set data root (optional; defaults come from `configs/dataset_paths.yaml`):

```bash
export ANPR_DATA_ROOT=/home/ubuntu/datasets/anpr
```

## Run EDA Report Pipeline

Full pipeline (both datasets):

```bash
.venv/bin/python -m cli.run_eda --dataset all
```

Equivalent installed CLI command:

```bash
anpr-eda --dataset all
```

Fast report mode (also skips duplicate/corrupt image scanning, useful when runtime is constrained):

```bash
.venv/bin/python -m cli.run_eda --dataset all --skip-image-anomaly-scan
```

## Run FiftyOne Dataset Pipeline

Build/load both FiftyOne datasets:

```bash
.venv/bin/python scripts/build_fiftyone_datasets.py --dataset all
```

Rebuild from scratch:

```bash
.venv/bin/python scripts/build_fiftyone_datasets.py --dataset all --overwrite
```

Launch an existing FiftyOne dataset session directly by dataset name:

```bash
.venv/bin/python -m cli.launch_fiftyone_session --dataset_name anpr-vehicle-detection
```

Equivalent installed CLI command:

```bash
anpr-fiftyone-session --dataset_name anpr-vehicle-detection
```

## Training MVP (Baseline)

Prepare YOLO-compatible datasets from local parsed data:

```bash
anpr-prepare-data --output-dir training_data
```

Train baseline detectors (vehicle + plate) using config (without re-exporting data):

```bash
anpr-train-detectors --config configs/detector_training.yaml
```

Optional override example:

```bash
anpr-train-detectors --config configs/detector_training.yaml --detector vehicle
```

Prepare fast-plate-ocr backend artifact from config:

```bash
anpr-train-ocr --config configs/ocr_training.yaml
```

This verifies backend availability and writes model-spec artifact used by inference.

Run OCR inference from parsed plate crops and emit eval-ready predictions CSV:

```bash
anpr-run-ocr --model-path models/ocr/fast_plate_ocr_model.json --output-csv artifacts/eval/ocr_predictions.csv
```

Optional: if you have external OCR predictions, normalize to eval format via:

```bash
anpr-prepare-ocr-eval --predictions-csv artifacts/eval/ocr_predictions_raw.csv --output-csv artifacts/eval/ocr_predictions.csv
```

Then evaluate OCR predictions (`gt_text,pred_text,line_type`):

```bash
anpr-eval-ocr --input-csv artifacts/eval/ocr_predictions.csv --output-json artifacts/eval/ocr_metrics_summary.json
```

Summarize detector training metrics from Ultralytics run outputs:

```bash
anpr-eval-detectors --project-dir models/training_runs --output-json artifacts/eval/detector_metrics_summary.json
```

Build one consolidated evaluation summary JSON from detector + OCR outputs:

```bash
anpr-eval-summary --detector-json artifacts/eval/detector_metrics_summary.json --ocr-json artifacts/eval/ocr_metrics_summary.json --output-json artifacts/eval/evaluation_summary.json
```

## Docker

Build image:

```bash
docker build -f docker/Dockerfile -t anpr-phase1 .
```

Run container (mount dataset + reports):

```bash
docker run --rm \
  -v /absolute/path/to/anpr:/data:ro \
  -v "$(pwd)/reports:/workspace/reports" \
  anpr-phase1
```

## Tests

Run all unit tests:

```bash
.venv/bin/python -m pytest -q
```

## Pre-commit

Install and enable git pre-commit checks:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/pre-commit install
```

Run all hooks manually on the full repository:

```bash
.venv/bin/pre-commit run --all-files
```

## Notable EDA Behaviors Captured

- UVH-26 majority-vote (`MV`) vs single-rater (`ST`) agreement statistics via IoU matching
- Plate dataset orphaned-annotation reporting (XML without resolvable image)
- Heuristic `1-line` vs `2-line` plate classification from bbox aspect ratio
- Duplicate plate-text recurrence detection
- Cross-cutting anomaly checks: duplicate images, corrupt images, degenerate boxes

## Notes

- The `1-line/2-line` plate label is a heuristic (`two_line_aspect_ratio_max`) and not a ground-truth field in source annotations.
- Current scope intentionally uses `UVH-26-Val` only (not the full train split) to remain compute-feasible for assignment turnaround.
