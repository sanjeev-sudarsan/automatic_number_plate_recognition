# Evaluation (Phase 2)

This directory contains Phase 2 metric utilities and evaluation entrypoints.

Generated evaluation artifacts are written under `artifacts/eval/`.

## Implemented in MVP

- OCR metric primitives:
	- `eval/ocr_metrics.py`
- OCR eval-input helpers:
	- `eval/ocr_eval_input.py`
- OCR evaluation CLI:
	- `cli/eval_ocr.py`
- OCR eval-input preparation CLI:
	- `cli/prepare_ocr_eval_data.py`
- Detector metric primitives:
	- `eval/detector_metrics.py`
- Detector evaluation CLI:
	- `cli/eval_detectors.py`
- Evaluation summary utility:
	- `eval/evaluation_summary.py`
- Evaluation summary CLI:
	- `cli/eval_summary.py`

## OCR Evaluation Input

OCR-side workflow now prepares and runs a fast-plate-ocr recognizer:

```bash
anpr-train-ocr --config configs/ocr_training.yaml
anpr-run-ocr --model-path models/ocr/fast_plate_ocr_model.json --output-csv artifacts/eval/ocr_predictions.csv
```

`anpr-run-ocr` already writes the required CSV with columns:

- `gt_text`
- `pred_text`
- `line_type`

If you are evaluating predictions produced outside this repo,
`anpr-prepare-ocr-eval` builds the required evaluation CSV by joining:

- ground-truth OCR labels from `plate_detection_ocr` parsing
- your model prediction CSV (default columns: `file_path`, `pred_text`)

Run (external-predictions path):

```bash
anpr-prepare-ocr-eval --predictions-csv artifacts/eval/ocr_predictions_raw.csv --output-csv artifacts/eval/ocr_predictions.csv
```

`anpr-eval-ocr` expects a CSV with columns:

- `gt_text`
- `pred_text`
- `line_type` (e.g. `1-line`, `2-line`)

Example:

```csv
gt_text,pred_text,line_type
KA01AB1234,KA01AB1234,1-line
MH12CD5678,MH12CD567B,1-line
DL5SAA0001,DL5SAA0001,2-line
```

Run:

```bash
anpr-eval-ocr --input-csv artifacts/eval/ocr_predictions.csv --output-json artifacts/eval/ocr_metrics_summary.json
```

Outputs include:

- exact-match accuracy
- character error rate (CER)
- off-by-1 / off-by-2 edit-distance rates
- per-line-type metric breakdowns

## Detector Evaluation Input

`anpr-eval-detectors` expects Ultralytics run directories under `models/training_runs/`:

- `vehicle_detector/results.csv`
- `plate_detector/results.csv`

Run:

```bash
anpr-eval-detectors --project-dir models/training_runs --output-json artifacts/eval/detector_metrics_summary.json
```

Outputs include last-epoch values for:

- precision / recall
- mAP50 / mAP50-95
- val losses (`box`, `cls`, `dfl`)

## Consolidated Evaluation Summary

`anpr-eval-summary` combines detector and OCR summaries into one artifact.

Run:

```bash
anpr-eval-summary --detector-json artifacts/eval/detector_metrics_summary.json --ocr-json artifacts/eval/ocr_metrics_summary.json --output-json artifacts/eval/evaluation_summary.json
```

Output includes:

- raw detector summary payload
- raw OCR summary payload
- a compact `highlights` section for quick reporting
