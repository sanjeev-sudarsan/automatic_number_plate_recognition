# 📏 Evaluation

Score trained detectors and the OCR model, then roll both up into one summary artifact. Model *training* lives in [../train/README.md](../train/README.md) — this page assumes you already have trained artifacts to score.

Generated evaluation artifacts are written under `artifacts/eval/`.

## 📦 What's Implemented

| Component | File |
|---|---|
| OCR inference CLI (generate predictions from a trained model) | `cli/run_ocr.py` |
| OCR eval-input preparation CLI (for externally-generated predictions) | `cli/prepare_ocr_eval_data.py` |
| OCR eval-input helpers | `eval/ocr_eval_input.py` |
| OCR metric primitives | `eval/ocr_metrics.py` |
| OCR evaluation CLI | `cli/eval_ocr.py` |
| Detector metric primitives | `eval/detector_metrics.py` |
| Detector evaluation CLI | `cli/eval_detectors.py` |
| Evaluation summary utility | `eval/evaluation_summary.py` |
| Evaluation summary CLI | `cli/eval_summary.py` |

## 🔤 OCR Evaluation

**Step 1 — generate predictions** from a model trained via `anpr-train-ocr` (see [../train/README.md](../train/README.md#-ocr-training-fast-plate-ocr)):

```bash
anpr-run-ocr --model-path training_runs/ocr/fast_plate_ocr_model.json \
	--prepared-dataset-dir training_runs/ocr/prepared_dataset \
	--output-csv artifacts/eval/ocr_predictions.csv
```

Options: `--split {train,validation}` (default `validation`), `--device` (default `auto`). The CLI reads `val_annotations.csv` or `train_annotations.csv` and the already-cropped images from `--prepared-dataset-dir`; it does not reparse or recrop the source dataset. Which samples are included is determined when the prepared dataset is created during training. Since prepared annotations do not store plate layout, `line_type` is inferred from the crop's width/height ratio using the 2.2 threshold.

This writes the CSV required by evaluation, with columns `gt_text`, `pred_text`, `line_type`.

**Alternative — predictions from outside this repo:** `anpr-prepare-ocr-eval` builds the same evaluation CSV by joining ground-truth OCR labels from `plate_detection_ocr` parsing with your own prediction CSV:

```bash
anpr-prepare-ocr-eval --predictions-csv artifacts/eval/ocr_predictions_raw.csv --output-csv artifacts/eval/ocr_predictions.csv
```

Options: `--pred-path-col` (default `file_path`), `--pred-text-col` (default `pred_text`), `--missing-prediction` (`empty` or `skip`, default `empty`), `--data-root`.

Expected input schema for `anpr-eval-ocr` (`gt_text`, `pred_text`, `line_type` where `line_type` is e.g. `1-line`/`2-line`):

```csv
gt_text,pred_text,line_type
KA01AB1234,KA01AB1234,1-line
MH12CD5678,MH12CD567B,1-line
DL5SAA0001,DL5SAA0001,2-line
```

**Step 2 — score it:**

```bash
anpr-eval-ocr --input-csv artifacts/eval/ocr_predictions.csv --output-json artifacts/eval/ocr_metrics_summary.json
```

Outputs: exact-match accuracy, character error rate (CER), off-by-1/off-by-2 edit-distance rates, and per-line-type breakdowns.

## 🚘 Detector Evaluation

Expects Ultralytics run directories already produced by `anpr-train-detectors` under `training_runs/`:

- `vehicle_detector/results.csv`
- `plate_detector/results.csv`

```bash
anpr-eval-detectors --project-dir training_runs --output-json artifacts/eval/detector_metrics_summary.json
```

Optional `--detector {vehicle,plate,both}` (default `both`) restricts which run(s) are summarized.

> ℹ️ This CLI summarizes metrics Ultralytics already computed during training (from `results.csv`) — it does not recompute detection metrics from raw predictions/labels. It selects the epoch with the highest mAP50-95 (Ultralytics detector fitness) and reports that epoch's precision/recall, mAP50/mAP50-95, and val losses (`box`, `cls`, `dfl`). It also reports `best_epoch` and `epochs_completed`.

## 🧮 Consolidated Summary

Combine detector + OCR summaries into one artifact:

```bash
anpr-eval-summary --detector-json artifacts/eval/detector_metrics_summary.json --ocr-json artifacts/eval/ocr_metrics_summary.json --output-json artifacts/eval/evaluation_summary.json
```

Output includes the raw detector payload, the raw OCR payload, and a compact `highlights` section for quick reporting.

## 🔗 Related Docs

| Doc | Purpose |
|---|---|
| [../README.md](../README.md) | Project overview |
| [../data/README.md](../data/README.md) | Dataset config, parsers, YOLO export |
| [../eda/README.md](../eda/README.md) | EDA workflow |
| [../train/README.md](../train/README.md) | Training workflow |
| [../models/README.md](../models/README.md) | Model artifacts |
| [../reports/technical_report.md](../reports/technical_report.md) | Technical report |
