# 🧠 Models

Where model artifacts and run outputs live, plus a short note on why the baseline models were chosen.

## 📦 Expected Artifacts

| Produced by | Path |
|---|---|
| `anpr-train-detectors` | `training_runs/vehicle_detector/*`, `training_runs/plate_detector/*` |
| `anpr-train-ocr` | `training_runs/ocr/fast_plate_ocr_model.json` |

## 🚀 Orin NX Readiness Rationale (MVP)

The baseline uses lightweight YOLO detector variants (`yolov8n.pt` defaults) to stay feasible on NVIDIA Orin NX under constrained memory/latency budgets. Quantization is out of scope for this MVP — optimization/benchmarking is tracked as next-step work after baseline convergence and error profiling.

For OCR, the baseline uses fast-plate-ocr (`LicensePlateRecognizer`) with a pretrained global-plates model selected in config, persisted as a lightweight model-spec artifact for reproducible inference runs.

## 🔗 Related Docs

| Doc | Purpose |
|---|---|
| [../README.md](../README.md) | Project overview |
| [../data/README.md](../data/README.md) | Dataset config, parsers, YOLO export |
| [../eda/README.md](../eda/README.md) | EDA workflow |
| [../train/README.md](../train/README.md) | Training workflow |
| [../eval/README.md](../eval/README.md) | Evaluation workflow |
| [../reports/technical_report.md](../reports/technical_report.md) | Technical report |
