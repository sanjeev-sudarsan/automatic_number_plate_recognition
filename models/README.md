# Models (Phase 2)

This directory stores model artifacts and run outputs for Phase 2.

## Expected artifacts

- Detector runs and checkpoints from `anpr-train-detectors`:
	- `models/training_runs/vehicle_detector/*`
	- `models/training_runs/plate_detector/*`
- OCR backend artifact from `anpr-train-ocr`:
	- `models/ocr/fast_plate_ocr_model.json`

## Orin NX readiness rationale (MVP)

Phase 2 baseline uses lightweight YOLO detector variants (`yolov8n.pt` defaults)
to justify feasibility on NVIDIA Orin NX under constrained memory/latency budgets.
Quantization is out-of-scope for this MVP; optimization/benchmarking details are
tracked as next-step work after baseline convergence and error profiling.

For OCR, the baseline uses fast-plate-ocr (`LicensePlateRecognizer`) with a
pretrained global-plates model selected in config and persisted as a lightweight
model-spec artifact for reproducible inference runs.
