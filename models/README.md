# Models (Phase 2)

This directory stores model artifacts and run outputs for Phase 2.

## Expected artifacts

- Detector runs and checkpoints from `anpr-train-detectors`:
	- `models/training_runs/vehicle_detector/*`
	- `models/training_runs/plate_detector/*`
- OCR checkpoint from `anpr-train-ocr`:
	- `models/ocr/crnn_ocr.pt`

## Orin NX readiness rationale (MVP)

Phase 2 baseline uses lightweight YOLO detector variants (`yolov8n.pt` defaults)
to justify feasibility on NVIDIA Orin NX under constrained memory/latency budgets.
Quantization is out-of-scope for this MVP; optimization/benchmarking details are
tracked as next-step work after baseline convergence and error profiling.

For OCR, the baseline uses a compact grayscale CRNN + CTC recognizer
(`models/ocr_model.py`) with default input size `32x128` and a small recurrent
head to keep memory/latency within an edge-friendly envelope before TensorRT/FP16
optimization passes.
