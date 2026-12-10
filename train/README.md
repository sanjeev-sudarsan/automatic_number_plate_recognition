# Training (Phase 2)

This directory contains Phase 2 training utilities for ANPR baselines.

## Implemented in MVP

- YOLO dataset export from normalized local parsers:
	- `train/yolo_export.py`
- Detector training CLI (Ultralytics YOLO):
	- `cli/train_detectors.py`

## Workflow

1. Prepare YOLO datasets:

```bash
anpr-prepare-data --output-dir training_data
```

2. Train detectors (vehicle + plate) using config (consumes existing prepared data):

```bash
anpr-train-detectors --config configs/detector_training.yaml
```

3. Optional dataset-only training run:

```bash
anpr-train-detectors --config configs/detector_training.yaml --detector vehicle
```

## Outputs

- `training_data/vehicle_detection/` and `training_data/plate_detection/`
	- `images/train|val`, `labels/train|val`
	- dataset YAML files for YOLO training
	- export summary JSON
- `models/training_runs/`
	- Ultralytics training run artifacts/checkpoints
