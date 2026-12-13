# 🏋️ Training

Two independent trainable components: YOLO detectors (vehicle + plate) and a fine-tuned fast-plate-ocr model. Both read from a YAML config file so a run is fully reproducible from one command.

## 📦 What's Implemented

| Component | File |
|---|---|
| Detector training config loading/validation | `train/detector_training_config.py` |
| Detector training CLI (Ultralytics YOLO) | `cli/train_detectors.py` |
| OCR sample/dataset prep utilities (crop extraction, train/val split) | `train/ocr_training.py` |
| OCR training config loading/validation | `train/ocr_training_config.py` |
| OCR training CLI (fast-plate-ocr) | `cli/train_ocr.py` |

> ⏱️ Both detector and OCR training are full model-training runs — expect this to take a while (minutes to hours depending on epochs, dataset size, and whether you have a GPU).

## 🚘 Detector Training (YOLO)

1. Prepare YOLO datasets from the parsed local datasets (this step lives in the data module — see [../data/README.md](../data/README.md#-yolo-export)):

```bash
anpr-prepare-data --output-dir training_data
```

   Options: `--data-root` (override dataset root), `--val-ratio` (default `0.2`), `--seed` (default `42`).

2. Train detector(s) using [configs/detector_training.yaml](../configs/detector_training.yaml):

```bash
anpr-train-detectors --config configs/detector_training.yaml
```

   | Config field | Meaning |
   |---|---|
   | `detector` | which detector(s) to train: `vehicle`, `plate`, or `both` |
   | `prepared_datasets_dir` | output of `anpr-prepare-data` |
   | `project_dir` | where Ultralytics run artifacts are written |
   | `epochs`, `imgsz`, `batch`, `device` | standard YOLO training hyperparameters |
   | `vehicle_model`, `plate_model` | starting weights per detector (base checkpoint or a prior run's `last.pt` to resume) |

   CLI overrides (take precedence over the config file):

```bash
anpr-train-detectors --config configs/detector_training.yaml --detector plate
anpr-train-detectors --config configs/detector_training.yaml --detector both --prepared-datasets-dir training_data --project_dir training_runs
```

   Training always resumes/continues from the configured `vehicle_model`/`plate_model` checkpoint and requires a prepared dataset YAML to already exist (produced by step 1) — it will fail fast with a clear error if that YAML is missing.

## 🔤 OCR Training (fast-plate-ocr)

Fine-tunes a [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) backend on parsed plate crops, using [configs/ocr_training.yaml](../configs/ocr_training.yaml):

```bash
anpr-train-ocr --config configs/ocr_training.yaml
```

Overrides: `--data-root`, `--model-output`, `--training-output-dir`.

Notes:

- Requires the `fast-plate-ocr` CLI/package with training extras: `pip install 'fast-plate-ocr[train]'`.
- Base model config/weights (`model_config_url`, `plate_config_url`, `weights_url` in the config) are auto-downloaded on first run if not already present locally.
- Key hyperparameters live in the config: `val_split`, `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `label_smoothing`, `device` (`cpu`/`cuda`).
- On completion, a lightweight model-spec JSON is written to `model_output_path` (default `training_runs/ocr/fast_plate_ocr_model.json`) — this is the artifact consumed by `anpr-run-ocr` during evaluation (see [../eval/README.md](../eval/README.md)).

## 📤 Outputs

| Path | Contents |
|---|---|
| `training_data/vehicle_detection/`, `training_data/plate_detection/` | `images/train\|val`, `labels/train\|val`, dataset YAML files, export summary JSON |
| `training_runs/vehicle_detector/`, `training_runs/plate_detector/` | Ultralytics training run artifacts/checkpoints (incl. `results.csv`, `weights/last.pt`) |
| `training_runs/ocr/trained_models/` | fast-plate-ocr training run checkpoints |
| `training_runs/ocr/fast_plate_ocr_model.json` | Portable OCR model-spec artifact used for inference/evaluation |

## 🔗 Related Docs

| Doc | Purpose |
|---|---|
| [../README.md](../README.md) | Project overview |
| [../data/README.md](../data/README.md) | Dataset config, parsers, YOLO export |
| [../eda/README.md](../eda/README.md) | EDA workflow |
| [../eval/README.md](../eval/README.md) | Evaluation workflow |
| [../models/README.md](../models/README.md) | Model artifacts |
| [../reports/technical_report.md](../reports/technical_report.md) | Technical report |
