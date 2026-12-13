# 🗃️ Data

Shared foundation used by every other stage (EDA, training, evaluation): dataset path resolution, typed record schemas, format-specific parsers, YOLO export, and optional FiftyOne dataset construction.

## 📦 What's Here

| File | Purpose |
|---|---|
| `data/config.py` | Resolves `configs/dataset_paths.yaml` + `ANPR_DATA_ROOT` into an absolute, typed `DatasetConfig` |
| `data/schemas.py` | Normalized dataclasses (`VehicleImageRecord`, `PlateImageRecord`, `BoundingBox`, `LineCount`, ...) shared by parsers, EDA, and export code |
| `data/parsers/uvh26_coco.py` | Parses the UVH-26 vehicle-detection dataset (COCO JSON) into `VehicleImageRecord`s |
| `data/parsers/anpr_voc.py` | Parses the `plate_detection_ocr` dataset (Pascal VOC XML) into `PlateImageRecord`s |
| `data/parsers/plate_heuristics.py` | Pure heuristics: 1-line/2-line classification, plate-format validation, confusable-character detection |
| `data/yolo_export.py` | Converts parsed records into YOLO-ready image/label directory structures with deterministic train/val splits |
| `data/fiftyone_datasets.py` | Builds/loads FiftyOne datasets from parsed records (optional, for interactive browsing) |

## ⚙️ Dataset Configuration

Everything is driven by [configs/dataset_paths.yaml](../configs/dataset_paths.yaml), resolved via `load_dataset_config()`:

- `root` — top-level dataset directory, overridable via `data_root_override` argument, then `ANPR_DATA_ROOT` env var, then the YAML's `root` value.
- `uvh26.*` — subdirectory, sharded image folders, and majority-vote/single-rater annotation file names for the UVH-26 vehicle dataset.
- `plate_detection_ocr.*` — subdirectory and the three provenance sub-folders (`olx`, `google`, `video`) that make up the plate/OCR dataset.
- `heuristics.two_line_aspect_ratio_max` — bbox width/height threshold used to heuristically classify a plate as 1-line vs 2-line.

The config file itself is located via (in order): explicit `config_path` argument → `ANPR_CONFIG_PATH` env var → package-relative path → CWD-relative path (this is what makes the same code work both in a local checkout and inside the Docker image).

## 🧩 Parsers

Both parsers return normalized records independent of their raw file format, so EDA/export/eval code never has to know about COCO JSON vs Pascal VOC XML:

- `parse_uvh26_dataset(config)` → `list[VehicleImageRecord]`, joining the MV and ST annotation files by `file_name` (each file uses independent `image_id` numbering).
- `parse_plate_detection_ocr_dataset(config)` → result with `.records: list[PlateImageRecord]`, pairing each XML's `<filename>` tag with its image, flagging any that don't resolve as "orphaned" (reported later as a dataset anomaly, not silently dropped).

`plate_heuristics.py` is intentionally dependency-free so it's independently unit-testable:

- `classify_line_count(bbox, aspect_ratio_max)` — 1-line vs 2-line heuristic based on bbox aspect ratio.
- `is_valid_plate_format(text)` — permissive regex check against standard Indian plate formats.
- `confusable_char_flags(text)` — flags OCR-ambiguous character groups (e.g. `0/O/D/Q`, `8/B`, `1/I/L`).

## 📤 YOLO Export

`export_local_training_datasets(config, output_dir=..., val_ratio=0.2, seed=42)` parses both datasets and writes YOLO-ready directories (used internally by `anpr-prepare-data`, see [../train/README.md](../train/README.md)):

- Deterministic, hash-based train/val split (same `seed` always yields the same split, independent of file iteration order).
- Images are hard-linked into place when possible (falls back to copy across filesystems) — fast and storage-light.
- Writes `dataset_vehicle.yaml` / `dataset_plate.yaml` plus an `export_summary.json` per dataset.

## 🧪 Optional: FiftyOne Datasets

For interactively browsing samples/annotations rather than just reading the EDA report:

```bash
python -m cli.build_fiftyone_datasets --dataset all
python scripts/launch_fiftyone_session.py --dataset_name anpr-vehicle-detection
```

- `anpr-vehicle-detection` — UVH-26 samples with `ground_truth` (majority-vote) and `ground_truth_st` (single-rater) label fields, for visually inspecting annotator disagreement.
- `anpr-plate-ocr` — plate/OCR samples with `ground_truth` detections carrying dynamic attributes (`plate_text`, `line_count_pred`, `is_valid_format`, `bbox_aspect_ratio`, `text_length`, `source_subset`).

`build_or_load()` is idempotent — re-running against an already-populated FiftyOne database reuses the existing dataset unless `--overwrite` is passed.

## 🔗 Related Docs

| Doc | Purpose |
|---|---|
| [../README.md](../README.md) | Project overview |
| [../eda/README.md](../eda/README.md) | EDA workflow |
| [../train/README.md](../train/README.md) | Training workflow |
| [../eval/README.md](../eval/README.md) | Evaluation workflow |
| [../reports/technical_report.md](../reports/technical_report.md) | Technical report |
