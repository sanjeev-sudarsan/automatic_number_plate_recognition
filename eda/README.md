# 🔎 EDA Workflow

Turn two messy real-world datasets — highway vehicle detections and license-plate crops — into one clear, shareable report.

## � Already Have the Report?

If you just want to view the final output, skip everything below and open the `reports/` folder directly:

- [../reports/eda_report.html](../reports/eda_report.html) — human-readable report
- [../reports/eda_summary.json](../reports/eda_summary.json) — machine-readable summary
- [../reports/figures/](../reports/figures/) — chart assets

> ⏱️ **Heads up on timing:** downloading the datasets, parsing annotations, and running the full anomaly scan end-to-end can take **a couple of hours**, depending on your connection and machine. If you just need results, use the links above instead of re-running the pipeline.

## �🗂️ Datasets in Scope

| Dataset | Folder | Covers |
|---|---|---|
| UVH-26 (vehicle detection) | `UVH-26-data/UVH-26-Val` | Vehicle boxes, categories, MV/ST rater agreement |
| plate_detection_ocr | `plate_detection_ocr` | Plate boxes, OCR text, 1-line vs 2-line heuristic |

Generated outputs:

- `reports/eda_report.html` — human-readable report
- `reports/eda_summary.json` — machine-readable summary
- `reports/figures/*.png` — chart assets

## 📊 What You Get

### 🖥️ HTML report (`reports/eda_report.html`)

| Section | Highlights |
|---|---|
| Vehicle summary | image/annotation counts, vehicles-per-image stats, MV/ST agreement |
| Vehicle visuals | category distribution, vehicles-per-image histogram, bbox aspect-ratio histogram, sample grid |
| Vehicle anomalies | duplicate groups, corrupt images, degenerate boxes (+ sample rows) |
| Plate/OCR summary | image/annotation counts, orphaned annotations, format-invalid rate |
| Plate/OCR visuals | source-subset distribution, 1-line vs 2-line charts, text-length distribution, state/UT codes, confusable characters, clean/challenging sample grids |
| Plate/OCR anomalies | duplicate groups, corrupt images, degenerate boxes, repeated plate-text callouts |

### 🧾 JSON summary (`reports/eda_summary.json`)

| Key | Contains |
|---|---|
| `vehicle` | aggregated vehicle EDA metrics |
| `vehicle_anomalies` | duplicate/corrupt/degenerate summaries for vehicle data |
| `plate` | aggregated plate/OCR EDA metrics |
| `plate_anomalies` | duplicate/corrupt/degenerate summaries for plate/OCR data |
| `two_line_aspect_ratio_max` | heuristic threshold for 2-line plate classification |

Notable nested fields: `category_counts`, `mv_st_annotation_agreement`, `format_validity`, `text_length_distribution`, `state_code_distribution`, `largest_duplicate_groups`, `corrupt_image_samples`, `degenerate_box_samples`.

## ⚙️ Setup

From repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-eda.txt
pip install -e .
```

## 📥 Required: Download the Datasets First

EDA assumes datasets already exist under a data root. Install the downloader dependencies and fetch them before running anything else:

```bash
pip install -r requirements-download.txt
python download_datasets.py --data-root /path/to/anpr
```

Common variations:

```bash
python download_datasets.py --data-root /path/to/anpr --skip-plate     # UVH-26 only
python download_datasets.py --data-root /path/to/anpr --skip-uvh26     # plate dataset only
python download_datasets.py --data-root /path/to/anpr --force          # overwrite existing targets
python download_datasets.py --data-root /path/to/anpr --keep-downloads # keep temp staging files
```

> 💡 Plate download may prompt for Kaggle credentials if not already configured, and temporary `.downloads` staging is cleaned up automatically after a successful run (use `--keep-downloads` to retain it).
> ⏱️ Downloading both datasets can itself take a while depending on connection speed — budget time accordingly before the EDA scan even starts.

Dataset path resolution order:

1. `--data-root` CLI flag
2. `ANPR_DATA_ROOT` environment variable
3. `configs/dataset_paths.yaml` defaults

## 🐳 Run via Docker (Recommended)

Docker is the primary, out-of-the-box way to reproduce the EDA pipeline — no local Python environment required. A ready-to-use image is published on Docker Hub: [sanjeev519/anpr-eda](https://hub.docker.com/r/sanjeev519/anpr-eda).

Pull it:

```bash
docker pull sanjeev519/anpr-eda:amd64-latest
```

Run with mounted dataset + reports:

```bash
docker run --rm \
  -v /absolute/path/to/anpr:/data:ro \
  -v "$(pwd)/reports:/reports" \
  sanjeev519/anpr-eda:amd64-latest
```

Pass extra flags the same way:

```bash
docker run --rm \
  -v /absolute/path/to/anpr:/data:ro \
  -v "$(pwd)/reports:/reports" \
  sanjeev519/anpr-eda:amd64-latest --skip-image-anomaly-scan
```

> 📁 Once the container exits, the generated `eda_report.html`, `eda_summary.json`, and `figures/` land in the `reports/` folder you mounted to `/reports` — open them directly on your host, no need to exec into the container. The `reports/` folder is output-only: it's where results are written, not where input datasets live.

## ▶️ Run Locally (Alternative)

```bash
anpr-eda --dataset all
```

Run just one dataset:

```bash
anpr-eda --dataset vehicle
anpr-eda --dataset plate
```

Skip the (slower) duplicate/corrupt image scan — box-level anomaly checks still run:

```bash
anpr-eda --dataset all --skip-image-anomaly-scan
```

Custom output location:

```bash
anpr-eda --dataset all --output-dir /path/to/reports
```

For every flag and option, check:

```bash
anpr-eda --help
```

...or the docstring/argument parser directly in `cli/run_eda.py`.

## 🗃️ Expected Dataset Layout

```
<data-root>/
├── UVH-26-data/
│   └── UVH-26-Val/
│       ├── data/000
│       ├── data/001
│       ├── UVH-26-MV-Val.json
│       └── UVH-26-ST-Val.json
└── plate_detection_ocr/
```

## 🔗 Related Docs

| Doc | Purpose |
|---|---|
| [../README.md](../README.md) | Project overview |
| [../data/README.md](../data/README.md) | Dataset config, parsers, YOLO export |
| [../train/README.md](../train/README.md) | Training workflow |
| [../eval/README.md](../eval/README.md) | Evaluation workflow |
| [../reports/technical_report.md](../reports/technical_report.md) | Full technical report |
