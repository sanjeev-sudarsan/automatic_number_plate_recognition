# ANPR Pipeline 🚦

End-to-end tooling for Automatic Number Plate Recognition: download datasets, run exploratory data analysis, train detectors + OCR, and evaluate results — all as small, composable CLI commands.

## 🧭 How It Fits Together

```mermaid
flowchart LR
    A[📥 Download Datasets] --> B[🔎 EDA Report]
    B --> C[🧹 Prepare Training Data]
    C --> D[🏋️ Train Detectors + OCR]
    D --> E[📏 Evaluate]
    E --> F[📊 Summary Report]
```

## 📚 Documentation Map

| Workflow | Where to look |
|---|---|
| EDA (CLI, Docker, outputs) | [eda/README.md](eda/README.md) |
| Dataset config, parsers, YOLO export | [data/README.md](data/README.md) |
| Training | [train/README.md](train/README.md) |
| Evaluation | [eval/README.md](eval/README.md) |
| Model artifacts | [models/README.md](models/README.md) |
| Full technical write-up | [reports/technical_report.md](reports/technical_report.md) |

## 🛠️ Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install project dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Optional data root override (otherwise defaults from `configs/dataset_paths.yaml`):

```bash
export ANPR_DATA_ROOT=/path/to/anpr
```

## 📦 Dataset Download

Install downloader dependencies:

```bash
pip install -r requirements-download.txt
```

Download datasets to a target root:

```bash
python download_datasets.py --data-root /path/to/anpr
```

Common variations:

```bash
python download_datasets.py --data-root /path/to/anpr --skip-plate     # UVH-26 only
python download_datasets.py --data-root /path/to/anpr --skip-uvh26     # plate dataset only
python download_datasets.py --data-root /path/to/anpr --force          # overwrite existing targets
python download_datasets.py --data-root /path/to/anpr --keep-downloads # keep temp staging files
```

> 💡 **Good to know**
> - Plate download prompts for Kaggle credentials if none are configured, and can save them to `~/.kaggle/kaggle.json`.
> - Temporary files live under `.downloads` and are deleted automatically once a run succeeds (use `--keep-downloads` to keep them).

After download, point the pipeline to this root via `--data-root` or `ANPR_DATA_ROOT`.

## 📄 Technical Report

[reports/technical_report.md](reports/technical_report.md) is the full write-up of the project: read it for the complete picture beyond what the module READMEs cover individually. It includes:

- Scope/objective and the hardware used for training and evaluation
- Dataset sourcing, comparison, and preparation decisions (UVH-26 + `plate_detection_ocr`)
- Model pipeline details: detector (YOLOv8) and OCR (fast-plate-ocr), with training setup/hyperparameters
- Quantitative + qualitative evaluation: detector metrics, OCR metrics, training curves/confusion matrices, prediction examples
- Failure clustering and root-cause analysis (vehicle detector, plate detector, OCR)
- Edge deployment considerations for NVIDIA Orin NX 16GB
- Actionable next steps

## ➡️ Where to Go Next

Start with [eda/README.md](eda/README.md) — it's the first stage of the pipeline and the quickest way to see results.
