"""OCR data utilities shared by training and inference CLIs."""

import csv
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from data.schemas import BoundingBox, PlateImageRecord


@dataclass(frozen=True)
class OCRSample:
    """One OCR training/inference sample extracted from an annotated plate."""

    file_path: str
    plate_text: str
    bbox: BoundingBox
    line_type: str


@dataclass(frozen=True)
class OCRPreparedDataset:
    """Prepared dataset paths for fast-plate-ocr training."""

    dataset_dir: Path
    train_csv_path: Path
    val_csv_path: Path
    train_samples: int
    val_samples: int


def build_ocr_samples(
    records: Iterable[PlateImageRecord],
    *,
    only_valid_format: bool,
) -> list[OCRSample]:
    """Flatten parsed OCR records into per-annotation OCR samples."""

    samples: list[OCRSample] = []
    for record in records:
        for annotation in record.annotations:
            if only_valid_format and not annotation.is_valid_format:
                continue
            samples.append(
                OCRSample(
                    file_path=record.file_path,
                    plate_text=annotation.plate_text,
                    bbox=annotation.bbox,
                    line_type=annotation.line_count_pred.value,
                )
            )
    return samples


def _crop_plate(image_path: Path, bbox: BoundingBox) -> Image.Image:
    """Crop a plate region from an image while clamping coordinates to bounds."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    xmin = max(0, min(width - 1, int(round(bbox.x))))
    ymin = max(0, min(height - 1, int(round(bbox.y))))
    xmax = max(xmin + 1, min(width, int(round(bbox.x + bbox.width))))
    ymax = max(ymin + 1, min(height, int(round(bbox.y + bbox.height))))
    return image.crop((xmin, ymin, xmax, ymax))


def sample_to_rgb_array(sample: OCRSample) -> np.ndarray:
    """Prepare one OCR sample as RGB NumPy array for fast-plate-ocr inference."""

    crop = _crop_plate(Path(sample.file_path), sample.bbox)
    return np.asarray(crop, dtype=np.uint8)


def split_ocr_samples(
    samples: list[OCRSample],
    *,
    val_split: float,
    split_seed: int,
) -> tuple[list[OCRSample], list[OCRSample]]:
    """Split OCR samples into train/validation partitions."""

    if not samples:
        raise ValueError("No OCR samples available for fine-tuning")
    if val_split <= 0 or val_split >= 1:
        raise ValueError(f"val_split must be between 0 and 1 (exclusive); got {val_split}")

    shuffled = list(samples)
    random.Random(split_seed).shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_split)))
    val_count = min(val_count, len(shuffled) - 1)
    train_count = len(shuffled) - val_count
    if train_count <= 0:
        raise ValueError("Training split is empty after partitioning")

    return shuffled[:train_count], shuffled[train_count:]


def _safe_plate_stem(plate_text: str) -> str:
    """Convert plate text into a filesystem-safe filename stem."""
    cleaned = "".join(char if char.isalnum() else "_" for char in plate_text.strip().upper())
    return cleaned or "plate"


def _write_annotations_csv(csv_path: Path, rows: list[tuple[str, str]]) -> None:
    """Write fast-plate-ocr annotation CSV with relative image paths."""
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "plate_text"])
        writer.writerows(rows)


def export_fast_plate_ocr_dataset(
    samples: list[OCRSample],
    *,
    dataset_dir: Path,
    val_split: float,
    split_seed: int,
) -> OCRPreparedDataset:
    """Export plate crops + annotations CSVs in fast-plate-ocr expected format."""

    train_samples, val_samples = split_ocr_samples(
        samples,
        val_split=val_split,
        split_seed=split_seed,
    )

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    def export_partition(partition: list[OCRSample], image_dir: Path) -> list[tuple[str, str]]:
        """Export one split partition to JPEG crops and annotation rows."""
        annotation_rows: list[tuple[str, str]] = []
        for index, sample in enumerate(partition, start=1):
            crop = _crop_plate(Path(sample.file_path), sample.bbox)
            image_name = f"{index:06d}_{_safe_plate_stem(sample.plate_text)}.jpg"
            image_path = image_dir / image_name
            crop.save(image_path, format="JPEG")
            annotation_rows.append((str(image_path.relative_to(dataset_dir)), sample.plate_text))
        return annotation_rows

    train_rows = export_partition(train_samples, train_dir)
    val_rows = export_partition(val_samples, val_dir)

    train_csv_path = dataset_dir / "train_annotations.csv"
    val_csv_path = dataset_dir / "val_annotations.csv"
    _write_annotations_csv(train_csv_path, train_rows)
    _write_annotations_csv(val_csv_path, val_rows)

    return OCRPreparedDataset(
        dataset_dir=dataset_dir,
        train_csv_path=train_csv_path,
        val_csv_path=val_csv_path,
        train_samples=len(train_rows),
        val_samples=len(val_rows),
    )
