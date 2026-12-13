"""Dataset export helpers for YOLO training.

This module converts normalized parser outputs into YOLO-compatible directory
structures with deterministic train/val splits.
"""

# fmt: off

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml
from tqdm.auto import tqdm

from data.config import DatasetConfig
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from data.parsers.uvh26_coco import parse_uvh26_dataset
from data.schemas import PlateImageRecord, VehicleImageRecord

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class YoloExportResult:
    """Summary of one YOLO dataset export operation."""

    dataset_name: str
    output_dir: Path
    yaml_path: Path
    n_train_images: int
    n_val_images: int
    n_train_labels: int
    n_val_labels: int
    classes: tuple[str, ...]


@dataclass(frozen=True)
class _ExportStrategy[T]:
    """Dataset-specific callbacks required by the shared export loop."""

    get_file_path: Callable[[T, int], str | None]
    build_yolo_lines: Callable[[T], list[str]]
    get_split_key: Callable[[T, int, str], str]
    get_image_name: Callable[[T, int, str], str]
    missing_path_message: Callable[[T, int], str]
    empty_lines_message: Callable[[T], str]


def _ensure_dirs(base_dir: Path) -> None:
    """Create the standard YOLO image and label split directories."""

    for sub in (
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
    ):
        (base_dir / sub).mkdir(parents=True, exist_ok=True)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create a hard link for an image, or copy it when linking is unavailable."""

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        # Hard-link keeps export fast and storage-light on same filesystem.
        os.link(src, dst)
    except OSError:
        # Cross-device exports (or restricted filesystems) require a copy fallback.
        shutil.copy2(src, dst)


def _split_name(key: str, *, seed: int, val_ratio: float) -> str:
    """Assign a stable split name (``train`` or ``val``) for a sample key."""

    token = f"{seed}:{key}".encode()
    # Hash-based split is deterministic across runs and independent of file order.
    value = int(hashlib.sha1(token).hexdigest(), 16) % 10_000
    # Here value is in [0, 9999], so val_ratio=0.2 corresponds to values < 2000.
    return "val" if value < int(val_ratio * 10_000) else "train"


def _to_yolo_line(
    class_id: int,
    x: float,
    y: float,
    w: float,
    h: float,
    iw: int,
    ih: int,
) -> str | None:
    """Convert an absolute bounding box to one normalized YOLO label line."""

    if iw <= 0 or ih <= 0 or w <= 0 or h <= 0:
        return None

    cx = (x + (w / 2.0)) / iw
    cy = (y + (h / 2.0)) / ih
    nw = w / iw
    nh = h / ih

    if nw <= 0 or nh <= 0:
        return None

    # Clamp to [0, 1] so partially out-of-frame annotations remain valid YOLO labels.
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    nw = min(max(nw, 0.0), 1.0)
    nh = min(max(nh, 0.0), 1.0)

    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def _write_dataset_yaml(base_dir: Path, classes: tuple[str, ...], file_name: str) -> Path:
    """Write a YOLO dataset YAML file and return its path."""

    payload = {
        "path": str(base_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": list(classes),
    }
    yaml_path = base_dir / file_name
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def _write_export_metadata(base_dir: Path, result: YoloExportResult) -> None:
    """Persist export metadata to ``export_summary.json``."""

    metadata_path = base_dir / "export_summary.json"
    metadata_path.write_text(json.dumps(asdict(result), indent=2, default=str), encoding="utf-8")


def _update_split_counts(
    split_name: str,
    label_count: int,
    *,
    n_train_images: int,
    n_val_images: int,
    n_train_labels: int,
    n_val_labels: int,
) -> tuple[int, int, int, int]:
    """Return updated image/label counters after exporting one sample."""

    if split_name == "train":
        return (
            n_train_images + 1,
            n_val_images,
            n_train_labels + label_count,
            n_val_labels,
        )

    return (
        n_train_images,
        n_val_images + 1,
        n_train_labels,
        n_val_labels + label_count,
    )


def _write_sample_files(
    *,
    base_dir: Path,
    split_name: str,
    source_path: str,
    image_name: str,
    yolo_lines: list[str],
) -> None:
    """Write one image+label pair into the YOLO split directory structure."""

    image_dst = base_dir / "images" / split_name / image_name
    label_dst = base_dir / "labels" / split_name / f"{Path(image_name).stem}.txt"
    _link_or_copy(Path(source_path), image_dst)
    label_dst.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")


def _export_records[T](
    records: list[T],
    *,
    base_dir: Path,
    seed: int,
    val_ratio: float,
    strategy: _ExportStrategy[T],
    progress_desc: str,
) -> tuple[int, int, int, int]:
    """Export records using shared YOLO split/write/count behavior."""

    n_train_images = 0
    n_val_images = 0
    n_train_labels = 0
    n_val_labels = 0

    for record_index, record in enumerate(
        tqdm(records, desc=progress_desc, unit="image", dynamic_ncols=True)
    ):
        file_path = strategy.get_file_path(record, record_index)
        if not file_path:
            _logger.debug(strategy.missing_path_message(record, record_index))
            continue

        yolo_lines = strategy.build_yolo_lines(record)
        if not yolo_lines:
            _logger.debug(strategy.empty_lines_message(record))
            continue

        split_name = _split_name(
            strategy.get_split_key(record, record_index, file_path),
            seed=seed,
            val_ratio=val_ratio,
        )
        file_suffix = Path(file_path).suffix or ".jpg"
        image_name = strategy.get_image_name(record, record_index, file_suffix)
        _write_sample_files(
            base_dir=base_dir,
            split_name=split_name,
            source_path=file_path,
            image_name=image_name,
            yolo_lines=yolo_lines,
        )

        n_train_images, n_val_images, n_train_labels, n_val_labels = _update_split_counts(
            split_name,
            len(yolo_lines),
            n_train_images=n_train_images,
            n_val_images=n_val_images,
            n_train_labels=n_train_labels,
            n_val_labels=n_val_labels,
        )

    return n_train_images, n_val_images, n_train_labels, n_val_labels


def _build_vehicle_yolo_lines(record: VehicleImageRecord, class_to_id: dict[str, int]) -> list[str]:
    """Build YOLO label lines for one vehicle image using MV annotations only."""

    lines: list[str] = []
    for annotation in record.annotations:
        if annotation.rater != "mv":
            continue

        yolo_line = _to_yolo_line(
            class_to_id[annotation.category],
            annotation.bbox.x,
            annotation.bbox.y,
            annotation.bbox.width,
            annotation.bbox.height,
            record.width,
            record.height,
        )
        if yolo_line:
            lines.append(yolo_line)

    return lines


def _build_plate_yolo_lines(record: PlateImageRecord) -> list[str]:
    """Build YOLO label lines for one plate image using a single class ID (0)."""

    lines: list[str] = []
    for annotation in record.annotations:
        yolo_line = _to_yolo_line(
            0,
            annotation.bbox.x,
            annotation.bbox.y,
            annotation.bbox.width,
            annotation.bbox.height,
            record.width,
            record.height,
        )
        if yolo_line:
            lines.append(yolo_line)

    return lines


def _vehicle_export_strategy(class_to_id: dict[str, int]) -> _ExportStrategy:
    """Build vehicle-specific callbacks for the shared export loop."""

    def build_vehicle_yolo_lines(record: VehicleImageRecord) -> list[str]:
        """Build YOLO label lines for a vehicle record using configured class IDs."""
        return _build_vehicle_yolo_lines(record, class_to_id)

    return _ExportStrategy(
        get_file_path=lambda record, _record_index: record.file_path,
        build_yolo_lines=build_vehicle_yolo_lines,
        get_split_key=lambda record, _record_index, _file_path: record.file_name,
        get_image_name=lambda record, _record_index, suffix: (
            f"{record.image_id}_{Path(record.file_name).stem}{suffix}"
        ),
        missing_path_message=lambda record, _record_index: (
            f"Skipping vehicle record with missing file path: image_id={record.image_id}"
        ),
        empty_lines_message=lambda record: (
            f"Skipping vehicle image with no valid YOLO boxes: {record.file_name}"
        ),
    )


def _plate_export_strategy() -> _ExportStrategy:
    """Build plate-specific callbacks for the shared export loop."""

    return _ExportStrategy(
        get_file_path=lambda record, _record_index: record.file_path,
        build_yolo_lines=_build_plate_yolo_lines,
        get_split_key=lambda record, _record_index, file_path: (
            f"{record.source_subset}:{file_path}"
        ),
        get_image_name=lambda record, record_index, suffix: (
            f"{record_index:06d}_{Path(record.file_path).stem}{suffix}"
        ),
        missing_path_message=lambda _record, record_index: (
            f"Skipping plate record with missing file path at index={record_index}"
        ),
        empty_lines_message=lambda record: (
            f"Skipping plate image with no valid YOLO boxes: {record.file_path}"
        ),
    )


def export_vehicle_records_to_yolo(
    records: list[VehicleImageRecord],
    *,
    output_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> YoloExportResult:
    """Export parsed vehicle records to a YOLO-ready dataset directory."""

    base_dir = output_dir / "vehicle_detection"
    _ensure_dirs(base_dir)
    _logger.info(f"Preparing vehicle YOLO export under {base_dir}")

    categories = sorted(
        {ann.category for rec in records for ann in rec.annotations if ann.rater == "mv"}
    )

    # Skip ST annotations; YOLO training uses only the majority-vote labels.
    if not categories:
        _logger.warning("No MV vehicle categories found; exported labels may be empty")

    class_to_id = {name: idx for idx, name in enumerate(categories)}
    n_train_images, n_val_images, n_train_labels, n_val_labels = _export_records(
        records,
        base_dir=base_dir,
        seed=seed,
        val_ratio=val_ratio,
        strategy=_vehicle_export_strategy(class_to_id),
        progress_desc="Exporting vehicle records",
    )

    result = YoloExportResult(
        dataset_name="vehicle_detection",
        output_dir=base_dir,
        yaml_path=_write_dataset_yaml(base_dir, tuple(categories), "dataset_vehicle.yaml"),
        n_train_images=n_train_images,
        n_val_images=n_val_images,
        n_train_labels=n_train_labels,
        n_val_labels=n_val_labels,
        classes=tuple(categories),
    )
    _write_export_metadata(base_dir, result)
    _logger.info(
        "Vehicle export summary: "
        f"train_images={result.n_train_images}, val_images={result.n_val_images}, "
        f"classes={', '.join(result.classes)}"
    )
    return result


def export_plate_records_to_yolo(
    records: list[PlateImageRecord],
    *,
    output_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> YoloExportResult:
    """Export parsed plate records to a YOLO-ready dataset directory."""

    base_dir = output_dir / "plate_detection"
    _ensure_dirs(base_dir)
    _logger.info(f"Preparing plate YOLO export under {base_dir}")

    n_train_images, n_val_images, n_train_labels, n_val_labels = _export_records(
        records,
        base_dir=base_dir,
        seed=seed,
        val_ratio=val_ratio,
        strategy=_plate_export_strategy(),
        progress_desc="Exporting plate records",
    )

    result = YoloExportResult(
        dataset_name="plate_detection",
        output_dir=base_dir,
        yaml_path=_write_dataset_yaml(base_dir, ("plate",), "dataset_plate.yaml"),
        n_train_images=n_train_images,
        n_val_images=n_val_images,
        n_train_labels=n_train_labels,
        n_val_labels=n_val_labels,
        classes=("plate",),
    )
    _write_export_metadata(base_dir, result)
    _logger.info(
        "Plate export summary: "
        f"train_images={result.n_train_images}, val_images={result.n_val_images}"
    )
    return result


def export_local_training_datasets(
    config: DatasetConfig,
    *,
    output_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[YoloExportResult, YoloExportResult]:
    """Parse local datasets and export both vehicle and plate YOLO datasets."""

    _logger.info(f"Exporting local datasets to YOLO format under {output_dir}")

    vehicle_records = parse_uvh26_dataset(config)
    plate_result = parse_plate_detection_ocr_dataset(config)

    vehicle_export = export_vehicle_records_to_yolo(
        vehicle_records,
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
    )
    plate_export = export_plate_records_to_yolo(
        list(plate_result.records),
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
    )

    _logger.info(
        "YOLO export complete: "
        f"vehicle(train={vehicle_export.n_train_images},val={vehicle_export.n_val_images}), "
        f"plate(train={plate_export.n_train_images},val={plate_export.n_val_images})"
    )
    return vehicle_export, plate_export

# fmt: on
