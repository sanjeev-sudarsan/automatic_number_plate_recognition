"""Construction of FiftyOne datasets from parsed ANPR records.

Two FiftyOne datasets are built for this pipeline:

* ``anpr-vehicle-detection`` - from ``data.parsers.uvh26_coco``, with a
  ``ground_truth`` label field (majority-vote boxes) and a secondary
  ``ground_truth_st`` field (single-rater boxes) used to measure annotation
  noise.
* ``anpr-plate-ocr`` - from ``data.parsers.anpr_voc``, with a
  ``ground_truth`` label field whose ``Detection`` objects carry dynamic
  attributes (``plate_text``, ``line_count_pred``, ``is_valid_format``,
  ``bbox_aspect_ratio``, ``text_length``, ``source_subset``) consumed by the
  plate EDA module.

``build_or_load`` makes dataset construction idempotent: re-running the EDA
pipeline against an already-populated FiftyOne database reuses the existing
dataset instead of duplicating samples, unless ``overwrite=True``.
"""

from collections.abc import Callable
from dataclasses import dataclass

import fiftyone as fo

from data.parsers.anpr_voc import PlateDetectionOCRParseResult
from data.parsers.plate_heuristics import confusable_char_flags
from data.schemas import VehicleImageRecord

VEHICLE_DATASET_NAME = "anpr-vehicle-detection"
PLATE_DATASET_NAME = "anpr-plate-ocr"


@dataclass
class BuildSummary:
    """Counts produced while building a FiftyOne dataset, for sanity checks."""

    n_samples_added: int = 0
    n_skipped_missing_file: int = 0


def build_or_load(
    name: str, build_fn: Callable[[], tuple[fo.Dataset, BuildSummary]], overwrite: bool = False
) -> tuple[fo.Dataset, BuildSummary]:
    """Return an existing persisted FiftyOne dataset, or build it fresh.

    Args:
        name: FiftyOne dataset name.
        build_fn: Zero-arg callable that constructs and returns a fresh
            ``(fo.Dataset, BuildSummary)`` pair. Only invoked if the named
            dataset does not already exist (or ``overwrite=True``).
        overwrite: If True, delete any existing dataset with this name first.

    Returns:
        The loaded or newly-built ``(fo.Dataset, BuildSummary)``.
    """
    if fo.dataset_exists(name):
        if overwrite:
            fo.delete_dataset(name)
        else:
            return fo.load_dataset(name), BuildSummary()

    dataset, summary = build_fn()
    dataset.persistent = True
    return dataset, summary


def _to_relative_bbox(
    x: float, y: float, w: float, h: float, img_width: int, img_height: int
) -> list[float]:
    """Convert an absolute pixel bbox to FiftyOne's relative ``[0, 1]`` form."""
    if img_width <= 0 or img_height <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [x / img_width, y / img_height, w / img_width, h / img_height]


def build_vehicle_dataset(
    records: list[VehicleImageRecord], name: str = VEHICLE_DATASET_NAME
) -> tuple[fo.Dataset, BuildSummary]:
    """Build the vehicle-detection FiftyOne dataset from UVH-26 records.

    Args:
        records: Parsed records from ``parse_uvh26_dataset``.
        name: FiftyOne dataset name to create.

    Returns:
        The populated ``fo.Dataset`` and a ``BuildSummary``.
    """
    dataset = fo.Dataset(name)
    summary = BuildSummary()
    samples = []

    for record in records:
        if not record.file_path:
            summary.n_skipped_missing_file += 1
            continue

        mv_detections = []
        st_detections = []
        for ann in record.annotations:
            rel_bbox = _to_relative_bbox(
                ann.bbox.x, ann.bbox.y, ann.bbox.width, ann.bbox.height, record.width, record.height
            )
            detection = fo.Detection(label=ann.category, bounding_box=rel_bbox)
            if ann.rater == "mv":
                mv_detections.append(detection)
            else:
                st_detections.append(detection)

        sample = fo.Sample(filepath=record.file_path)
        sample["image_id"] = record.image_id
        sample["ground_truth"] = fo.Detections(detections=mv_detections)
        if st_detections:
            sample["ground_truth_st"] = fo.Detections(detections=st_detections)
        sample["n_vehicles_mv"] = len(mv_detections)
        sample["n_vehicles_st"] = len(st_detections)
        samples.append(sample)

    dataset.add_samples(samples)
    summary.n_samples_added = len(samples)
    return dataset, summary


def build_plate_dataset(
    parse_result: PlateDetectionOCRParseResult, name: str = PLATE_DATASET_NAME
) -> tuple[fo.Dataset, BuildSummary]:
    """Build the plate-localization + OCR FiftyOne dataset from plate_detection_ocr records.

    Args:
        parse_result: Output of ``parse_plate_detection_ocr_dataset``.
        name: FiftyOne dataset name to create.

    Returns:
        The populated ``fo.Dataset`` and a ``BuildSummary``.
    """
    dataset = fo.Dataset(name)
    summary = BuildSummary()
    samples = []

    for record in parse_result.records:
        detections = []
        for ann in record.annotations:
            rel_bbox = _to_relative_bbox(
                ann.bbox.x, ann.bbox.y, ann.bbox.width, ann.bbox.height, record.width, record.height
            )
            confusable = sorted(confusable_char_flags(ann.plate_text))
            detections.append(
                fo.Detection(
                    label=ann.line_count_pred.value,
                    bounding_box=rel_bbox,
                    plate_text=ann.plate_text,
                    text_length=len(ann.plate_text),
                    bbox_aspect_ratio=round(ann.bbox.aspect_ratio, 3),
                    is_valid_format=ann.is_valid_format,
                    has_confusable_chars=bool(confusable),
                    confusable_chars=confusable,
                )
            )

        sample = fo.Sample(filepath=record.file_path)
        sample["source_subset"] = record.source_subset
        sample["ground_truth"] = fo.Detections(detections=detections)
        samples.append(sample)

    dataset.add_samples(samples)
    summary.n_samples_added = len(samples)
    return dataset, summary
