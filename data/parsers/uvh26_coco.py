"""Parser for the UVH-26 vehicle-detection dataset (COCO format).

UVH-26-Val ships two parallel annotation files over the same (mostly
overlapping) set of 1920x1080 multi-lane highway images:

* ``UVH-26-MV-Val.json`` - Majority-Vote consensus boxes, treated here as
  the primary ground truth.
* ``UVH-26-ST-Val.json`` - Single-rater (one annotator) boxes, treated as a
  secondary signal used purely to *measure annotation noise* (MV vs ST
  disagreement) in the EDA stage - see ``eda/vehicle_eda.py``.

The two files use independent ``image_id`` numbering, so records are joined
by ``file_name`` rather than by id. Images are sharded across multiple
sub-directories (``data/000``, ``data/001``, ...), so a filename -> path
index is built once per parse call.
"""

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from data.config import DatasetConfig
from data.schemas import BoundingBox, VehicleAnnotation, VehicleImageRecord

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CocoAnnotationFile:
    """Minimal parsed representation of one COCO-format JSON file.

    Attributes:
        images_by_id: Maps COCO image id -> ``{"file_name", "width", "height"}``.
        categories_by_id: Maps COCO category id -> category name.
        annotations_by_image_id: Maps COCO image id -> list of raw annotation
            dicts (each with "category_id" and "bbox").
    """

    images_by_id: dict[int, dict]
    categories_by_id: dict[int, str]
    annotations_by_image_id: dict[int, list[dict]]


def load_coco_annotations(json_path: Path) -> CocoAnnotationFile:
    """Load and index a single COCO-format annotation file.

    Args:
        json_path: Path to a COCO JSON file with "images", "annotations",
            and "categories" top-level keys.

    Returns:
        A ``CocoAnnotationFile`` with images/categories/annotations indexed
        by id for O(1) lookup.
    """
    with open(json_path, encoding="utf-8") as fh:
        raw = json.load(fh)

    images_by_id = {img["id"]: img for img in raw["images"]}
    categories_by_id = {cat["id"]: cat["name"] for cat in raw["categories"]}

    annotations_by_image_id: dict[int, list[dict]] = defaultdict(list)
    for ann in raw["annotations"]:
        annotations_by_image_id[ann["image_id"]].append(ann)

    return CocoAnnotationFile(
        images_by_id=images_by_id,
        categories_by_id=categories_by_id,
        annotations_by_image_id=annotations_by_image_id,
    )


def build_filename_index(image_dirs: tuple[Path, ...]) -> dict[str, str]:
    """Build a ``file_name -> absolute file path`` index across sharded dirs.

    Args:
        image_dirs: Directories to scan (non-recursive, one level).

    Returns:
        Mapping from bare filename (e.g. "123456.png") to its absolute path
        on disk. If a filename exists in more than one directory, the first
        one encountered wins (shards are expected to be disjoint).
    """
    index: dict[str, str] = {}
    for directory in image_dirs:
        if not directory.is_dir():
            continue
        with os.scandir(directory) as it:
            for entry in it:
                if entry.is_file() and entry.name not in index:
                    index[entry.name] = entry.path
    return index


def _annotations_to_vehicle_annotations(
    raw_annotations: list[dict], categories_by_id: dict[int, str], rater: str
) -> list[VehicleAnnotation]:
    """Convert raw COCO annotation dicts into typed vehicle annotations."""
    result = []
    for ann in raw_annotations:
        x, y, w, h = ann["bbox"]
        result.append(
            VehicleAnnotation(
                category=categories_by_id.get(ann["category_id"], "Unknown"),
                bbox=BoundingBox(x=x, y=y, width=w, height=h),
                rater=rater,
            )
        )
    return result


def parse_uvh26_dataset(config: DatasetConfig) -> list[VehicleImageRecord]:
    """Parse the UVH-26-Val vehicle detection dataset into normalized records.

    Args:
        config: Resolved dataset configuration (see ``data.config``).

    Returns:
        One ``VehicleImageRecord`` per image present in the majority-vote
        annotation file, with ``annotations`` containing both "mv"-rater and
        (where available) "st"-rater ``VehicleAnnotation`` entries.

    Raises:
        FileNotFoundError: If the majority-vote annotation file is missing.
    """
    _logger.info(f"Loading UVH-26 MV annotations from {config.uvh26_mv_annotations}")
    if not config.uvh26_mv_annotations.is_file():
        raise FileNotFoundError(
            f"UVH-26 majority-vote annotations not found at {config.uvh26_mv_annotations}"
        )

    mv = load_coco_annotations(config.uvh26_mv_annotations)
    st = (
        load_coco_annotations(config.uvh26_st_annotations)
        if config.uvh26_st_annotations.is_file()
        else None
    )
    if st is None:
        _logger.warning(
            f"UVH-26 ST annotations not found at {config.uvh26_st_annotations}; "
            "continuing with MV only"
        )
    else:
        _logger.info(f"Loaded UVH-26 ST annotations from {config.uvh26_st_annotations}")
    st_images_by_filename = (
        {img["file_name"]: img_id for img_id, img in st.images_by_id.items()} if st else {}
    )

    file_index = build_filename_index(config.uvh26_image_dirs)
    _logger.info(
        f"Indexed {len(file_index)} UVH-26 image files across {len(config.uvh26_image_dirs)} shared"
        " dirs"
    )

    records: list[VehicleImageRecord] = []
    for image_id, image_meta in mv.images_by_id.items():
        file_name = image_meta["file_name"]

        mv_annotations = _annotations_to_vehicle_annotations(
            mv.annotations_by_image_id.get(image_id, []), mv.categories_by_id, rater="mv"
        )

        st_annotations: list[VehicleAnnotation] = []
        if st is not None and file_name in st_images_by_filename:
            st_image_id = st_images_by_filename[file_name]
            st_annotations = _annotations_to_vehicle_annotations(
                st.annotations_by_image_id.get(st_image_id, []),
                st.categories_by_id,
                rater="st",
            )

        records.append(
            VehicleImageRecord(
                image_id=image_id,
                file_name=file_name,
                file_path=file_index.get(file_name, ""),
                width=image_meta["width"],
                height=image_meta["height"],
                annotations=tuple(mv_annotations + st_annotations),
            )
        )

    _logger.info(f"Parsed {len(records)} UVH-26 records")
    return records
