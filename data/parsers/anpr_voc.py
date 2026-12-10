"""Parser for the plate_detection_ocr license-plate localization + OCR dataset.

The plate_detection_ocr dataset is a collection of Pascal-VOC-style XML files (one
``<object>`` per image, with the plate text stored in ``<name>`` and the
bounding box in ``<bndbox>``) spread across three provenance sub-folders:

* ``State-wise_OLX/<STATE>/`` - used-car listing photos organized by Indian
  state code, filenames like "DL1.jpg" / "DL1.xml".
* ``google_images/`` - scraped stock photos, UUID-prefixed or "car-wbs-*"
  filenames. Also (confusingly) contains a stray ``classes.txt`` left over
  from an unrelated COCO/YOLO class list (unrelated dog/cat/food/vehicle
  classes) - this is flagged as a dataset anomaly in the EDA stage and is
  simply not a file this parser looks at.
* ``video_images/`` - frame grabs from toll-camera videos, named
  "video<N>_<frame>.jpg".

Pairing an XML file with its image is done primarily via the XML's own
``<filename>`` tag (resolved relative to the XML's directory), since on-disk
image extensions are inconsistent (".jpg", ".jpeg", ".JPG", or the
double-suffixed ".jpg.jpeg" produced by some scraping tools). A small number
of XML files have a ``<filename>`` tag that does not resolve (either because
the referenced image is genuinely missing, or because of an annotation typo
copying the wrong filename) - these are collected as "orphaned" so the EDA
stage can report them as annotation-noise rather than silently dropping
them.
"""

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from data.config import DatasetConfig
from data.parsers.plate_heuristics import classify_line_count, is_valid_plate_format
from data.schemas import BoundingBox, PlateAnnotation, PlateImageRecord

_logger = logging.getLogger(__name__)

_FALLBACK_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
    ".jpg.jpeg",
    ".JPG.jpeg",
)


@dataclass(frozen=True)
class OrphanedAnnotation:
    """An XML annotation whose referenced image could not be located on disk."""

    xml_path: str
    declared_filename: str | None
    source_subset: str


@dataclass(frozen=True)
class PlateDetectionOCRParseResult:
    """Result of parsing the full plate_detection_ocr dataset.

    Attributes:
        records: Successfully paired (image, annotation) records.
        orphaned_annotations: XML files whose declared image could not be found.
    """

    records: tuple[PlateImageRecord, ...]
    orphaned_annotations: tuple[OrphanedAnnotation, ...]


def resolve_image_path(xml_path: Path, declared_filename: str | None) -> Path | None:
    """Resolve the on-disk image path for one XML annotation file.

    Args:
        xml_path: Path to the ``.xml`` annotation file.
        declared_filename: The ``<filename>`` tag's text content, if any.

    Returns:
        The resolved absolute image path, or ``None`` if no candidate exists
        on disk.
    """
    directory = xml_path.parent

    if declared_filename:
        candidate = directory / declared_filename
        if candidate.is_file():
            return candidate

    # Fall back to "same stem as the xml file, common image extension" -
    # this recovers cases where <filename> is wrong/missing but a
    # conventionally-named sibling image exists (e.g. ML39.xml -> ML39.jpg).
    stem = xml_path.stem
    for ext in _FALLBACK_IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{ext}"
        if candidate.is_file():
            return candidate

    return None


def parse_single_xml(
    xml_path: Path, source_subset: str, aspect_ratio_max: float
) -> PlateImageRecord | OrphanedAnnotation:
    """Parse one Pascal-VOC-style plate annotation XML file.

    Args:
        xml_path: Path to the ``.xml`` annotation file.
        source_subset: Provenance tag ("olx", "google", or "video").
        aspect_ratio_max: Threshold passed to ``classify_line_count``.

    Returns:
        A ``PlateImageRecord`` if the referenced image resolves on disk,
        otherwise an ``OrphanedAnnotation`` describing the failure.
    """
    root = ET.parse(xml_path).getroot()
    declared_filename = root.findtext("filename")

    image_path = resolve_image_path(xml_path, declared_filename)
    if image_path is None:
        return OrphanedAnnotation(
            xml_path=str(xml_path),
            declared_filename=declared_filename,
            source_subset=source_subset,
        )

    size_elem = root.find("size")
    width = int(size_elem.findtext("width", "0")) if size_elem is not None else 0
    height = int(size_elem.findtext("height", "0")) if size_elem is not None else 0

    annotations = []
    for obj in root.findall("object"):
        plate_text = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue

        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        bbox = BoundingBox(x=xmin, y=ymin, width=xmax - xmin, height=ymax - ymin)

        annotations.append(
            PlateAnnotation(
                plate_text=plate_text,
                bbox=bbox,
                line_count_pred=classify_line_count(bbox, aspect_ratio_max),
                is_valid_format=is_valid_plate_format(plate_text),
            )
        )

    return PlateImageRecord(
        file_path=str(image_path),
        source_subset=source_subset,
        width=width,
        height=height,
        annotations=tuple(annotations),
    )


def parse_plate_detection_ocr_dataset(config: DatasetConfig) -> PlateDetectionOCRParseResult:
    """Parse the full plate_detection_ocr dataset across all source subsets.

    Args:
        config: Resolved dataset configuration (see ``data.config``).

    Returns:
        A ``PlateDetectionOCRParseResult`` with all successfully paired records and a
        list of orphaned (unresolvable) annotations for anomaly reporting.
    """
    _logger.info(f"Parsing plate_detection_ocr dataset from {config.plate_detection_ocr_dir}")
    records: list[PlateImageRecord] = []
    orphans: list[OrphanedAnnotation] = []

    for source in config.plate_detection_ocr_sources:
        source_dir = config.plate_detection_ocr_dir / source.dir
        if not source_dir.is_dir():
            _logger.warning(f"Source directory missing, skipping: {source_dir}")
            continue

        _logger.info(f"Parsing source '{source.name}' from {source_dir}")
        before_records = len(records)
        before_orphans = len(orphans)

        for xml_path in sorted(source_dir.rglob("*.xml")):
            result = parse_single_xml(xml_path, source.name, config.two_line_aspect_ratio_max)
            if isinstance(result, OrphanedAnnotation):
                orphans.append(result)
            else:
                records.append(result)

        _logger.info(
            f"Source '{source.name}' parsed: +{len(records) - before_records} records, "
            f"+{len(orphans) - before_orphans} orphans"
        )

    _logger.info(
        f"plate_detection_ocr parse complete: {len(records)} records, {len(orphans)} orphans"
    )
    return PlateDetectionOCRParseResult(records=tuple(records), orphaned_annotations=tuple(orphans))
