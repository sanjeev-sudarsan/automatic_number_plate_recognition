"""Typed schemas shared by the dataset parsers, EDA modules, and tests.

These dataclasses define the normalized contract that every parser must
produce, independent of each dataset's native annotation format (COCO JSON
for UVH-26, Pascal VOC XML for the plate/OCR plate_detection_ocr dataset). Keeping this contract
explicit makes the parsers independently unit-testable and keeps the EDA
layer agnostic of raw file formats.
"""

from dataclasses import dataclass, field
from enum import StrEnum


class LineCount(StrEnum):
    """Heuristically-assigned plate layout, see ``plate_heuristics.py``."""

    ONE_LINE = "1-line"
    TWO_LINE = "2-line"


@dataclass(frozen=True)
class BoundingBox:
    """Absolute pixel-space bounding box in ``[x, y, width, height]`` form."""

    x: float
    y: float
    width: float
    height: float

    @property
    def aspect_ratio(self) -> float:
        """Width divided by height (guards against division by zero)."""
        return self.width / self.height if self.height else 0.0

    @property
    def area(self) -> float:
        """Area in pixels squared (width times height)."""
        return self.width * self.height

    def as_xyxy(self) -> tuple[float, float, float, float]:
        """Return as ``(xmin, ymin, xmax, ymax)``."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass(frozen=True)
class VehicleAnnotation:
    """A single vehicle bounding-box annotation (UVH-26 dataset).

    Attributes:
        category: Vehicle class name, e.g. "Sedan", "Truck", "Two-wheeler".
        bbox: Bounding box in absolute pixel coordinates.
        rater: Which annotation source produced this box: "mv" (majority
            vote, treated as primary ground truth) or "st" (single rater).
    """

    category: str
    bbox: BoundingBox
    rater: str = "mv"


@dataclass(frozen=True)
class VehicleImageRecord:
    """All vehicle annotations belonging to one UVH-26 image."""

    image_id: int
    file_name: str
    file_path: str
    width: int
    height: int
    annotations: tuple[VehicleAnnotation, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PlateAnnotation:
    """A single license-plate bounding box + OCR ground-truth text.

    Attributes:
        plate_text: Raw plate text as transcribed in the source XML.
        bbox: Bounding box in absolute pixel coordinates.
        line_count_pred: Heuristic 1-line/2-line classification (NOT ground
            truth - see ``plate_heuristics.classify_line_count``).
        is_valid_format: Whether ``plate_text`` matches the standard Indian
            registration-plate regex.
    """

    plate_text: str
    bbox: BoundingBox
    line_count_pred: LineCount
    is_valid_format: bool


@dataclass(frozen=True)
class PlateImageRecord:
    """All plate annotations belonging to one plate_detection_ocr dataset image.

    Attributes:
        file_path: Absolute path to the source image.
        source_subset: Provenance tag - "olx", "google", or "video".
        width: Image width in pixels (from the XML, may be absent -> 0).
        height: Image height in pixels (from the XML, may be absent -> 0).
        annotations: Plate annotations found in this image (usually one).
    """

    file_path: str
    source_subset: str
    width: int
    height: int
    annotations: tuple[PlateAnnotation, ...] = field(default_factory=tuple)
