"""Cross-cutting anomaly detection: duplicate/corrupt images and degenerate boxes.

These checks apply to both datasets (vehicle detection and plate/OCR) since
both are ultimately collections of (image, bounding box) pairs sourced from
heterogeneous, loosely-curated origins (scraped photos, video frame grabs).
"""

# ruff: noqa: UP047

import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TypeVar

import imagehash
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

_logger = logging.getLogger(__name__)
T = TypeVar("T")


def _iter_with_progress(items: Iterable[T], *, desc: str, total: int | None = None) -> Iterator[T]:
    """Wrap an iterable with a tqdm progress bar for long-running scans."""
    return tqdm(items, desc=desc, total=total, leave=False)


def _scan_images(
    file_paths: list[str],
    *,
    hash_size: int,
) -> tuple[dict[str, list[str]], list[str]]:
    """Single-pass image scan that can collect phashes and corrupt files.

    Args:
        file_paths: Absolute paths to image files.
        hash_size: Perceptual hash size passed to ``imagehash.phash``.

    Returns:
        ``(hash_buckets, corrupt_paths)`` where ``hash_buckets`` maps phash -> file paths.
    """
    buckets: dict[str, list[str]] = defaultdict(list)
    corrupt: list[str] = []

    desc = "anomaly: duplicate+corrupt-scan"
    for path in _iter_with_progress(file_paths, desc=desc, total=len(file_paths)):
        try:
            # PIL requires verify() to be called immediately after open().
            with Image.open(path) as img:
                img.verify()
        except (OSError, UnidentifiedImageError, ValueError):
            corrupt.append(path)
            continue

        try:
            # Re-open after verify(); verify() invalidates the first handle
            # for pixel operations like convert()/load() used by imagehash.
            with Image.open(path) as img:
                h = str(imagehash.phash(img, hash_size=hash_size))
                buckets[h].append(path)
        except (OSError, UnidentifiedImageError, ValueError, AssertionError):
            corrupt.append(path)
            continue

    return buckets, corrupt


def _groups_from_buckets(buckets: dict[str, list[str]]) -> list["DuplicateGroup"]:
    """Convert hash buckets to sorted duplicate groups (largest first)."""
    groups = [
        DuplicateGroup(phash=h, file_paths=tuple(paths))
        for h, paths in buckets.items()
        if len(paths) > 1
    ]
    return sorted(groups, key=lambda g: len(g.file_paths), reverse=True)


@dataclass(frozen=True)
class DuplicateGroup:
    """A set of image file paths sharing the same perceptual hash."""

    phash: str
    file_paths: tuple[str, ...]


def find_duplicate_and_corrupt_images(
    file_paths: list[str], hash_size: int = 16
) -> tuple[list["DuplicateGroup"], list[str]]:
    """Find perceptual-hash duplicates and unreadable/corrupt images.

    Args:
        file_paths: Absolute paths to image files.
        hash_size: imagehash perceptual-hash size (larger = more sensitive).

    Returns:
        ``(duplicate_groups, corrupt_paths)`` where duplicate groups are sorted
        by descending group size.
    """
    _logger.info(f"Scanning {len(file_paths)} images for perceptual-hash duplicates")
    buckets, corrupt = _scan_images(file_paths, hash_size=hash_size)
    groups = _groups_from_buckets(buckets)
    _logger.info(f"Found {len(groups)} duplicate groups")
    return groups, corrupt


@dataclass(frozen=True)
class DegenerateBox:
    """A bounding box flagged as too small / malformed to be useful."""

    file_path: str
    width: float
    height: float
    reason: str


def find_degenerate_boxes(
    boxes: list[tuple[str, float, float]],
    min_area: float = 16.0,
    min_aspect_ratio: float = 0.25,
    max_aspect_ratio: float = 8.0,
) -> list[DegenerateBox]:
    """Flag bounding boxes that are non-positive-area or implausibly tiny.

    Args:
        boxes: Iterable of ``(file_path, width, height)`` in pixels.
        min_area: Minimum acceptable ``width * height`` in pixels^2; boxes
            below this are flagged as likely annotation errors or crops too
            small for reliable OCR/detection training.
        min_aspect_ratio: Minimum acceptable ``width / height`` ratio.
            Boxes below this are flagged as implausibly tall/narrow.
        max_aspect_ratio: Maximum acceptable ``width / height`` ratio.
            Boxes above this are flagged as implausibly wide/flat.

    Returns:
        One ``DegenerateBox`` per flagged box.
    """
    _logger.info(
        f"Scanning {len(boxes)} boxes for degenerate geometry "
        f"(min_area={min_area:.2f}, aspect_ratio=[{min_aspect_ratio:.2f}, {max_aspect_ratio:.2f}])"
    )
    flagged: list[DegenerateBox] = []
    for file_path, width, height in _iter_with_progress(
        boxes,
        desc="anomaly: bbox-scan",
        total=len(boxes),
    ):
        if width <= 0 or height <= 0:
            flagged.append(
                DegenerateBox(
                    file_path=file_path, width=width, height=height, reason="non_positive_dimension"
                )
            )
        elif width * height < min_area:
            flagged.append(
                DegenerateBox(file_path=file_path, width=width, height=height, reason="tiny_area")
            )
        else:
            aspect_ratio = width / height
            if aspect_ratio < min_aspect_ratio:
                flagged.append(
                    DegenerateBox(
                        file_path=file_path, width=width, height=height, reason="low_aspect_ratio"
                    )
                )
            elif aspect_ratio > max_aspect_ratio:
                flagged.append(
                    DegenerateBox(
                        file_path=file_path, width=width, height=height, reason="high_aspect_ratio"
                    )
                )
    _logger.info(f"Found {len(flagged)} degenerate boxes")
    return flagged


def summarize_anomalies(
    file_paths: list[str],
    boxes: list[tuple[str, float, float]],
    min_area: float = 16.0,
    *,
    skip_image_scan: bool = False,
) -> dict:
    """Produce a JSON-serializable summary of cross-cutting data anomalies.

    Args:
        file_paths: Absolute image paths to scan for duplicates/corruption.
        boxes: ``(file_path, width, height)`` triples to scan for degenerate
            bounding boxes.
        min_area: Passed through to ``find_degenerate_boxes``.

    Returns:
        A nested ``dict`` safe to pass to ``json.dumps``.
    """
    if skip_image_scan:
        _logger.info("Image anomaly scan skipped by flag (--skip-image-anomaly-scan)")
        duplicates = []
        corrupt = []
        scanned_image_count = 0
    else:
        _logger.info("Running combined duplicate+corrupt image scan in one pass")
        buckets, corrupt = _scan_images(file_paths, hash_size=8)
        duplicates = _groups_from_buckets(buckets)
        _logger.info(
            f"Combined scan complete: {len(duplicates)} duplicate groups, {len(corrupt)} corrupt"
            " images"
        )
        scanned_image_count = len(file_paths)

    degenerate = find_degenerate_boxes(boxes, min_area=min_area)

    return {
        "n_images_scanned": scanned_image_count,
        "n_duplicate_groups": len(duplicates),
        "n_images_in_duplicate_groups": sum(len(g.file_paths) for g in duplicates),
        "largest_duplicate_groups": [
            {
                "phash": g.phash,
                "n_images": len(g.file_paths),
                "sample_paths": list(g.file_paths[:5]),
            }
            for g in duplicates[:10]
        ],
        "n_corrupt_images": len(corrupt),
        "corrupt_image_samples": corrupt[:10],
        "n_degenerate_boxes": len(degenerate),
        "degenerate_box_samples": [
            {"file_path": d.file_path, "width": d.width, "height": d.height, "reason": d.reason}
            for d in degenerate[:10]
        ],
    }
