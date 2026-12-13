"""EDA computations for the UVH-26 vehicle-detection dataset.

All functions here operate directly on the parser's normalized
``VehicleImageRecord`` objects (not on a live FiftyOne dataset), so they can
be unit tested with small in-memory fixtures and reused by both the report
generator and the CLI summary printer.
"""

import logging
from collections import Counter
from dataclasses import dataclass

from data.schemas import VehicleImageRecord

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BBoxStat:
    """One flattened vehicle bounding-box observation, used for histograms."""

    category: str
    width: float
    height: float
    aspect_ratio: float
    area: float
    relative_area: float
    rater: str


def compute_category_distribution(records: list[VehicleImageRecord], rater: str = "mv") -> Counter:
    """Count vehicle annotations per category for a given rater.

    Args:
        records: Parsed UVH-26 records.
        rater: Which rater's annotations to count ("mv" or "st").

    Returns:
        ``Counter`` mapping category name -> annotation count.
    """
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            if ann.rater == rater:
                counts[ann.category] += 1
    return counts


def compute_bbox_stats(records: list[VehicleImageRecord], rater: str = "mv") -> list[BBoxStat]:
    """Flatten every bounding box into a ``BBoxStat`` row for a given rater."""
    rows: list[BBoxStat] = []
    for record in records:
        img_area = (record.width * record.height) or 1
        for ann in record.annotations:
            if ann.rater != rater:
                continue
            rows.append(
                BBoxStat(
                    category=ann.category,
                    width=ann.bbox.width,
                    height=ann.bbox.height,
                    aspect_ratio=ann.bbox.aspect_ratio,
                    area=ann.bbox.area,
                    relative_area=ann.bbox.area / img_area,
                    rater=rater,
                )
            )
    return rows


def compute_vehicles_per_image(records: list[VehicleImageRecord], rater: str = "mv") -> list[int]:
    """Return the number of vehicle annotations present in each image."""
    return [sum(1 for ann in record.annotations if ann.rater == rater) for record in records]


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute intersection-over-union for two boxes in (x1, y1, x2, y2) form."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


@dataclass(frozen=True)
class AnnotationAgreement:
    """Majority-vote vs single-rater agreement summary for one image."""

    image_id: int
    n_mv: int
    n_st: int
    n_matched: int  # IoU >= threshold AND same category
    n_category_mismatch: int  # IoU >= threshold but different category


def compute_mv_st_agreement(
    records: list[VehicleImageRecord], iou_threshold: float = 0.5
) -> list[AnnotationAgreement]:
    """Measure annotation noise between majority-vote and single-rater boxes.

    For each image that has both MV and ST annotations, greedily matches ST
    boxes to the best-IoU MV box and reports how many matched boxes share
    the same category label vs disagree, which approximates inter-annotator
    noise in the absence of a second independent ground truth.

    Args:
        records: Parsed UVH-26 records (must contain both "mv" and "st"
            rater annotations to be included in the output).
        iou_threshold: Minimum IoU for an ST box to be considered a match to
            an MV box.

    Returns:
        One ``AnnotationAgreement`` per image that has at least one ST
        annotation.
    """
    results: list[AnnotationAgreement] = []
    for record in records:
        mv = [ann for ann in record.annotations if ann.rater == "mv"]
        st = [ann for ann in record.annotations if ann.rater == "st"]
        if not st:
            continue

        matched = 0
        category_mismatch = 0
        used_mv = set()

        # Greedily match each ST box to the best-IoU MV box, if any.
        for st_ann in st:
            best_iou, best_idx = 0.0, -1
            for idx, mv_ann in enumerate(mv):
                if idx in used_mv:
                    continue
                iou = _iou_xyxy(st_ann.bbox.as_xyxy(), mv_ann.bbox.as_xyxy())
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_iou >= iou_threshold and best_idx >= 0:
                used_mv.add(best_idx)
                if mv[best_idx].category == st_ann.category:
                    matched += 1
                else:
                    category_mismatch += 1

        results.append(
            AnnotationAgreement(
                image_id=record.image_id,
                n_mv=len(mv),
                n_st=len(st),
                n_matched=matched,
                n_category_mismatch=category_mismatch,
            )
        )
    return results


def summarize_vehicle_eda(records: list[VehicleImageRecord]) -> dict:
    """Produce a fully JSON-serializable summary of the vehicle EDA.

    Args:
        records: Parsed UVH-26 records.

    Returns:
        A nested ``dict`` safe to pass to ``json.dumps``.
    """
    _logger.info(f"Summarizing vehicle EDA for {len(records)} records")
    category_counts = compute_category_distribution(records, rater="mv")
    bbox_stats = compute_bbox_stats(records, rater="mv")
    vehicles_per_image = compute_vehicles_per_image(records, rater="mv")
    agreement = compute_mv_st_agreement(records)

    n_images_with_st = len(agreement)
    total_st = sum(a.n_st for a in agreement)
    total_matched = sum(a.n_matched for a in agreement)
    total_category_mismatch = sum(a.n_category_mismatch for a in agreement)

    summary = {
        "n_images": len(records),
        "n_annotations_mv": sum(category_counts.values()),
        "category_counts": dict(category_counts.most_common()),
        "vehicles_per_image": {
            "min": min(vehicles_per_image, default=0),
            "max": max(vehicles_per_image, default=0),
            "mean": (
                (sum(vehicles_per_image) / len(vehicles_per_image)) if vehicles_per_image else 0.0
            ),
        },
        "bbox_aspect_ratio": {
            "min": min((s.aspect_ratio for s in bbox_stats), default=0.0),
            "max": max((s.aspect_ratio for s in bbox_stats), default=0.0),
        },
        "mv_st_annotation_agreement": {
            "n_images_with_st_overlap": n_images_with_st,
            "n_st_annotations": total_st,
            "n_matched_same_category": total_matched,
            "n_matched_category_mismatch": total_category_mismatch,
            "category_agreement_rate": (
                total_matched / (total_matched + total_category_mismatch)
                if (total_matched + total_category_mismatch) > 0
                else None
            ),
        },
    }
    _logger.info(
        f"Vehicle summary complete: {summary['n_images']} images, "
        f"{summary['n_annotations_mv']} MV (Majority-Vote) annotations"
    )
    return summary


def select_vehicle_sample_grid(
    records: list[VehicleImageRecord], n: int = 6, rater: str = "mv"
) -> list[tuple[str, tuple[float, float, float, float], str]]:
    """Pick representative multi-vehicle images for a qualitative sample grid.

    Selects the ``n`` images with the most annotated vehicles (the most
    visually interesting / densest MLFF-style gantry frames) and draws their
    single largest bounding box as the overlay.

    Args:
        records: Parsed UVH-26 records.
        n: Number of samples to select.
        rater: Which rater's annotations to consider.

    Returns:
        ``(file_path, bbox_xyxy, caption)`` triples ready for
        ``eda.report.save_sample_grid``.
    """
    candidates = [
        record
        for record in records
        if record.file_path and any(a.rater == rater for a in record.annotations)
    ]
    candidates.sort(key=lambda r: sum(1 for a in r.annotations if a.rater == rater), reverse=True)

    samples = []
    for record in candidates[:n]:
        boxes = [a for a in record.annotations if a.rater == rater]
        largest = max(boxes, key=lambda a: a.bbox.area)
        caption = f"{len(boxes)} vehicles, largest={largest.category}"
        samples.append((record.file_path, largest.bbox.as_xyxy(), caption))
    _logger.info(f"Selected {len(samples)} vehicle samples for qualitative grid")
    return samples
