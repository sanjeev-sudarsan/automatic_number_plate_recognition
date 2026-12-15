"""EDA computations for the plate_detection_ocr license-plate localization + OCR dataset.

Operates directly on ``PlateDetectionOCRParseResult`` (see ``data.parsers.anpr_voc``)
so it is unit-testable without a live FiftyOne instance.
"""

from collections import Counter
from dataclasses import dataclass

from data.parsers.anpr_voc import PlateDetectionOCRParseResult
from data.parsers.plate_heuristics import (
    confusable_char_flags,
    extract_state_code,
    normalize_plate_text,
)
from data.schemas import LineCount, PlateImageRecord


def compute_line_count_distribution(records: list[PlateImageRecord]) -> Counter:
    """Count plate annotations by heuristic 1-line vs 2-line classification."""
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            counts[ann.line_count_pred.value] += 1
    return counts


def compute_text_length_distribution(records: list[PlateImageRecord]) -> Counter:
    """Count plate annotations by (normalized) character length."""
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            counts[len(ann.plate_text.strip())] += 1
    return counts


def compute_char_frequency(records: list[PlateImageRecord]) -> Counter:
    """Count raw character frequency across all plate text ground truth."""
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            counts.update(ann.plate_text.upper())
    return counts


def compute_confusable_incidence(records: list[PlateImageRecord]) -> Counter:
    """Count how many plate annotations contain each OCR-confusable character."""
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            for ch in confusable_char_flags(ann.plate_text):
                counts[ch] += 1
    return counts


def compute_source_subset_breakdown(records: list[PlateImageRecord]) -> Counter:
    """Count images per provenance subset (olx / google / video)."""
    return Counter(record.source_subset for record in records)


def compute_state_code_distribution(records: list[PlateImageRecord]) -> Counter:
    """Count plate annotations by 2-letter state/UT code prefix."""
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            code = extract_state_code(ann.plate_text)
            counts[code or "UNKNOWN"] += 1
    return counts


def compute_line_count_by_subset(records: list[PlateImageRecord]) -> dict[str, Counter]:
    """Cross-tabulate 1-line/2-line classification against source subset."""
    result: dict[str, Counter] = {}
    for record in records:
        bucket = result.setdefault(record.source_subset, Counter())
        for ann in record.annotations:
            bucket[ann.line_count_pred.value] += 1
    return result


@dataclass(frozen=True)
class InvalidFormatSample:
    """One plate annotation whose text failed the format-validity regex."""

    file_path: str
    plate_text: str
    source_subset: str


def list_invalid_format_samples(
    records: list[PlateImageRecord], limit: int = 25
) -> list[InvalidFormatSample]:
    """Return up to ``limit`` plate annotations flagged as non-standard format.

    These are useful starting points for manual review: either genuine
    annotation typos, fancy/non-standard plates, or hand-painted
    three-wheeler/truck plates that legitimately deviate from the regex.
    """
    samples: list[InvalidFormatSample] = []
    for record in records:
        for ann in record.annotations:
            if not ann.is_valid_format:
                samples.append(
                    InvalidFormatSample(
                        file_path=record.file_path,
                        plate_text=ann.plate_text,
                        source_subset=record.source_subset,
                    )
                )
                if len(samples) >= limit:
                    return samples
    return samples


def find_duplicate_plate_texts(records: list[PlateImageRecord], min_count: int = 5) -> Counter:
    """Find plate text values that recur across many distinct images.

    A high recurrence count for the exact same plate string is a signal of
    near-duplicate source images (e.g. the same car-ad re-cropped multiple
    times) that risks inflating apparent dataset size and causing
    train/validation leakage if not deduplicated before splitting.
    """
    counts: Counter = Counter()
    for record in records:
        for ann in record.annotations:
            counts[ann.plate_text] += 1
    return Counter({text: n for text, n in counts.items() if n >= min_count})


def summarize_plate_eda(parse_result: PlateDetectionOCRParseResult) -> dict:
    """Produce a fully JSON-serializable summary of the plate/OCR EDA.

    Args:
        parse_result: Output of ``parse_plate_detection_ocr_dataset``.

    Returns:
        A nested ``dict`` safe to pass to ``json.dumps``.
    """
    records = list(parse_result.records)
    n_annotations = sum(len(r.annotations) for r in records)
    line_counts = compute_line_count_distribution(records)
    text_lengths = compute_text_length_distribution(records)
    invalid_samples = list_invalid_format_samples(records, limit=25)
    n_invalid_total = sum(1 for r in records for ann in r.annotations if not ann.is_valid_format)

    return {
        "n_images": len(records),
        "n_annotations": n_annotations,
        "n_orphaned_annotations": len(parse_result.orphaned_annotations),
        "orphaned_annotations": [
            {
                "xml_path": o.xml_path,
                "declared_filename": o.declared_filename,
                "source_subset": o.source_subset,
            }
            for o in parse_result.orphaned_annotations
        ],
        "source_subset_counts": dict(compute_source_subset_breakdown(records)),
        "line_count_distribution": dict(line_counts),
        "line_count_by_subset": {
            subset: dict(counter)
            for subset, counter in compute_line_count_by_subset(records).items()
        },
        "text_length_distribution": dict(sorted(text_lengths.items())),
        "state_code_distribution": dict(compute_state_code_distribution(records).most_common()),
        "confusable_char_incidence": dict(compute_confusable_incidence(records).most_common()),
        "format_validity": {
            "n_valid": n_annotations - n_invalid_total,
            "n_invalid": n_invalid_total,
            "invalid_rate": (n_invalid_total / n_annotations) if n_annotations else 0.0,
            "sample_invalid": [
                {
                    "file_path": s.file_path,
                    "plate_text": s.plate_text,
                    "source_subset": s.source_subset,
                }
                for s in invalid_samples
            ],
        },
        "duplicate_plate_texts": dict(
            find_duplicate_plate_texts(records, min_count=5).most_common(20)
        ),
    }


def select_good_plate_samples(
    records: list[PlateImageRecord], n: int = 6
) -> list[tuple[str, tuple[float, float, float, float], str]]:
    """Pick clean exemplar samples: valid format, 1-line, no confusable chars.

    Args:
        records: Parsed plate_detection_ocr records.
        n: Number of samples to select.

    Returns:
        ``(file_path, bbox_xyxy, caption)`` triples ready for
        ``eda.report.save_sample_grid``.
    """
    samples = []
    seen_plate_texts: set[str] = set()
    for record in records:
        if not record.file_path:
            continue
        for ann in record.annotations:
            plate_text = normalize_plate_text(ann.plate_text)
            if (
                plate_text not in seen_plate_texts
                and ann.is_valid_format
                and ann.line_count_pred == LineCount.ONE_LINE
                and not confusable_char_flags(ann.plate_text)
            ):
                samples.append((record.file_path, ann.bbox.as_xyxy(), ann.plate_text))
                seen_plate_texts.add(plate_text)
                break
        if len(samples) >= n:
            break
    return samples


def select_challenging_plate_samples(
    records: list[PlateImageRecord], n: int = 6
) -> list[tuple[str, tuple[float, float, float, float], str]]:
    """Pick challenging samples across 2-line, invalid, and confusable categories.

    When available and ``n`` allows, include at least one sample for each
    challenge type before filling remaining slots. A plate can match multiple
    types, but is selected only once (based on normalized plate text).

    Args:
        records: Parsed plate_detection_ocr records.
        n: Number of samples to select.

    Returns:
        ``(file_path, bbox_xyxy, caption)`` triples ready for
        ``eda.report.save_sample_grid``.
    """
    if n <= 0:
        return []

    samples = []
    seen_plate_texts: set[str] = set()

    def find_sample(
        challenge_type: str,
    ) -> tuple[str, tuple[float, float, float, float], str] | None:
        for record in records:
            if not record.file_path:
                continue
            for ann in record.annotations:
                plate_text = normalize_plate_text(ann.plate_text)
                if plate_text in seen_plate_texts:
                    continue

                if challenge_type == "2-line":
                    matches = ann.line_count_pred == LineCount.TWO_LINE
                elif challenge_type == "invalid-format":
                    matches = not ann.is_valid_format
                else:
                    matches = len(confusable_char_flags(ann.plate_text)) >= 2

                if matches:
                    seen_plate_texts.add(plate_text)
                    return (
                        record.file_path,
                        ann.bbox.as_xyxy(),
                        f"{ann.plate_text} ({challenge_type})",
                    )
        return None

    challenge_types = ("2-line", "invalid-format", "confusable-chars")
    for challenge_type in challenge_types:
        sample = find_sample(challenge_type)
        if sample is not None:
            samples.append(sample)
            if len(samples) >= n:
                return samples

    # Fill remaining slots in input order without repeating a selected plate.
    for record in records:
        if not record.file_path:
            continue
        for ann in record.annotations:
            plate_text = normalize_plate_text(ann.plate_text)
            if plate_text in seen_plate_texts:
                continue
            if (
                ann.line_count_pred == LineCount.TWO_LINE
                or not ann.is_valid_format
                or len(confusable_char_flags(ann.plate_text)) >= 2
            ):
                reason = (
                    "2-line"
                    if ann.line_count_pred == LineCount.TWO_LINE
                    else ("invalid-format" if not ann.is_valid_format else "confusable-chars")
                )
                samples.append(
                    (record.file_path, ann.bbox.as_xyxy(), f"{ann.plate_text} ({reason})")
                )
                seen_plate_texts.add(plate_text)
                if len(samples) >= n:
                    return samples
    return samples
