"""OCR metric utilities for evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OCRExample:
    """One OCR evaluation pair with optional line-type grouping metadata."""

    gt_text: str
    pred_text: str
    line_type: str


@dataclass(frozen=True)
class OCRMetricSummary:
    """Aggregate OCR quality metrics over a sample collection."""

    n_samples: int
    exact_match_accuracy: float
    cer: float
    off_by_1_rate: float
    off_by_2_rate: float


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def summarize_ocr_metrics(examples: list[OCRExample]) -> OCRMetricSummary:
    """Summarize OCR performance with accuracy, CER, and distance buckets."""
    if not examples:
        return OCRMetricSummary(
            n_samples=0,
            exact_match_accuracy=0.0,
            cer=0.0,
            off_by_1_rate=0.0,
            off_by_2_rate=0.0,
        )

    exact = 0
    total_edits = 0
    total_chars = 0
    off_by_1 = 0
    off_by_2 = 0

    for ex in examples:
        distance = edit_distance(ex.gt_text, ex.pred_text)
        total_edits += distance
        total_chars += max(len(ex.gt_text), 1)
        if distance == 0:
            exact += 1
        elif distance == 1:
            off_by_1 += 1
        elif distance == 2:
            off_by_2 += 1

    n = len(examples)
    return OCRMetricSummary(
        n_samples=n,
        exact_match_accuracy=exact / n,
        cer=total_edits / total_chars if total_chars else 0.0,
        off_by_1_rate=off_by_1 / n,
        off_by_2_rate=off_by_2 / n,
    )


def summarize_by_line_type(examples: list[OCRExample]) -> dict[str, OCRMetricSummary]:
    """Group OCR examples by line type and summarize each group independently."""
    groups: dict[str, list[OCRExample]] = {}
    for ex in examples:
        groups.setdefault(ex.line_type, []).append(ex)

    return {line_type: summarize_ocr_metrics(group) for line_type, group in groups.items()}
