"""Pure, dependency-free heuristics for license-plate post-processing.

These functions are intentionally isolated from FiftyOne/parsing code so they
can be unit tested in isolation and reused later during Phase 2 OCR
post-processing (e.g. confusable-character correction).
"""

import re

from data.schemas import BoundingBox, LineCount

# Standard Indian registration plate format, e.g. "KA19TR0200" / "DL10CG4693".
# State code (2 letters) + RTO code (1-2 digits) + series (0-3 letters, some
# states e.g. defense/bharat-series vary) + 4 digit number. We use a fairly
# permissive pattern since real-world plates include hand-painted / fancy /
# bharat-series variants; the goal is to flag grossly malformed OCR labels,
# not to be a strict validator.
_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}$")

# Characters commonly confused by OCR engines on Indian plates, grouped by
# look-alike cluster. Used to flag samples likely to produce OCR errors.
CONFUSABLE_CHAR_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"0", "O", "D", "Q"}),
    frozenset({"8", "B"}),
    frozenset({"1", "I", "L"}),
    frozenset({"2", "Z"}),
    frozenset({"5", "S"}),
    frozenset({"6", "G"}),
)


def classify_line_count(bbox: BoundingBox, aspect_ratio_max: float) -> LineCount:
    """Classify a plate bounding box as 1-line or 2-line (stacked) layout.

    This is a heuristic, NOT ground truth: Indian single-line plates are wide
    and short (aspect ratio typically > 3), while two-line (stacked) plates
    used on two/three-wheelers and trucks are closer to square or taller
    relative to their width. We use a single documented threshold on the
    width/height ratio.

    Args:
        bbox: The plate bounding box.
        aspect_ratio_max: Width/height ratio strictly below this value is
            classified as 2-line; at or above it is classified as 1-line.

    Returns:
        The predicted ``LineCount``.
    """
    return LineCount.TWO_LINE if bbox.aspect_ratio < aspect_ratio_max else LineCount.ONE_LINE


def normalize_plate_text(raw_text: str) -> str:
    """Upper-case and strip non-alphanumeric characters from a plate string.

    Annotation sources sometimes include spaces, hyphens, or stray
    punctuation (e.g. "KA19 TR 0200" or "KA-19-TR-0200"); this normalizes
    them to a bare alphanumeric string before format validation or
    character-level analysis.
    """
    return re.sub(r"[^A-Z0-9]", "", raw_text.upper())


def is_valid_plate_format(raw_text: str) -> bool:
    """Return whether ``raw_text`` matches the standard Indian plate pattern."""
    return bool(_PLATE_REGEX.match(normalize_plate_text(raw_text)))


def confusable_char_flags(raw_text: str) -> frozenset[str]:
    """Return the set of characters in ``raw_text`` that belong to a known
    OCR-confusable cluster (e.g. 0/O/D/Q, 8/B).

    Args:
        raw_text: Plate text (will be normalized internally).

    Returns:
        The subset of characters present in ``raw_text`` that participate in
        at least one confusable-character group.
    """
    text = normalize_plate_text(raw_text)
    chars_present = set(text)
    flagged: set[str] = set()
    for group in CONFUSABLE_CHAR_GROUPS:
        hits = chars_present & group
        if hits:
            flagged |= hits
    return frozenset(flagged)


def extract_state_code(raw_text: str) -> str | None:
    """Extract the 2-letter state/UT code prefix from a plate string, if present."""
    text = normalize_plate_text(raw_text)
    match = re.match(r"^([A-Z]{2})[0-9]", text)
    return match.group(1) if match else None
