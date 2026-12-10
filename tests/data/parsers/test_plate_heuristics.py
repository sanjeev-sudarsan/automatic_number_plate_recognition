"""Unit tests for data/parsers/plate_heuristics.py (pure functions, no I/O)."""

from data.parsers.plate_heuristics import (
    classify_line_count,
    confusable_char_flags,
    extract_state_code,
    is_valid_plate_format,
    normalize_plate_text,
)
from data.schemas import BoundingBox, LineCount


def test_classify_line_count_wide_box_is_one_line():
    # Arrange
    bbox = BoundingBox(x=0, y=0, width=200, height=30)  # aspect ratio ~6.67

    # Act
    result = classify_line_count(bbox, aspect_ratio_max=2.2)

    # Assert
    assert result == LineCount.ONE_LINE


def test_classify_line_count_square_box_is_two_line():
    # Arrange
    bbox = BoundingBox(x=0, y=0, width=50, height=60)  # aspect ratio ~0.83

    # Act
    result = classify_line_count(bbox, aspect_ratio_max=2.2)

    # Assert
    assert result == LineCount.TWO_LINE


def test_classify_line_count_threshold_is_exclusive_on_two_line_side():
    # Arrange
    # Exactly at the threshold should be classified 1-line (">= threshold").
    bbox = BoundingBox(x=0, y=0, width=22, height=10)  # aspect ratio == 2.2

    # Act
    result = classify_line_count(bbox, aspect_ratio_max=2.2)

    # Assert
    assert result == LineCount.ONE_LINE


def test_normalize_plate_text_strips_punctuation_and_uppercases():
    # Arrange
    raw_text = "ka-19 tr/0200"

    # Act
    result = normalize_plate_text(raw_text)

    # Assert
    assert result == "KA19TR0200"


def test_is_valid_plate_format_accepts_standard_plate():
    # Arrange
    plate_1 = "KA19TR0200"
    plate_2 = "DL10CG4693"

    # Act
    result_1 = is_valid_plate_format(plate_1)
    result_2 = is_valid_plate_format(plate_2)

    # Assert
    assert result_1 is True
    assert result_2 is True


def test_is_valid_plate_format_rejects_fancy_text():
    # Arrange
    plate_1 = "DREAM1"
    plate_2 = ""

    # Act
    result_1 = is_valid_plate_format(plate_1)
    result_2 = is_valid_plate_format(plate_2)

    # Assert
    assert result_1 is False
    assert result_2 is False


def test_confusable_char_flags_detects_known_clusters():
    # Arrange
    plate_text = "DL08BD0001"

    # Act
    flags = confusable_char_flags(plate_text)

    # Assert
    assert "0" in flags
    assert "8" in flags or "B" in flags  # both present due to "08B"
    assert "D" in flags  # 0/O/D/Q cluster


def test_confusable_char_flags_empty_for_unambiguous_text():
    # Arrange
    # "XYJ77" style letters/digits outside all confusable clusters.
    plate_text = "XYJ77"

    # Act
    flags = confusable_char_flags(plate_text)

    # Assert
    assert flags == frozenset()


def test_extract_state_code_returns_prefix():
    # Arrange
    plate_1 = "KA19TR0200"
    plate_2 = "dl10cg4693"

    # Act
    code_1 = extract_state_code(plate_1)
    code_2 = extract_state_code(plate_2)

    # Assert
    assert code_1 == "KA"
    assert code_2 == "DL"


def test_extract_state_code_returns_none_for_malformed_text():
    # Arrange
    plate_text = "DREAM1"

    # Act
    code = extract_state_code(plate_text)

    # Assert
    assert code is None
