"""Unit tests for eda/plate_eda.py using small in-memory synthetic records."""

from data.parsers.anpr_voc import OrphanedAnnotation, PlateDetectionOCRParseResult
from data.schemas import BoundingBox, LineCount, PlateAnnotation, PlateImageRecord
from eda.plate_eda import (
    compute_char_frequency,
    compute_confusable_incidence,
    compute_line_count_distribution,
    compute_source_subset_breakdown,
    compute_state_code_distribution,
    compute_text_length_distribution,
    find_duplicate_plate_texts,
    list_invalid_format_samples,
    select_challenging_plate_samples,
    select_good_plate_samples,
    summarize_plate_eda,
)


def _plate_record(
    file_path, source_subset, plate_text, line_count, is_valid, width=400, height=300
):
    bbox = BoundingBox(10, 10, 100, 20)
    return PlateImageRecord(
        file_path=file_path,
        source_subset=source_subset,
        width=width,
        height=height,
        annotations=(
            PlateAnnotation(
                plate_text=plate_text,
                bbox=bbox,
                line_count_pred=line_count,
                is_valid_format=is_valid,
            ),
        ),
    )


def test_compute_line_count_distribution():
    # Arrange
    records = [
        _plate_record("/a.jpg", "olx", "KA19TR0200", LineCount.ONE_LINE, True),
        _plate_record("/b.jpg", "google", "DL08BD0001", LineCount.TWO_LINE, True),
    ]

    # Act
    counts = compute_line_count_distribution(records)

    # Assert
    assert counts == {"1-line": 1, "2-line": 1}


def test_compute_text_length_distribution():
    # Arrange
    records = [
        _plate_record("/a.jpg", "olx", "KA19TR0200", LineCount.ONE_LINE, True),  # len 10
        _plate_record("/b.jpg", "olx", "DL1CG469", LineCount.ONE_LINE, True),  # len 8
    ]

    # Act
    counts = compute_text_length_distribution(records)

    # Assert
    assert counts[10] == 1
    assert counts[8] == 1


def test_compute_char_frequency():
    # Arrange
    records = [_plate_record("/a.jpg", "olx", "AA11", LineCount.ONE_LINE, True)]

    # Act
    counts = compute_char_frequency(records)

    # Assert
    assert counts["A"] == 2
    assert counts["1"] == 2


def test_compute_confusable_incidence():
    # Arrange
    records = [_plate_record("/a.jpg", "olx", "DL08BD0001", LineCount.ONE_LINE, True)]

    # Act
    counts = compute_confusable_incidence(records)

    # Assert
    assert counts["0"] == 1
    assert counts["D"] == 1


def test_compute_source_subset_breakdown():
    # Arrange
    records = [
        _plate_record("/a.jpg", "olx", "KA19TR0200", LineCount.ONE_LINE, True),
        _plate_record("/b.jpg", "olx", "KA19TR0201", LineCount.ONE_LINE, True),
        _plate_record("/c.jpg", "video", "KA19TR0202", LineCount.ONE_LINE, True),
    ]

    # Act
    counts = compute_source_subset_breakdown(records)

    # Assert
    assert counts == {"olx": 2, "video": 1}


def test_compute_state_code_distribution():
    # Arrange
    records = [
        _plate_record("/a.jpg", "olx", "KA19TR0200", LineCount.ONE_LINE, True),
        _plate_record("/b.jpg", "olx", "KA05AB1234", LineCount.ONE_LINE, True),
        _plate_record("/c.jpg", "google", "DREAM1", LineCount.ONE_LINE, False),
    ]

    # Act
    counts = compute_state_code_distribution(records)

    # Assert
    assert counts["KA"] == 2
    assert counts["UNKNOWN"] == 1


def test_list_invalid_format_samples_respects_limit():
    # Arrange
    records = [
        _plate_record(f"/{i}.jpg", "olx", "BAD", LineCount.ONE_LINE, False) for i in range(5)
    ]

    # Act
    samples = list_invalid_format_samples(records, limit=3)

    # Assert
    assert len(samples) == 3


def test_find_duplicate_plate_texts_respects_min_count():
    # Arrange
    records = [
        _plate_record(f"/{i}.jpg", "olx", "MH47Y1124", LineCount.ONE_LINE, True) for i in range(6)
    ]
    records.append(_plate_record("/x.jpg", "olx", "UNIQUE0001", LineCount.ONE_LINE, True))

    # Act
    dupes = find_duplicate_plate_texts(records, min_count=5)

    # Assert
    assert dupes == {"MH47Y1124": 6}


def test_select_good_plate_samples_deduplicates_normalized_plate_text():
    # Arrange
    records = [
        _plate_record("/a.jpg", "olx", "KA37TR3479", LineCount.ONE_LINE, True),
        _plate_record("/b.jpg", "google", "ka-37-tr-3479", LineCount.ONE_LINE, True),
        _plate_record("/c.jpg", "video", "KA39RT3479", LineCount.ONE_LINE, True),
    ]

    # Act
    samples = select_good_plate_samples(records, n=6)

    # Assert
    assert [sample[2] for sample in samples] == ["KA37TR3479", "KA39RT3479"]


def test_select_challenging_plate_samples_deduplicates_normalized_plate_text():
    # Arrange
    records = [
        _plate_record("/a.jpg", "olx", "KA19TR0200", LineCount.TWO_LINE, True),
        _plate_record("/b.jpg", "google", "ka-19-tr-0200", LineCount.TWO_LINE, True),
        _plate_record("/c.jpg", "video", "DL10CG4693", LineCount.ONE_LINE, False),
    ]

    # Act
    samples = select_challenging_plate_samples(records, n=6)

    # Assert
    assert [sample[2] for sample in samples] == [
        "KA19TR0200 (2-line)",
        "DL10CG4693 (invalid-format)",
    ]


def test_select_challenging_plate_samples_includes_each_challenge_type():
    # Arrange: BAD also has confusable characters, so the selector must reserve
    # a different plate for the confusable-only category.
    records = [
        _plate_record("/two-line.jpg", "olx", "KA37TR3479", LineCount.TWO_LINE, True),
        _plate_record("/invalid.jpg", "google", "BAD", LineCount.ONE_LINE, False),
        _plate_record("/confusable.jpg", "video", "KA19TR0200", LineCount.ONE_LINE, True),
    ]

    # Act
    samples = select_challenging_plate_samples(records, n=6)

    # Assert
    assert [sample[2] for sample in samples] == [
        "KA37TR3479 (2-line)",
        "BAD (invalid-format)",
        "KA19TR0200 (confusable-chars)",
    ]


def test_summarize_plate_eda_includes_orphan_counts():
    # Arrange
    records = (_plate_record("/a.jpg", "olx", "KA19TR0200", LineCount.ONE_LINE, True),)
    orphans = (
        OrphanedAnnotation(
            xml_path="/missing.xml", declared_filename="missing.jpg", source_subset="video"
        ),
    )
    result = PlateDetectionOCRParseResult(records=records, orphaned_annotations=orphans)

    # Act
    summary = summarize_plate_eda(result)

    # Assert
    assert summary["n_images"] == 1
    assert summary["n_annotations"] == 1
    assert summary["n_orphaned_annotations"] == 1
    assert summary["orphaned_annotations"][0]["declared_filename"] == "missing.jpg"
