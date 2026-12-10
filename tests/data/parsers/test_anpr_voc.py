"""Unit tests for data/parsers/anpr_voc.py against a synthetic mini-dataset."""

from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from data.schemas import LineCount


def test_parse_plate_detection_ocr_dataset_resolves_expected_record_count(
    plate_detection_ocr_config,
):
    # Arrange
    config = plate_detection_ocr_config

    # Act
    result = parse_plate_detection_ocr_dataset(config)

    # Assert
    # 4 of the 5 fixture XMLs resolve to an image; 1 is a true orphan.
    assert len(result.records) == 4


def test_parse_plate_detection_ocr_dataset_flags_orphaned_annotation(plate_detection_ocr_config):
    # Arrange
    config = plate_detection_ocr_config

    # Act
    result = parse_plate_detection_ocr_dataset(config)

    # Assert
    assert len(result.orphaned_annotations) == 1
    orphan = result.orphaned_annotations[0]
    assert orphan.declared_filename == "video1_0_MISSING.jpg"
    assert orphan.source_subset == "video"


def test_parse_plate_detection_ocr_dataset_resolves_wrong_filename_via_stem_fallback(
    plate_detection_ocr_config,
):
    # Arrange
    config = plate_detection_ocr_config

    # Act
    result = parse_plate_detection_ocr_dataset(config)
    paths = [r.file_path for r in result.records]

    # Assert
    assert any(p.endswith("ML39.jpg") for p in paths)


def test_parse_plate_detection_ocr_dataset_classifies_line_counts(plate_detection_ocr_config):
    # Arrange
    config = plate_detection_ocr_config

    # Act
    result = parse_plate_detection_ocr_dataset(config)
    by_text = {ann.plate_text: ann for record in result.records for ann in record.annotations}

    # Assert
    assert by_text["DL10CG4693"].line_count_pred == LineCount.ONE_LINE
    assert by_text["DL08BD0001"].line_count_pred == LineCount.TWO_LINE


def test_parse_plate_detection_ocr_dataset_flags_invalid_format_text(plate_detection_ocr_config):
    # Arrange
    config = plate_detection_ocr_config

    # Act
    result = parse_plate_detection_ocr_dataset(config)
    by_text = {ann.plate_text: ann for record in result.records for ann in record.annotations}

    # Assert
    assert by_text["DREAM1"].is_valid_format is False
    assert by_text["DL10CG4693"].is_valid_format is True


def test_parse_plate_detection_ocr_dataset_tags_source_subset(plate_detection_ocr_config):
    # Arrange
    config = plate_detection_ocr_config

    # Act
    result = parse_plate_detection_ocr_dataset(config)
    subsets = {record.source_subset for record in result.records}

    # Assert
    assert subsets == {"olx", "google"}
