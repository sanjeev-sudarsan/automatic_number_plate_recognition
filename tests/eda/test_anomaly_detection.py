"""Unit tests for eda/anomaly_detection.py using tmp_path-generated images."""

from PIL import Image, ImageDraw

from eda.anomaly_detection import (
    find_degenerate_boxes,
    find_duplicate_and_corrupt_images,
    summarize_anomalies,
)


def _make_image(path, size=(50, 50), color=(120, 40, 200)):
    Image.new("RGB", size, color).save(path)


def test_find_duplicate_and_corrupt_images_groups_identical_content(tmp_path):
    # Arrange
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    p3 = tmp_path / "c.jpg"
    _make_image(p1, color=(10, 10, 10))
    _make_image(p2, color=(10, 10, 10))  # identical content -> duplicate of a.jpg
    # Create a clearly different patterned image to avoid pHash collisions
    # that can happen with uniform-color images.
    with Image.new("RGB", (50, 50), (255, 255, 255)) as img:
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, 24, 49), fill=(0, 0, 0))
        img.save(p3)

    # Act
    groups, corrupt = find_duplicate_and_corrupt_images([str(p1), str(p2), str(p3)])

    # Assert
    assert len(groups) == 1
    assert set(groups[0].file_paths) == {str(p1), str(p2)}
    assert corrupt == []


def test_find_duplicate_and_corrupt_images_handles_unreadable_files_gracefully(tmp_path):
    # Arrange
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not-an-image")

    # Act
    groups, corrupt = find_duplicate_and_corrupt_images([str(bad)])

    # Assert
    assert groups == []
    assert corrupt == [str(bad)]


def test_find_duplicate_and_corrupt_images_detects_garbage_file(tmp_path):
    # Arrange
    good = tmp_path / "good.jpg"
    bad = tmp_path / "bad.jpg"
    _make_image(good)
    bad.write_bytes(b"this is definitely not a valid jpeg")

    # Act
    _, corrupt = find_duplicate_and_corrupt_images([str(good), str(bad)])

    # Assert
    assert corrupt == [str(bad)]


def test_find_degenerate_boxes_flags_non_positive_and_tiny():
    # Arrange
    boxes = [
        ("a.jpg", 100.0, 50.0),  # fine
        ("b.jpg", 0.0, 10.0),  # non-positive
        ("c.jpg", -5.0, 10.0),  # non-positive
        ("d.jpg", 3.0, 3.0),  # tiny area (9 < default min_area 16)
    ]

    # Act
    flagged = find_degenerate_boxes(boxes, min_area=16.0)
    reasons = {f.file_path: f.reason for f in flagged}

    # Assert
    assert reasons["b.jpg"] == "non_positive_dimension"
    assert reasons["c.jpg"] == "non_positive_dimension"
    assert reasons["d.jpg"] == "tiny_area"
    assert "a.jpg" not in reasons


def test_find_degenerate_boxes_flags_extreme_aspect_ratios():
    # Arrange
    boxes = [
        ("wide.jpg", 200.0, 10.0),  # aspect ratio 20.0 -> high
        ("tall.jpg", 10.0, 200.0),  # aspect ratio 0.05 -> low
        ("normal.jpg", 60.0, 20.0),  # aspect ratio 3.0 -> normal
    ]

    # Act
    flagged = find_degenerate_boxes(
        boxes,
        min_area=16.0,
        min_aspect_ratio=0.25,
        max_aspect_ratio=8.0,
    )
    reasons = {f.file_path: f.reason for f in flagged}

    # Assert
    assert reasons["wide.jpg"] == "high_aspect_ratio"
    assert reasons["tall.jpg"] == "low_aspect_ratio"
    assert "normal.jpg" not in reasons


def test_summarize_anomalies_returns_expected_keys(tmp_path):
    # Arrange
    p1 = tmp_path / "a.jpg"
    _make_image(p1)
    boxes = [("a.jpg", 100.0, 100.0), ("b.jpg", 1.0, 1.0)]

    # Act
    summary = summarize_anomalies([str(p1)], boxes)

    # Assert
    assert summary["n_images_scanned"] == 1
    assert summary["n_degenerate_boxes"] == 1
    assert "largest_duplicate_groups" in summary
    assert "corrupt_image_samples" in summary


def test_summarize_anomalies_handles_png_verify_order(tmp_path):
    # Arrange
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    _make_image(p1, color=(20, 20, 20))
    _make_image(p2, color=(20, 20, 20))
    boxes = [(str(p1), 100.0, 100.0)]

    # Act
    summary = summarize_anomalies([str(p1), str(p2)], boxes)

    # Assert
    assert summary["n_images_scanned"] == 2
    assert summary["n_corrupt_images"] == 0
