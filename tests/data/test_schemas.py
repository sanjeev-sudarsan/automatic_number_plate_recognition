"""Unit tests for data/schemas.py dataclasses."""

from data.schemas import BoundingBox


def test_bounding_box_aspect_ratio():
    # Arrange
    bbox = BoundingBox(x=10, y=20, width=100, height=50)

    # Act
    result = bbox.aspect_ratio

    # Assert
    assert result == 2.0


def test_bounding_box_aspect_ratio_guards_zero_height():
    # Arrange
    bbox = BoundingBox(x=0, y=0, width=100, height=0)

    # Act
    result = bbox.aspect_ratio

    # Assert
    assert result == 0.0


def test_bounding_box_area():
    # Arrange
    bbox = BoundingBox(x=0, y=0, width=10, height=5)

    # Act
    result = bbox.area

    # Assert
    assert result == 50


def test_bounding_box_as_xyxy():
    # Arrange
    bbox = BoundingBox(x=10, y=20, width=30, height=40)

    # Act
    result = bbox.as_xyxy()

    # Assert
    assert result == (10, 20, 40, 60)
