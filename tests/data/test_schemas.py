"""Unit tests for data/schemas.py dataclasses."""

from data.schemas import BoundingBox


def test_bounding_box_aspect_ratio():
    bbox = BoundingBox(x=10, y=20, width=100, height=50)
    assert bbox.aspect_ratio == 2.0


def test_bounding_box_aspect_ratio_guards_zero_height():
    bbox = BoundingBox(x=0, y=0, width=100, height=0)
    assert bbox.aspect_ratio == 0.0


def test_bounding_box_area():
    bbox = BoundingBox(x=0, y=0, width=10, height=5)
    assert bbox.area == 50


def test_bounding_box_as_xyxy():
    bbox = BoundingBox(x=10, y=20, width=30, height=40)
    assert bbox.as_xyxy() == (10, 20, 40, 60)
