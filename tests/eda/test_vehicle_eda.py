"""Unit tests for eda/vehicle_eda.py using small in-memory synthetic records."""

from data.schemas import BoundingBox, VehicleAnnotation, VehicleImageRecord
from eda.vehicle_eda import (
    compute_bbox_stats,
    compute_category_distribution,
    compute_mv_st_agreement,
    compute_vehicles_per_image,
    summarize_vehicle_eda,
)


def _record(image_id, file_name, annotations, width=1000, height=1000, file_path="/fake/path.png"):
    return VehicleImageRecord(
        image_id=image_id,
        file_name=file_name,
        file_path=file_path,
        width=width,
        height=height,
        annotations=tuple(annotations),
    )


def test_compute_category_distribution_counts_only_requested_rater():
    # Arrange
    records = [
        _record(
            1,
            "a.png",
            [
                VehicleAnnotation("Sedan", BoundingBox(0, 0, 10, 10), rater="mv"),
                VehicleAnnotation("Truck", BoundingBox(0, 0, 10, 10), rater="mv"),
                VehicleAnnotation("Sedan", BoundingBox(0, 0, 10, 10), rater="st"),
            ],
        )
    ]

    # Act
    mv_counts = compute_category_distribution(records, rater="mv")

    # Assert
    assert mv_counts == {"Sedan": 1, "Truck": 1}

    # Act
    st_counts = compute_category_distribution(records, rater="st")

    # Assert
    assert st_counts == {"Sedan": 1}


def test_compute_bbox_stats_computes_relative_area():
    # Arrange
    records = [
        _record(
            1,
            "a.png",
            [VehicleAnnotation("Sedan", BoundingBox(0, 0, 100, 50), rater="mv")],
            width=1000,
            height=500,
        )
    ]

    # Act
    stats = compute_bbox_stats(records, rater="mv")

    # Assert
    assert len(stats) == 1
    assert stats[0].area == 5000
    assert stats[0].relative_area == 5000 / (1000 * 500)
    assert stats[0].aspect_ratio == 2.0


def test_compute_vehicles_per_image():
    # Arrange
    records = [
        _record(1, "a.png", [VehicleAnnotation("Sedan", BoundingBox(0, 0, 1, 1), rater="mv")] * 3),
        _record(2, "b.png", []),
    ]

    # Act
    counts = compute_vehicles_per_image(records, rater="mv")

    # Assert
    assert counts == [3, 0]


def test_compute_mv_st_agreement_matches_overlapping_boxes():
    # Arrange
    records = [
        _record(
            1,
            "a.png",
            [
                VehicleAnnotation("Sedan", BoundingBox(100, 100, 200, 100), rater="mv"),
                VehicleAnnotation(
                    "Sedan", BoundingBox(102, 98, 198, 102), rater="st"
                ),  # near-identical -> match
            ],
        ),
        _record(
            2,
            "b.png",
            [
                VehicleAnnotation("Truck", BoundingBox(0, 0, 100, 100), rater="mv"),
                VehicleAnnotation(
                    "Sedan", BoundingBox(500, 500, 100, 100), rater="st"
                ),  # no overlap -> no match
            ],
        ),
    ]

    # Act
    agreement = compute_mv_st_agreement(records, iou_threshold=0.5)

    # Assert
    assert len(agreement) == 2
    a1, a2 = agreement
    assert a1.n_matched == 1
    assert a1.n_category_mismatch == 0
    assert a2.n_matched == 0
    assert a2.n_category_mismatch == 0  # IoU too low to even count as a category mismatch


def test_compute_mv_st_agreement_detects_category_mismatch():
    # Arrange
    records = [
        _record(
            1,
            "a.png",
            [
                VehicleAnnotation("Sedan", BoundingBox(100, 100, 200, 100), rater="mv"),
                VehicleAnnotation(
                    "Truck", BoundingBox(100, 100, 200, 100), rater="st"
                ),  # same box, diff category
            ],
        ),
    ]

    # Act
    agreement = compute_mv_st_agreement(records, iou_threshold=0.5)

    # Assert
    assert agreement[0].n_matched == 0
    assert agreement[0].n_category_mismatch == 1


def test_summarize_vehicle_eda_has_expected_top_level_keys():
    # Arrange
    records = [
        _record(1, "a.png", [VehicleAnnotation("Sedan", BoundingBox(0, 0, 10, 10), rater="mv")]),
    ]

    # Act
    summary = summarize_vehicle_eda(records)

    # Assert
    assert summary["n_images"] == 1
    assert summary["n_annotations_mv"] == 1
    assert "category_counts" in summary
    assert "vehicles_per_image" in summary
    assert "mv_st_annotation_agreement" in summary
