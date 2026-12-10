from pathlib import Path

from PIL import Image

from data.schemas import (
    BoundingBox,
    LineCount,
    PlateAnnotation,
    PlateImageRecord,
    VehicleAnnotation,
    VehicleImageRecord,
)
from data.yolo_export import export_plate_records_to_yolo, export_vehicle_records_to_yolo


def _make_image(path: Path, size: tuple[int, int] = (100, 50)) -> None:
    Image.new("RGB", size, (64, 64, 64)).save(path)


def test_export_vehicle_records_to_yolo_writes_expected_structure(tmp_path):
    # Arrange
    image_path = tmp_path / "vehicle.jpg"
    _make_image(image_path)

    records = [
        VehicleImageRecord(
            image_id=1,
            file_name="vehicle.jpg",
            file_path=str(image_path),
            width=100,
            height=50,
            annotations=(
                VehicleAnnotation(category="Sedan", bbox=BoundingBox(10, 10, 40, 20), rater="mv"),
            ),
        )
    ]

    # Act
    result = export_vehicle_records_to_yolo(
        records,
        output_dir=tmp_path / "training_data",
        val_ratio=0.0,
    )

    # Assert
    assert result.yaml_path.is_file()
    assert result.n_train_images == 1
    assert result.n_val_images == 0
    labels = list((result.output_dir / "labels" / "train").glob("*.txt"))
    assert len(labels) == 1
    content = labels[0].read_text(encoding="utf-8").strip()
    assert content.startswith("0 ")


def test_export_plate_records_to_yolo_writes_expected_structure(tmp_path):
    # Arrange
    image_path = tmp_path / "plate.jpg"
    _make_image(image_path)

    records = [
        PlateImageRecord(
            file_path=str(image_path),
            source_subset="olx",
            width=100,
            height=50,
            annotations=(
                PlateAnnotation(
                    plate_text="KA01AB1234",
                    bbox=BoundingBox(20, 10, 40, 20),
                    line_count_pred=LineCount.ONE_LINE,
                    is_valid_format=True,
                ),
            ),
        )
    ]

    # Act
    result = export_plate_records_to_yolo(
        records,
        output_dir=tmp_path / "training_data",
        val_ratio=0.0,
    )

    # Assert
    assert result.yaml_path.is_file()
    assert result.n_train_images == 1
    assert result.classes == ("plate",)
    labels = list((result.output_dir / "labels" / "train").glob("*.txt"))
    assert len(labels) == 1
    content = labels[0].read_text(encoding="utf-8").strip()
    assert content.startswith("0 ")
