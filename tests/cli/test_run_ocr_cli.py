import csv
from pathlib import Path

import pytest
from PIL import Image

from cli.run_ocr import main
from models.fast_plate_ocr_model import FastPlateOCRSpec


@pytest.mark.parametrize(
    ("split", "expected_csv", "expected_line_type"),
    [
        (None, "val_annotations.csv", "1-line"),
        ("train", "train_annotations.csv", "2-line"),
    ],
)
def test_run_ocr_cli_uses_prepared_split(
    monkeypatch,
    tmp_path: Path,
    split: str | None,
    expected_csv: str,
    expected_line_type: str,
):
    # Arrange
    model_path = tmp_path / "ocr_model.json"
    model_path.write_text("{}", encoding="utf-8")

    dataset_dir = tmp_path / "prepared_dataset"
    image_path = dataset_dir / "val" / "plate.jpg"
    if split == "train":
        image_path = dataset_dir / "train" / "plate.jpg"
    image_path.parent.mkdir(parents=True)
    image_size = (80, 20) if split is None else (30, 20)
    Image.new("RGB", image_size, color="white").save(image_path)

    annotations_path = dataset_dir / expected_csv
    with annotations_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "plate_text"])
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(image_path.relative_to(dataset_dir)),
                "plate_text": "KA01AB1234",
            }
        )

    output_csv = tmp_path / "ocr_predictions.csv"
    predictions: list[object] = []

    monkeypatch.setattr(
        "cli.run_ocr.load_fast_plate_ocr_spec",
        lambda _path: FastPlateOCRSpec(
            model_type="fast-plate-ocr",
            device="cpu",
            keras_model_path=str(tmp_path / "best.keras"),
            plate_config_path=str(tmp_path / "plate_config.yaml"),
        ),
    )
    monkeypatch.setattr(
        "cli.run_ocr.create_fast_plate_recognizer_from_spec",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "cli.run_ocr.predict_plate_text",
        lambda _recognizer, image_array: predictions.append(image_array) or "KA01AB1234",
    )

    # Act
    argv = [
        "--model-path",
        str(model_path),
        "--prepared-dataset-dir",
        str(dataset_dir),
        "--output-csv",
        str(output_csv),
    ]
    if split is not None:
        argv.extend(["--split", split])
    exit_code = main(argv)

    # Assert
    assert exit_code == 0
    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {
            "gt_text": "KA01AB1234",
            "pred_text": "KA01AB1234",
            "line_type": expected_line_type,
        }
    ]
    assert len(predictions) == 1
    assert predictions[0].shape == (image_size[1], image_size[0], 3)
