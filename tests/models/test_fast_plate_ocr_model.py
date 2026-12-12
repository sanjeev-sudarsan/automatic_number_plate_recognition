from pathlib import Path

from models.fast_plate_ocr_model import (
    FastPlateOCRSpec,
    load_fast_plate_ocr_spec,
    predict_plate_text,
    save_fast_plate_ocr_spec,
)


class _FakePrediction:
    def __init__(self, plate: str):
        self.plate = plate


class _FakeRecognizer:
    def run(self, _image):
        return [_FakePrediction("KA01AB1234")]


def test_save_and_load_fast_plate_ocr_spec_round_trip(tmp_path: Path):
    # Arrange
    spec = FastPlateOCRSpec(
        model_type="fast-plate-ocr",
        hub_ocr_model=None,
        device="cpu",
        onnx_model_path=str(tmp_path / "best.onnx"),
        plate_config_path=str(tmp_path / "plate_config.yaml"),
    )
    model_path = tmp_path / "ocr_model.json"

    # Act
    save_fast_plate_ocr_spec(spec, model_path)
    loaded = load_fast_plate_ocr_spec(model_path)

    # Assert
    assert loaded == spec


def test_predict_plate_text_reads_plate_from_prediction():
    # Arrange
    recognizer = _FakeRecognizer()

    # Act
    plate_text = predict_plate_text(recognizer, image_array=[[0]])

    # Assert
    assert plate_text == "KA01AB1234"
