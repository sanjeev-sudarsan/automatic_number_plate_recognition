"""fast-plate-ocr model-spec and inference helpers."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FastPlateOCRSpec:
    """Serializable artifact describing fast-plate-ocr backend selection."""

    model_type: str
    hub_ocr_model: str | None
    device: str
    onnx_model_path: str | None = None
    keras_model_path: str | None = None
    plate_config_path: str | None = None


def _validate_spec(spec: FastPlateOCRSpec) -> None:
    has_hub_model = bool(spec.hub_ocr_model)
    has_onnx_model = bool(spec.onnx_model_path) and bool(spec.plate_config_path)
    has_keras_model = bool(spec.keras_model_path) and bool(spec.plate_config_path)
    if not has_hub_model and not has_onnx_model and not has_keras_model:
        raise ValueError(
            "Invalid fast-plate-ocr spec: provide either hub_ocr_model or "
            "both onnx_model_path and plate_config_path, or both keras_model_path "
            "and plate_config_path"
        )


def save_fast_plate_ocr_spec(spec: FastPlateOCRSpec, output_path: Path) -> None:
    """Persist fast-plate-ocr backend spec to JSON artifact."""

    _validate_spec(spec)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "model_type": spec.model_type,
                "hub_ocr_model": spec.hub_ocr_model,
                "device": spec.device,
                "onnx_model_path": spec.onnx_model_path,
                "keras_model_path": spec.keras_model_path,
                "plate_config_path": spec.plate_config_path,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_fast_plate_ocr_spec(model_path: Path) -> FastPlateOCRSpec:
    """Load fast-plate-ocr backend spec from JSON artifact."""

    payload = json.loads(model_path.read_text(encoding="utf-8"))
    spec = FastPlateOCRSpec(
        model_type=str(payload.get("model_type", "fast-plate-ocr")),
        hub_ocr_model=(
            str(payload["hub_ocr_model"]) if payload.get("hub_ocr_model") is not None else None
        ),
        device=str(payload.get("device", "auto")),
        onnx_model_path=(
            str(payload["onnx_model_path"]) if payload.get("onnx_model_path") is not None else None
        ),
        keras_model_path=(
            str(payload["keras_model_path"])
            if payload.get("keras_model_path") is not None
            else None
        ),
        plate_config_path=(
            str(payload["plate_config_path"])
            if payload.get("plate_config_path") is not None
            else None
        ),
    )
    _validate_spec(spec)
    return spec


def create_fast_plate_recognizer(*, hub_ocr_model: str, device: str):
    """Construct fast-plate-ocr recognizer with requested hub model/device."""

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "fast-plate-ocr is not installed with ONNX runtime. "
            "Install with: pip install 'fast-plate-ocr[onnx]'"
        ) from error

    return LicensePlateRecognizer(hub_ocr_model=hub_ocr_model, device=device)


def create_fast_plate_recognizer_from_spec(
    spec: FastPlateOCRSpec,
    *,
    device_override: str | None = None,
):
    """Construct recognizer from either hub-model or local ONNX model spec."""

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "fast-plate-ocr is not installed with ONNX runtime. "
            "Install with: pip install 'fast-plate-ocr[onnx]'"
        ) from error

    device = device_override or spec.device
    if spec.onnx_model_path and spec.plate_config_path:
        return LicensePlateRecognizer(
            onnx_model_path=spec.onnx_model_path,
            plate_config_path=spec.plate_config_path,
            device=device,
        )
    if spec.hub_ocr_model:
        return LicensePlateRecognizer(hub_ocr_model=spec.hub_ocr_model, device=device)
    if spec.keras_model_path and spec.plate_config_path:
        raise ValueError(
            "This OCR model spec references a Keras training checkpoint only. "
            "run_ocr requires ONNX for LicensePlateRecognizer inference. "
            "Export ONNX with fast-plate-ocr export if inference is needed."
        )
    raise ValueError("Invalid fast-plate-ocr spec; no usable model source found")


def predict_plate_text(recognizer: Any, image_array) -> str:
    """Run fast-plate-ocr on one image array and return predicted plate text."""

    predictions = recognizer.run(image_array)
    if not predictions:
        return ""
    return str(getattr(predictions[0], "plate", "") or "")
