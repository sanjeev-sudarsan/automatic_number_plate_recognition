"""fast-plate-ocr model-spec and inference helpers."""

import json
import os
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FastPlateOCRSpec:
    """Serializable artifact describing fast-plate-ocr model inference config."""

    model_type: str
    device: str
    keras_model_path: str
    plate_config_path: str


def _validate_spec(spec: FastPlateOCRSpec) -> None:
    """Validate required spec fields before serialization or loading."""
    has_keras_model = bool(spec.keras_model_path) and bool(spec.plate_config_path)
    if not has_keras_model:
        raise ValueError(
            "Invalid fast-plate-ocr spec: provide both keras_model_path and plate_config_path"
        )


def save_fast_plate_ocr_spec(spec: FastPlateOCRSpec, output_path: Path) -> None:
    """Persist fast-plate-ocr backend spec to JSON artifact."""

    _validate_spec(spec)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "model_type": spec.model_type,
                "device": spec.device,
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
    keras_model_path = payload.get("keras_model_path")
    plate_config_path = payload.get("plate_config_path")
    if not keras_model_path and payload.get("onnx_model_path"):
        raise ValueError(
            "Legacy OCR model spec format detected. "
            "Re-run OCR training to generate the current model spec."
        )
    spec = FastPlateOCRSpec(
        model_type=str(payload.get("model_type", "fast-plate-ocr")),
        device=str(payload.get("device", "auto")),
        keras_model_path=str(keras_model_path or ""),
        plate_config_path=str(plate_config_path or ""),
    )
    _validate_spec(spec)
    return spec


class _PlateRecognizer:
    """Recognizer compatible with ``predict_plate_text`` usage."""

    def __init__(
        self,
        *,
        keras_model_path: str,
        plate_config_path: str,
        device: str,
    ) -> None:
        """Load fast-plate-ocr model assets and prepare an inference backend."""
        if device == "cpu":
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

        import tensorflow as tf
        from fast_plate_ocr.inference.config import PlateConfig
        from fast_plate_ocr.train.model import layers as fpo_layers
        from keras.models import load_model

        if device == "cpu":
            with suppress(Exception):
                tf.config.set_visible_devices([], "GPU")

        self.config = PlateConfig.from_yaml(plate_config_path)
        custom_objects = {
            "AddCoords": getattr(fpo_layers, "AddCoords", None),
            "CoordConv2D": getattr(fpo_layers, "CoordConv2D", None),
            "MaxBlurPooling2D": getattr(fpo_layers, "MaxBlurPooling2D", None),
            "SqueezeExcite": getattr(fpo_layers, "SqueezeExcite", None),
            "DyT": getattr(fpo_layers, "DyT", None),
            "fast_plate_ocr>AddCoords": getattr(fpo_layers, "AddCoords", None),
            "fast_plate_ocr>CoordConv2D": getattr(fpo_layers, "CoordConv2D", None),
            "fast_plate_ocr>MaxBlurPooling2D": getattr(fpo_layers, "MaxBlurPooling2D", None),
            "fast_plate_ocr>SqueezeExcite": getattr(fpo_layers, "SqueezeExcite", None),
            "fast_plate_ocr>DyT": getattr(fpo_layers, "DyT", None),
        }
        custom_objects = {k: v for k, v in custom_objects.items() if v is not None}
        self.model = load_model(keras_model_path, compile=False, custom_objects=custom_objects)

    def run(
        self,
        source,
        return_confidence: bool = False,
        remove_pad_char: bool = True,
    ):
        """Run recognition on one source image and return decoded predictions."""
        from fast_plate_ocr.core.process import postprocess_output, preprocess_image
        from fast_plate_ocr.inference.plate_recognizer import _load_image_from_source

        x = _load_image_from_source(source, self.config)
        x = preprocess_image(x)

        raw_outputs = self.model(x, training=False)
        plate_output: np.ndarray
        region_output: np.ndarray | None = None

        if isinstance(raw_outputs, dict):
            plate_output = np.asarray(raw_outputs.get("plate"))
            region_tensor = raw_outputs.get("region")
            region_output = np.asarray(region_tensor) if region_tensor is not None else None
        elif isinstance(raw_outputs, (list, tuple)):
            plate_output = np.asarray(raw_outputs[0])
            if len(raw_outputs) > 1:
                region_output = np.asarray(raw_outputs[1])
        else:
            plate_output = np.asarray(raw_outputs)

        has_region_head = region_output is not None and self.config.has_region_recognition
        return postprocess_output(
            model_output=plate_output,
            max_plate_slots=self.config.max_plate_slots,
            model_alphabet=self.config.alphabet,
            pad_char=self.config.pad_char,
            remove_pad_char=remove_pad_char,
            return_confidence=return_confidence,
            return_region=has_region_head,
            region_output=region_output if has_region_head else None,
            region_labels=self.config.plate_regions if has_region_head else None,
        )


def create_fast_plate_recognizer(
    *,
    keras_model_path: str,
    plate_config_path: str,
    device: str,
):
    """Construct recognizer from local model/config paths."""

    return _PlateRecognizer(
        keras_model_path=keras_model_path,
        plate_config_path=plate_config_path,
        device=device,
    )


def create_fast_plate_recognizer_from_spec(
    spec: FastPlateOCRSpec,
    *,
    device_override: str | None = None,
):
    """Construct recognizer from model spec."""

    device = device_override or spec.device
    return create_fast_plate_recognizer(
        keras_model_path=spec.keras_model_path,
        plate_config_path=spec.plate_config_path,
        device=device,
    )


def predict_plate_text(recognizer: Any, image_array) -> str:
    """Run fast-plate-ocr on one image array and return predicted plate text."""

    predictions = recognizer.run(image_array)
    if not predictions:
        return ""
    return str(getattr(predictions[0], "plate", "") or "")
