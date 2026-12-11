"""Lightweight OCR model primitives for plate-text recognition.

This module implements a compact CRNN + CTC stack intended as a baseline
for ANPR OCR.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn


@dataclass(frozen=True)
class OCRModelMetadata:
    """Metadata required to run OCR inference consistently."""

    charset: str
    image_height: int
    image_width: int
    max_label_length: int
    model_type: str = "crnn-ctc"


class OCRCodec:
    """Character codec for CTC training/inference with greedy decoding."""

    def __init__(self, charset: str):
        if not charset:
            raise ValueError("charset must not be empty")

        self.charset = charset
        self.blank_index = 0
        self.char_to_index = {char: idx + 1 for idx, char in enumerate(charset)}
        self.index_to_char = {idx + 1: char for idx, char in enumerate(charset)}

    @property
    def num_classes(self) -> int:
        return len(self.charset) + 1

    def encode(self, text: str, *, max_length: int) -> list[int]:
        normalized = text.strip().upper()
        encoded = [self.char_to_index[char] for char in normalized if char in self.char_to_index]
        return encoded[:max_length]

    def decode_greedy(self, time_steps: list[int]) -> str:
        output: list[str] = []
        previous = self.blank_index
        for token in time_steps:
            if token != self.blank_index and token != previous:
                output.append(self.index_to_char.get(token, ""))
            previous = token
        return "".join(output)


class LightweightCRNNOCR(nn.Module):
    """Compact convolutional-recurrent OCR model."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
        )
        self.sequence_model = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            bidirectional=True,
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feature_map = self.features(images)
        if feature_map.size(2) != 1:
            raise ValueError(f"Expected collapsed feature height 1, got {feature_map.size(2)}")

        sequence = feature_map.squeeze(2).permute(2, 0, 1)
        sequence, _ = self.sequence_model(sequence)
        logits = self.classifier(sequence)
        return logits


def build_ocr_model(metadata: OCRModelMetadata) -> LightweightCRNNOCR:
    """Construct OCR model from saved metadata."""

    codec = OCRCodec(metadata.charset)
    return LightweightCRNNOCR(num_classes=codec.num_classes)


def save_ocr_checkpoint(
    model: LightweightCRNNOCR,
    metadata: OCRModelMetadata,
    output_path: Path,
) -> None:
    """Save OCR model weights and metadata to one checkpoint file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "metadata": {
                "charset": metadata.charset,
                "image_height": metadata.image_height,
                "image_width": metadata.image_width,
                "max_label_length": metadata.max_label_length,
                "model_type": metadata.model_type,
            },
        },
        output_path,
    )


def load_ocr_checkpoint(checkpoint_path: Path) -> tuple[LightweightCRNNOCR, OCRModelMetadata]:
    """Load OCR checkpoint and instantiate corresponding model."""

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata_dict = payload["metadata"]
    metadata = OCRModelMetadata(
        charset=str(metadata_dict["charset"]),
        image_height=int(metadata_dict["image_height"]),
        image_width=int(metadata_dict["image_width"]),
        max_label_length=int(metadata_dict["max_label_length"]),
        model_type=str(metadata_dict.get("model_type", "crnn-ctc")),
    )
    model = build_ocr_model(metadata)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, metadata
