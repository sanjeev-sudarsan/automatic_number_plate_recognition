"""Image-based OCR training/inference helpers for CRNN + CTC."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from data.schemas import BoundingBox, PlateImageRecord
from models.ocr_model import (
    LightweightCRNNOCR,
    OCRCodec,
    OCRModelMetadata,
    build_ocr_model,
    save_ocr_checkpoint,
)
from train.ocr_training_config import OCRTrainingConfig


@dataclass(frozen=True)
class OCRSample:
    """One OCR training/inference sample extracted from an annotated plate."""

    file_path: str
    plate_text: str
    bbox: BoundingBox
    line_type: str


def build_ocr_samples(
    records: Iterable[PlateImageRecord],
    *,
    only_valid_format: bool,
) -> list[OCRSample]:
    """Flatten parsed OCR records into per-annotation OCR samples."""

    samples: list[OCRSample] = []
    for record in records:
        for annotation in record.annotations:
            if only_valid_format and not annotation.is_valid_format:
                continue
            samples.append(
                OCRSample(
                    file_path=record.file_path,
                    plate_text=annotation.plate_text,
                    bbox=annotation.bbox,
                    line_type=annotation.line_count_pred.value,
                )
            )
    return samples


def _crop_plate(image_path: Path, bbox: BoundingBox) -> Image.Image:
    image = Image.open(image_path).convert("L")
    width, height = image.size
    xmin = max(0, min(width - 1, int(round(bbox.x))))
    ymin = max(0, min(height - 1, int(round(bbox.y))))
    xmax = max(xmin + 1, min(width, int(round(bbox.x + bbox.width))))
    ymax = max(ymin + 1, min(height, int(round(bbox.y + bbox.height))))
    return image.crop((xmin, ymin, xmax, ymax))


def plate_image_to_tensor(
    crop: Image.Image,
    *,
    image_width: int,
    image_height: int,
) -> torch.Tensor:
    """Convert a grayscale plate crop into normalized model input tensor."""

    resized = crop.resize((image_width, image_height), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (array - 0.5) / 0.5
    return torch.from_numpy(normalized).unsqueeze(0)


def prepare_sample_tensors(
    samples: list[OCRSample],
    *,
    image_width: int,
    image_height: int,
) -> list[tuple[OCRSample, torch.Tensor]]:
    """Load/transform all OCR crops into tensors."""

    prepared: list[tuple[OCRSample, torch.Tensor]] = []
    for sample in samples:
        crop = _crop_plate(Path(sample.file_path), sample.bbox)
        prepared.append(
            (
                sample,
                plate_image_to_tensor(crop, image_width=image_width, image_height=image_height),
            )
        )
    return prepared


def sample_to_tensor(
    sample: OCRSample,
    *,
    image_width: int,
    image_height: int,
) -> torch.Tensor:
    """Prepare one OCR sample as model-ready tensor."""

    crop = _crop_plate(Path(sample.file_path), sample.bbox)
    return plate_image_to_tensor(crop, image_width=image_width, image_height=image_height)


def _resolve_device(device_config: str) -> torch.device:
    if device_config == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_config)


def _batch_iter(
    items: list[tuple[OCRSample, torch.Tensor]],
    *,
    batch_size: int,
) -> Iterable[list[tuple[OCRSample, torch.Tensor]]]:
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]


def _ctc_targets(
    batch: list[tuple[OCRSample, torch.Tensor]],
    codec: OCRCodec,
    *,
    max_label_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded_sequences = [
        codec.encode(sample.plate_text, max_length=max_label_length) for sample, _ in batch
    ]
    lengths = torch.tensor(
        [len(sequence) for sequence in encoded_sequences],
        dtype=torch.long,
        device=device,
    )
    flattened = [token for sequence in encoded_sequences for token in sequence]
    targets = torch.tensor(flattened, dtype=torch.long, device=device)
    return targets, lengths


def train_ocr_crnn_model(samples: list[OCRSample], config: OCRTrainingConfig) -> OCRModelMetadata:
    """Train a lightweight CRNN OCR model and persist checkpoint to config path."""

    if not samples:
        raise ValueError("No OCR samples available for training")

    codec = OCRCodec(config.charset)
    metadata = OCRModelMetadata(
        charset=config.charset,
        image_height=config.image_height,
        image_width=config.image_width,
        max_label_length=config.max_label_length,
    )
    model = build_ocr_model(metadata)
    device = _resolve_device(config.device)
    model.to(device)

    prepared = prepare_sample_tensors(
        samples,
        image_width=config.image_width,
        image_height=config.image_height,
    )
    prepared = [
        (sample, tensor)
        for sample, tensor in prepared
        if codec.encode(sample.plate_text, max_length=config.max_label_length)
    ]
    if not prepared:
        raise ValueError("All OCR labels are empty after charset filtering")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = torch.nn.CTCLoss(blank=codec.blank_index, zero_infinity=True)

    model.train()
    for _epoch in range(config.epochs):
        for batch in _batch_iter(prepared, batch_size=config.batch_size):
            batch_images = torch.stack([tensor for _, tensor in batch], dim=0).to(device)
            logits = model(batch_images)
            log_probs = functional.log_softmax(logits, dim=2)

            targets, target_lengths = _ctc_targets(
                batch,
                codec,
                max_label_length=config.max_label_length,
                device=device,
            )
            input_lengths = torch.full(
                size=(len(batch),),
                fill_value=logits.size(0),
                dtype=torch.long,
                device=device,
            )

            optimizer.zero_grad()
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

    save_ocr_checkpoint(model, metadata, config.model_output_path)
    return metadata


def predict_text(
    model: LightweightCRNNOCR,
    codec: OCRCodec,
    image_tensor: torch.Tensor,
    *,
    device: torch.device,
) -> str:
    """Run greedy CTC decoding for one model input tensor."""

    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor.unsqueeze(0).to(device))
        token_ids = torch.argmax(logits, dim=2).squeeze(1).tolist()
    return codec.decode_greedy(token_ids)


def resolve_inference_device(device_config: str) -> torch.device:
    """Resolve inference device from config string."""

    return _resolve_device(device_config)
