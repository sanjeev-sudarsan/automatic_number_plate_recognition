from pathlib import Path

import torch

from models.ocr_model import (
    OCRCodec,
    OCRModelMetadata,
    build_ocr_model,
    load_ocr_checkpoint,
    save_ocr_checkpoint,
)


def test_ocr_codec_encode_decode_greedy():
    # Arrange
    codec = OCRCodec("ABC123")

    # Act
    encoded = codec.encode("AB12", max_length=10)
    decoded = codec.decode_greedy([1, 1, 0, 2, 0, 4, 5])

    # Assert
    assert encoded == [1, 2, 4, 5]
    assert decoded == "AB12"


def test_save_and_load_ocr_checkpoint_round_trip(tmp_path: Path):
    # Arrange
    metadata = OCRModelMetadata(
        charset="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        image_height=32,
        image_width=128,
        max_label_length=12,
    )
    model = build_ocr_model(metadata)
    checkpoint_path = tmp_path / "ocr_model.pt"

    for parameter in model.parameters():
        parameter.data.zero_()

    # Act
    save_ocr_checkpoint(model, metadata, checkpoint_path)
    loaded_model, loaded_metadata = load_ocr_checkpoint(checkpoint_path)

    # Assert
    assert loaded_metadata.charset == metadata.charset
    assert loaded_metadata.image_width == metadata.image_width
    assert loaded_metadata.image_height == metadata.image_height
    with torch.inference_mode():
        output = loaded_model(torch.zeros((1, 1, 32, 128), dtype=torch.float32))
    assert output.shape[1] == 1
