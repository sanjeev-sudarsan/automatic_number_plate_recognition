"""Shared pytest fixtures: synthetic on-disk mini-datasets.

These build tiny but structurally faithful copies of the UVH-26 (COCO) and
plate_detection_ocr (Pascal VOC) dataset layouts under ``tmp_path``, including the known
real-world edge cases documented in the parser modules (sharded image dirs,
MV/ST rater mismatch, an orphaned annotation, and a wrong-filename-but-stem-
matches annotation), so parser/EDA logic is exercised without touching the
actual mounted dataset.
"""

import json
from pathlib import Path

import pytest
from PIL import Image

from data.config import DatasetConfig, PlateDetectionOCRSource


def _make_image(
    path: Path, size: tuple[int, int] = (64, 48), color: tuple[int, int, int] = (120, 140, 160)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


@pytest.fixture
def uvh26_config(tmp_path: Path) -> DatasetConfig:
    """Build a tiny 2-shard UVH-26-Val dataset with MV + ST annotation files."""
    root = tmp_path / "datasets" / "anpr"
    uvh26_dir = root / "UVH-26-data" / "UVH-26-Val"
    shard0 = uvh26_dir / "data" / "000"
    shard1 = uvh26_dir / "data" / "001"

    _make_image(shard0 / "111.png", size=(1920, 1080))
    _make_image(shard1 / "222.png", size=(1920, 1080))

    categories = [
        {"id": 1, "name": "Sedan", "supercategory": "vehicle"},
        {"id": 2, "name": "Truck", "supercategory": "vehicle"},
    ]

    mv = {
        "info": {},
        "licenses": [],
        "images": [
            {"id": 100, "file_name": "111.png", "width": 1920, "height": 1080, "license": 1},
            {"id": 101, "file_name": "222.png", "width": 1920, "height": 1080, "license": 1},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 100,
                "category_id": 1,
                "bbox": [100, 100, 200, 100],
                "area": 20000,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 100,
                "category_id": 2,
                "bbox": [500, 500, 300, 150],
                "area": 45000,
                "iscrowd": 0,
            },
            {
                "id": 3,
                "image_id": 101,
                "category_id": 1,
                "bbox": [50, 50, 150, 80],
                "area": 12000,
                "iscrowd": 0,
            },
        ],
        "categories": categories,
    }

    # ST file uses a DIFFERENT image_id numbering for the same file_name,
    # with one box that closely overlaps an MV box (agreement case) and one
    # image (222.png) that ST did not annotate at all.
    st = {
        "info": {},
        "licenses": [],
        "images": [
            {"id": 900, "file_name": "111.png", "width": 1920, "height": 1080, "license": 1},
        ],
        "annotations": [
            {
                "id": 50,
                "image_id": 900,
                "category_id": 1,
                "bbox": [102, 98, 198, 102],
                "area": 20000,
                "iscrowd": 0,
            },
        ],
        "categories": categories,
    }

    (uvh26_dir / "UVH-26-MV-Val.json").write_text(json.dumps(mv), encoding="utf-8")
    (uvh26_dir / "UVH-26-ST-Val.json").write_text(json.dumps(st), encoding="utf-8")

    return DatasetConfig(
        root=root,
        uvh26_dir=uvh26_dir,
        uvh26_image_dirs=(shard0, shard1),
        uvh26_mv_annotations=uvh26_dir / "UVH-26-MV-Val.json",
        uvh26_st_annotations=uvh26_dir / "UVH-26-ST-Val.json",
        plate_detection_ocr_dir=root / "plate_detection_ocr",
        plate_detection_ocr_sources=(),
        two_line_aspect_ratio_max=2.2,
    )


def _write_voc_xml(
    path: Path,
    *,
    filename: str,
    plate_text: str,
    width: int,
    height: int,
    bbox: tuple[int, int, int, int],
) -> None:
    xmin, ymin, xmax, ymax = bbox
    path.write_text(
        f"""<annotation>
  <folder>image</folder>
  <filename>{filename}</filename>
  <path>C:\\fake\\path\\{filename}</path>
  <source><database>Unknown</database></source>
  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>
  <segmented>0</segmented>
  <object>
    <name>{plate_text}</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>0</difficult>
    <bndbox><xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox>
  </object>
</annotation>
""",
        encoding="utf-8",
    )


@pytest.fixture
def plate_detection_ocr_config(tmp_path: Path) -> DatasetConfig:
    """Build a tiny plate_detection_ocr (plate/OCR) dataset covering the documented edge cases:

    * a normal 1-line wide plate (olx source)
    * a square/2-line plate (google source)
    * an orphaned annotation whose declared filename does not exist (video source)
    * a wrong-declared-filename annotation that still resolves via stem fallback (olx source)
    * a format-invalid plate text (google source)
    """
    root = tmp_path / "datasets" / "anpr"
    plate_detection_ocr_dir = root / "plate_detection_ocr"

    olx_dir = plate_detection_ocr_dir / "State-wise_OLX" / "DL"
    google_dir = plate_detection_ocr_dir / "google_images"
    video_dir = plate_detection_ocr_dir / "video_images"

    # 1) Clean wide 1-line plate.
    _make_image(olx_dir / "DL1.jpg", size=(400, 300))
    _write_voc_xml(
        olx_dir / "DL1.xml",
        filename="DL1.jpg",
        plate_text="DL10CG4693",
        width=400,
        height=300,
        bbox=(50, 200, 250, 230),  # width=200, height=30 -> aspect ratio ~6.7 (1-line)
    )

    # 2) Square/2-line plate with a confusable-heavy, otherwise-valid text.
    _make_image(google_dir / "sq1.jpg", size=(300, 300))
    _write_voc_xml(
        google_dir / "sq1.xml",
        filename="sq1.jpg",
        plate_text="DL08BD0001",
        width=300,
        height=300,
        bbox=(100, 100, 150, 160),  # width=50, height=60 -> aspect ratio ~0.83 (2-line)
    )

    # 3) Orphaned annotation: declared filename does not exist anywhere.
    (video_dir).mkdir(parents=True, exist_ok=True)
    _write_voc_xml(
        video_dir / "video1_0.xml",
        filename="video1_0_MISSING.jpg",
        plate_text="MH03DV2010",
        width=541,
        height=792,
        bbox=(181, 171, 312, 206),
    )

    # 4) Wrong declared filename, but a same-stem image exists (resolved via fallback).
    _make_image(olx_dir / "ML39.jpg", size=(400, 300))
    _write_voc_xml(
        olx_dir / "ML39.xml",
        filename="NL1.jpg",  # intentionally wrong, per real-world anomaly found in dataset
        plate_text="ML07AB1234",
        width=400,
        height=300,
        bbox=(50, 200, 250, 230),
    )

    # 5) Format-invalid plate text (fancy/non-standard).
    _make_image(google_dir / "fancy1.jpg", size=(400, 300))
    _write_voc_xml(
        google_dir / "fancy1.xml",
        filename="fancy1.jpg",
        plate_text="DREAM1",
        width=400,
        height=300,
        bbox=(50, 200, 250, 230),
    )

    sources = (
        PlateDetectionOCRSource(name="olx", dir="State-wise_OLX", description="OLX listing photos"),
        PlateDetectionOCRSource(
            name="google", dir="google_images", description="Scraped stock photos"
        ),
        PlateDetectionOCRSource(
            name="video", dir="video_images", description="Toll camera frame grabs"
        ),
    )

    return DatasetConfig(
        root=root,
        uvh26_dir=root / "UVH-26-data" / "UVH-26-Val",
        uvh26_image_dirs=(),
        uvh26_mv_annotations=root / "UVH-26-data" / "UVH-26-Val" / "UVH-26-MV-Val.json",
        uvh26_st_annotations=root / "UVH-26-data" / "UVH-26-Val" / "UVH-26-ST-Val.json",
        plate_detection_ocr_dir=plate_detection_ocr_dir,
        plate_detection_ocr_sources=sources,
        two_line_aspect_ratio_max=2.2,
    )
