"""Dataset path and heuristic configuration loading.

All dataset locations are driven by ``configs/dataset_paths.yaml`` plus the
``ANPR_DATA_ROOT`` environment variable override, so the exact same code runs
both on a local devcontainer checkout and inside the Docker image (where the
host dataset directory is bind-mounted to ``/data``).
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "dataset_paths.yaml"


@dataclass(frozen=True)
class PlateDetectionOCRSource:
    """A single provenance sub-folder within the plate_detection_ocr dataset."""

    name: str
    dir: str
    description: str


@dataclass(frozen=True)
class DatasetConfig:
    """Resolved, absolute dataset paths and heuristic thresholds.

    Attributes:
        root: Absolute path to the top-level ANPR datasets directory.
        uvh26_dir: Absolute path to the UVH-26-Val dataset directory.
        uvh26_image_dirs: Absolute paths to the sharded UVH-26 image folders.
        uvh26_mv_annotations: Path to the majority-vote COCO annotation file.
        uvh26_st_annotations: Path to the single-rater COCO annotation file.
        plate_detection_ocr_dir: Absolute path to the plate_detection_ocr dataset directory.
        plate_detection_ocr_sources: Provenance sub-folders making up the plate_detection_ocr
            dataset.
        two_line_aspect_ratio_max: Width/height ratio below which a plate bbox
            is heuristically classified as a 2-line (stacked) plate.
    """

    root: Path
    uvh26_dir: Path
    uvh26_image_dirs: tuple[Path, ...]
    uvh26_mv_annotations: Path
    uvh26_st_annotations: Path
    plate_detection_ocr_dir: Path
    plate_detection_ocr_sources: tuple[PlateDetectionOCRSource, ...]
    two_line_aspect_ratio_max: float


def _load_raw_config(config_path: Path = _CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_dataset_config(
    config_path: Path = _CONFIG_PATH,
    data_root_override: str | None = None,
) -> DatasetConfig:
    """Load and resolve the dataset configuration.

    Args:
        config_path: Path to the YAML configuration file.
        data_root_override: Explicit root path, takes precedence over the
            ``ANPR_DATA_ROOT`` environment variable and the YAML default.

    Returns:
        A fully resolved ``DatasetConfig`` with absolute paths.
    """
    raw = _load_raw_config(config_path)

    root = (
        Path(data_root_override or os.environ.get("ANPR_DATA_ROOT") or raw["root"])
        .expanduser()
        .resolve()
    )

    uvh26_raw = raw["uvh26"]
    uvh26_dir = root / uvh26_raw["subdir"]
    uvh26_image_dirs = tuple(uvh26_dir / d for d in uvh26_raw["images_subdirs"])

    plate_detection_ocr_raw = raw["plate_detection_ocr"]
    plate_detection_ocr_dir = root / plate_detection_ocr_raw["subdir"]
    plate_detection_ocr_sources = tuple(
        PlateDetectionOCRSource(name=s["name"], dir=s["dir"], description=s["description"])
        for s in plate_detection_ocr_raw["sources"]
    )

    return DatasetConfig(
        root=root,
        uvh26_dir=uvh26_dir,
        uvh26_image_dirs=uvh26_image_dirs,
        uvh26_mv_annotations=uvh26_dir / uvh26_raw["majority_vote_annotations"],
        uvh26_st_annotations=uvh26_dir / uvh26_raw["single_rater_annotations"],
        plate_detection_ocr_dir=plate_detection_ocr_dir,
        plate_detection_ocr_sources=plate_detection_ocr_sources,
        two_line_aspect_ratio_max=float(raw["heuristics"]["two_line_aspect_ratio_max"]),
    )
