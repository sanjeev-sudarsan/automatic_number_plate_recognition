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

_PACKAGE_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "dataset_paths.yaml"
_WORKSPACE_CONFIG_PATH = Path.cwd() / "configs" / "dataset_paths.yaml"


def _resolve_config_path(config_path: Path | None) -> Path:
    """Resolve the dataset config path across source and installed layouts.

    Resolution order:
    1. Explicit ``config_path`` argument
    2. ``ANPR_CONFIG_PATH`` environment variable
    3. Package-relative ``../configs/dataset_paths.yaml``
    4. CWD-relative ``./configs/dataset_paths.yaml`` (Docker WORKDIR=/workspace)
    """
    candidates: list[Path] = []

    if config_path is not None:
        candidates.append(Path(config_path))

    env_config = os.environ.get("ANPR_CONFIG_PATH")
    if env_config:
        candidates.append(Path(env_config))

    candidates.extend([_PACKAGE_CONFIG_PATH, _WORKSPACE_CONFIG_PATH])

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.exists():
            return resolved

    searched = ", ".join(str(Path(c).expanduser().resolve()) for c in candidates)
    raise FileNotFoundError(f"Could not locate dataset config file. Tried: {searched}")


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


def _load_raw_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the raw YAML configuration dict before path resolution."""
    resolved_config_path = _resolve_config_path(config_path)
    with open(resolved_config_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_dataset_config(
    config_path: Path | None = None,
    data_root_override: str | None = None,
) -> DatasetConfig:
    """Load and resolve the dataset configuration.

    Args:
        config_path: Optional path to the YAML configuration file. If omitted,
            resolution falls back to ``ANPR_CONFIG_PATH``, then standard
            package/workspace defaults.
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
