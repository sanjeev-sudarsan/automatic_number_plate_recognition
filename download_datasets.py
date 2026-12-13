#!/usr/bin/env python3
"""Standalone dataset downloader for reviewers.

Runs without installing this package, so reviewers can fetch datasets
before launching the Docker container.

Usage:
    python download_datasets.py
    python download_datasets.py --data-root /path/to/anpr
    python download_datasets.py --skip-plate
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import shutil
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger("download_datasets")

DEFAULT_DATA_ROOT = Path("../datasets/anpr_2").resolve()
DEFAULT_UVH26_SUBDIR = Path("UVH-26-data/UVH-26-Val")
DEFAULT_PLATE_SUBDIR = Path("plate_detection_ocr")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for dataset download workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help="Target root directory where datasets should be placed",
    )
    parser.add_argument("--skip-uvh26", action="store_true", help="Skip UVH-26 download")
    parser.add_argument("--skip-plate", action="store_true", help="Skip plate dataset download")
    parser.add_argument("--force", action="store_true", help="Overwrite existing targets")
    parser.add_argument(
        "--keep-downloads",
        action="store_true",
        help="Keep temporary .downloads staging directory after completion",
    )
    parser.add_argument(
        "--hf-dataset",
        default="iisc-aim/UVH-26",
        help="Hugging Face dataset repo for UVH-26",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default="saisirishan/indian-vehicle-dataset",
        help="Kaggle dataset slug for plate_detection_ocr source",
    )
    return parser.parse_args(argv)


def _dataset_present(path: Path) -> bool:
    """Return True when the target directory exists and is non-empty."""
    return path.exists() and any(path.iterdir())


def _ensure_clean_target(path: Path, *, force: bool) -> None:
    """Delete an existing target directory when forced replacement is enabled."""
    if path.exists() and force:
        shutil.rmtree(path)


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy a staged dataset tree into its final destination directory."""
    _logger.info("[copy] Copying dataset files from staging: %s -> %s", src, dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    _logger.info("[copy] Copy complete: %s", dst)


def _find_plate_source_dir(tmp_dir: Path) -> Path:
    """Find the effective plate dataset root in extracted Kaggle contents.

    Handles variable archive layouts by checking:
    1. Direct/case-insensitive folder named ``plate_detection_ocr``
    2. Any directory containing expected source subfolders
       (``State-wise_OLX``, ``google_images``, ``video_images``)
    """
    expected_subdirs = {"state-wise_olx", "google_images", "video_images"}

    def _normalized_name(path: Path) -> str:
        """Normalize a directory name for case-insensitive matching."""
        return path.name.strip().lower()

    direct_named_candidates = [
        path
        for path in tmp_dir.rglob("*")
        if path.is_dir() and _normalized_name(path) == "plate_detection_ocr"
    ]
    if direct_named_candidates:
        chosen = sorted(direct_named_candidates, key=lambda p: len(p.parts))[0]
        _logger.info("[plate] Found canonical dataset folder: %s", chosen)
        return chosen

    heuristic_candidates: list[Path] = []
    for candidate in [tmp_dir, *[p for p in tmp_dir.rglob("*") if p.is_dir()]]:
        child_names = {_normalized_name(child) for child in candidate.iterdir() if child.is_dir()}
        if len(expected_subdirs.intersection(child_names)) >= 2:
            heuristic_candidates.append(candidate)

    if heuristic_candidates:
        chosen = sorted(heuristic_candidates, key=lambda p: len(p.parts))[0]
        _logger.info(
            "[plate] Using auto-detected dataset root (heuristic match): %s",
            chosen,
        )
        return chosen

    top_level_entries = sorted(p.name for p in tmp_dir.iterdir()) if tmp_dir.exists() else []
    raise FileNotFoundError(
        "Could not locate plate dataset root in Kaggle download output. "
        "Expected a 'plate_detection_ocr' folder or a directory containing source subsets "
        "(State-wise_OLX/google_images/video_images). "
        f"Top-level extracted entries: {top_level_entries}"
    )


def _ensure_kaggle_credentials() -> None:
    """Ensure Kaggle API credentials are available for this process.

    Resolution order:
    1. Existing environment variables (KAGGLE_USERNAME, KAGGLE_KEY)
    2. ~/.kaggle/kaggle.json
    3. Interactive prompt (TTY only)
    """
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()

    if username and key:
        return

    kaggle_json_path = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json_path.exists():
        try:
            payload = json.loads(kaggle_json_path.read_text(encoding="utf-8"))
            file_username = str(payload.get("username", "")).strip()
            file_key = str(payload.get("key", "")).strip()
            if file_username and file_key:
                os.environ.setdefault("KAGGLE_USERNAME", file_username)
                os.environ.setdefault("KAGGLE_KEY", file_key)
                return
        except (json.JSONDecodeError, OSError):
            _logger.warning(
                "[plate] Could not parse %s; falling back to interactive prompt",
                kaggle_json_path,
            )

    if not sys.stdin.isatty():
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY, "
            "or create ~/.kaggle/kaggle.json before running this script."
        )

    _logger.info("[plate] Kaggle credentials not found; prompting for API token")
    username = input("Kaggle username: ").strip()
    key = getpass.getpass("Kaggle API key: ").strip()

    if not username or not key:
        raise ValueError("Kaggle username and API key are required for plate dataset download")

    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key

    save_choice = (
        input("Save credentials to ~/.kaggle/kaggle.json for future runs? [Y/n]: ").strip().lower()
    )
    if save_choice in ("", "y", "yes"):
        kaggle_json_path.parent.mkdir(parents=True, exist_ok=True)
        kaggle_json_path.write_text(
            json.dumps({"username": username, "key": key}, indent=2),
            encoding="utf-8",
        )
        os.chmod(kaggle_json_path, 0o600)
        _logger.info("[plate] Saved Kaggle credentials to %s", kaggle_json_path)


def _download_uvh26(*, target_dir: Path, hf_dataset: str, force: bool, download_root: Path) -> None:
    """Download UVH-26 from Hugging Face and copy it to the target directory."""
    if _dataset_present(target_dir) and not force:
        _logger.info("[uvh26] Target exists, skipping: %s", target_dir)
        return

    _ensure_clean_target(target_dir, force=force)

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "huggingface_hub is required for UVH-26 download. Install with: pip install "
            "huggingface_hub"
        ) from error

    tmp_dir = download_root / "uvh26_hf"
    if tmp_dir.exists() and force:
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _logger.info("[uvh26] Staging directory: %s", tmp_dir)

    _logger.info("[uvh26] Downloading dataset snapshot from Hugging Face: %s", hf_dataset)
    snapshot_download(
        repo_id=hf_dataset,
        repo_type="dataset",
        local_dir=str(tmp_dir),
        allow_patterns=[
            "UVH-26-Val/**",
            "UVH-26-data/UVH-26-Val/**",
            "**/UVH-26-MV-Val.json",
            "**/UVH-26-ST-Val.json",
        ],
    )

    candidates = [
        candidate
        for candidate in tmp_dir.rglob("UVH-26-Val")
        if candidate.is_dir() and (candidate / "data").exists()
    ]
    if not candidates:
        raise FileNotFoundError(
            "Could not locate UVH-26-Val directory in downloaded Hugging Face snapshot."
        )

    src_dir = candidates[0]
    _logger.info("[uvh26] Copying %s -> %s", src_dir, target_dir)
    _copy_tree(src_dir, target_dir)

    parent = src_dir.parent
    for annotation_name in ("UVH-26-MV-Val.json", "UVH-26-ST-Val.json"):
        src_json = parent / annotation_name
        if not src_json.exists():
            src_json = src_dir / annotation_name
        if src_json.exists():
            shutil.copy2(src_json, target_dir / annotation_name)

    if (
        not (target_dir / "UVH-26-MV-Val.json").exists()
        or not (target_dir / "UVH-26-ST-Val.json").exists()
    ):
        raise FileNotFoundError(
            "UVH-26 annotations were not found after download. "
            "Expected UVH-26-MV-Val.json and UVH-26-ST-Val.json in target directory."
        )

    _logger.info("[uvh26] Dataset ready at: %s", target_dir)


def _download_plate_dataset(
    *,
    target_dir: Path,
    kaggle_dataset: str,
    force: bool,
    download_root: Path,
) -> None:
    """Download the plate dataset from Kaggle and copy it to the target directory."""
    if _dataset_present(target_dir) and not force:
        _logger.info("[plate] Target exists, skipping: %s", target_dir)
        return

    _ensure_clean_target(target_dir, force=force)
    _ensure_kaggle_credentials()

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "kaggle is required for plate dataset download. Install with: pip install kaggle"
        ) from error

    api = KaggleApi()
    api.authenticate()

    tmp_dir = download_root / "plate_kaggle"
    if tmp_dir.exists() and force:
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _logger.info("[plate] Staging directory: %s", tmp_dir)

    _logger.info("[plate] Downloading dataset from Kaggle: %s", kaggle_dataset)
    api.dataset_download_files(
        kaggle_dataset,
        path=str(tmp_dir),
        unzip=True,
        quiet=False,
        force=force,
    )

    src_dir = _find_plate_source_dir(tmp_dir)
    _logger.info("[plate] Copying %s -> %s", src_dir, target_dir)
    _copy_tree(src_dir, target_dir)
    _logger.info("[plate] Dataset ready at: %s", target_dir)


def main(argv: list[str] | None = None) -> int:
    """Run the standalone dataset download workflow."""
    args = _parse_args(argv)

    data_root = Path(args.data_root).expanduser().resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    uvh26_dir = data_root / DEFAULT_UVH26_SUBDIR
    plate_dir = data_root / DEFAULT_PLATE_SUBDIR

    download_root = data_root / ".downloads"
    download_root.mkdir(parents=True, exist_ok=True)
    _logger.info("Temporary staging root: %s", download_root)

    workflow_succeeded = False
    try:
        if not args.skip_uvh26:
            _download_uvh26(
                target_dir=uvh26_dir,
                hf_dataset=args.hf_dataset,
                force=args.force,
                download_root=download_root,
            )

        if not args.skip_plate:
            _download_plate_dataset(
                target_dir=plate_dir,
                kaggle_dataset=args.kaggle_dataset,
                force=args.force,
                download_root=download_root,
            )

        workflow_succeeded = True
        _logger.info("Dataset download workflow complete")
        _logger.info("Dataset root: %s", data_root)
        _logger.info("UVH-26 target: %s", uvh26_dir)
        _logger.info("Plate target: %s", plate_dir)
        return 0
    finally:
        if args.keep_downloads:
            _logger.info("Keeping temporary staging root (--keep-downloads): %s", download_root)
        elif workflow_succeeded and download_root.exists():
            shutil.rmtree(download_root, ignore_errors=True)
            _logger.info("Removed temporary staging root: %s", download_root)
        elif download_root.exists():
            _logger.info(
                "Preserving temporary staging root after failure for inspection: %s",
                download_root,
            )


if __name__ == "__main__":
    raise SystemExit(main())
