"""Unit tests for data/config.py configuration loading."""

from pathlib import Path

import pytest

from data.config import load_dataset_config


@pytest.fixture
def test_config_path():
    return Path(__file__).parents[1] / "configs" / "test_config.yaml"


def test_load_dataset_config_resolves_paths_from_yaml(test_config_path: Path):
    cfg_path = test_config_path

    cfg = load_dataset_config(config_path=cfg_path)
    root = Path("/home/ubuntu/datasets/anpr")

    assert cfg.root == root.resolve()
    assert cfg.uvh26_dir == cfg.root / "UVH-26-data" / "UVH-26-Val"
    assert cfg.uvh26_image_dirs == (
        cfg.uvh26_dir / "data" / "000",
        cfg.uvh26_dir / "data" / "001",
    )
    assert cfg.uvh26_mv_annotations == cfg.uvh26_dir / "UVH-26-MV-Val.json"
    assert cfg.uvh26_st_annotations == cfg.uvh26_dir / "UVH-26-ST-Val.json"
    assert cfg.plate_detection_ocr_dir == cfg.root / "plate_detection_ocr"
    assert len(cfg.plate_detection_ocr_sources) == 2
    assert cfg.plate_detection_ocr_sources[0].name == "olx"
    assert cfg.two_line_aspect_ratio_max == 2.2


def test_load_dataset_config_override_precedence(monkeypatch, test_config_path: Path):
    cfg_path = test_config_path

    monkeypatch.setenv("ANPR_DATA_ROOT", "/env-root")
    cfg_env = load_dataset_config(config_path=cfg_path)
    assert cfg_env.root == Path("/env-root").resolve()

    cfg_override = load_dataset_config(config_path=cfg_path, data_root_override="/override-root")
    assert cfg_override.root == Path("/override-root").resolve()
