"""Unit tests for data/parsers/uvh26_coco.py against a synthetic mini-dataset."""

from data.parsers.uvh26_coco import build_filename_index, parse_uvh26_dataset


def test_build_filename_index_covers_both_shards(uvh26_config):
    # Arrange
    image_dirs = uvh26_config.uvh26_image_dirs

    # Act
    index = build_filename_index(image_dirs)

    # Assert
    assert set(index.keys()) == {"111.png", "222.png"}


def test_parse_uvh26_dataset_returns_one_record_per_mv_image(uvh26_config):
    # Arrange
    config = uvh26_config

    # Act
    records = parse_uvh26_dataset(config)
    assert len(records) == 2
    file_names = {r.file_name for r in records}

    # Assert
    assert file_names == {"111.png", "222.png"}


def test_parse_uvh26_dataset_resolves_file_paths(uvh26_config):
    # Arrange
    config = uvh26_config

    # Act
    records = parse_uvh26_dataset(config)

    # Assert
    for record in records:
        assert record.file_path, f"{record.file_name} should resolve to a path"
        assert record.file_path.endswith(record.file_name)


def test_parse_uvh26_dataset_mv_annotations_have_correct_categories(uvh26_config):
    # Arrange
    config = uvh26_config

    # Act
    records = {r.file_name: r for r in parse_uvh26_dataset(config)}
    record_111 = records["111.png"]
    mv_categories = sorted(a.category for a in record_111.annotations if a.rater == "mv")

    # Assert
    assert mv_categories == ["Sedan", "Truck"]


def test_parse_uvh26_dataset_attaches_st_annotations_by_filename(uvh26_config):
    # Arrange
    config = uvh26_config

    # Act
    records = {r.file_name: r for r in parse_uvh26_dataset(config)}

    # Assert
    # 111.png has both MV and ST annotations (ST uses a different image_id).
    record_111 = records["111.png"]
    st_annotations = [a for a in record_111.annotations if a.rater == "st"]
    assert len(st_annotations) == 1
    assert st_annotations[0].category == "Sedan"

    # 222.png has no ST annotations at all.
    record_222 = records["222.png"]
    assert all(a.rater == "mv" for a in record_222.annotations)
