"""Unit tests for eda/report.py figure generation and HTML/JSON rendering."""

import json

from PIL import Image

from data.schemas import BoundingBox, VehicleAnnotation, VehicleImageRecord
from eda.anomaly_detection import summarize_anomalies
from eda.report import (
    ensure_output_dirs,
    render_html_report,
    save_bar_chart,
    save_histogram,
    save_pie_chart,
    save_sample_grid,
    write_summary_json,
)
from eda.vehicle_eda import summarize_vehicle_eda


def test_ensure_output_dirs_creates_figures_subdir(tmp_path):
    # Arrange
    output_dir = tmp_path

    # Act
    figures_dir = ensure_output_dirs(output_dir)

    # Assert
    assert figures_dir == tmp_path / "figures" / "eda"
    assert figures_dir.is_dir()


def test_save_bar_chart_writes_png(tmp_path):
    # Arrange
    out = tmp_path / "bar.png"

    # Act
    save_bar_chart({"Sedan": 10, "Truck": 4}, title="t", xlabel="x", ylabel="y", path=out)

    # Assert
    assert out.exists()
    assert out.stat().st_size > 0


def test_save_histogram_writes_png(tmp_path):
    # Arrange
    out = tmp_path / "hist.png"

    # Act
    save_histogram([1.0, 2.0, 2.5, 3.0], title="t", xlabel="x", path=out)

    # Assert
    assert out.exists()
    assert out.stat().st_size > 0


def test_save_pie_chart_writes_png(tmp_path):
    # Arrange
    out = tmp_path / "pie.png"

    # Act
    save_pie_chart({"1-line": 7, "2-line": 3}, title="t", path=out)

    # Assert
    assert out.exists()
    assert out.stat().st_size > 0


def test_save_sample_grid_writes_png_and_skips_missing_files(tmp_path):
    # Arrange
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (120, 60), (50, 50, 50)).save(img_path)

    samples = [
        (str(img_path), (10.0, 10.0, 100.0, 50.0), "caption one"),
        ("/nonexistent/path.jpg", (0.0, 0.0, 10.0, 10.0), "missing"),
    ]
    out = tmp_path / "grid.png"

    # Act
    save_sample_grid(samples, title="Samples", path=out)

    # Assert
    assert out.exists()
    assert out.stat().st_size > 0


def test_save_sample_grid_no_valid_samples_writes_nothing(tmp_path):
    # Arrange
    out = tmp_path / "grid_empty.png"

    # Act
    save_sample_grid([("/nonexistent/path.jpg", (0.0, 0.0, 1.0, 1.0), "x")], title="t", path=out)

    # Assert
    assert not out.exists()


def test_write_summary_json_roundtrips(tmp_path):
    # Arrange
    out = tmp_path / "summary.json"

    # Act
    write_summary_json({"a": 1, "nested": {"b": [1, 2, 3]}}, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))

    # Assert
    assert loaded == {"a": 1, "nested": {"b": [1, 2, 3]}}


def test_render_html_report_produces_html_with_expected_content(tmp_path):
    # Arrange
    records = [
        VehicleImageRecord(
            image_id=1,
            file_name="a.png",
            file_path="/fake/a.png",
            width=1000,
            height=1000,
            annotations=(VehicleAnnotation("Sedan", BoundingBox(0, 0, 10, 10), rater="mv"),),
        )
    ]
    vehicle_summary = summarize_vehicle_eda(records)
    anomalies = summarize_anomalies([], [])

    plate_summary = {
        "n_images": 1,
        "n_annotations": 1,
        "n_orphaned_annotations": 0,
        "orphaned_annotations": [],
        "source_subset_counts": {"olx": 1},
        "line_count_distribution": {"1-line": 1},
        "line_count_by_subset": {"olx": {"1-line": 1}},
        "text_length_distribution": {10: 1},
        "state_code_distribution": {"KA": 1},
        "confusable_char_incidence": {},
        "format_validity": {
            "n_valid": 1,
            "n_invalid": 0,
            "invalid_rate": 0.0,
            "sample_invalid": [],
        },
        "duplicate_plate_texts": {},
    }

    context = {
        "two_line_aspect_ratio_max": 2.2,
        "vehicle": vehicle_summary,
        "plate": plate_summary,
        "vehicle_anomalies": anomalies,
        "plate_anomalies": anomalies,
    }
    out = tmp_path / "report.html"

    # Act
    render_html_report(context, out)

    html = out.read_text(encoding="utf-8")

    # Assert
    assert "ANPR EDA" in html
    assert "Sedan" not in html  # class distribution is rendered as an image, not inline text
    assert "orphaned annotation" not in html  # n_orphaned_annotations == 0 -> callout suppressed
    assert "figures/eda/vehicle_category_distribution.png" in html
