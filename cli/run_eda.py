"""CLI entrypoint for the ANPR EDA pipeline.

Usage:
    python scripts/run_eda.py --dataset all
    python scripts/run_eda.py --dataset vehicle
    python scripts/run_eda.py --dataset plate --data-root /data

This orchestrates: parse -> compute EDA summaries -> render figures -> write
the HTML/JSON report. See README.md for details.
"""

import argparse
import logging
import time
from pathlib import Path

from data.config import load_dataset_config
from data.parsers.anpr_voc import parse_plate_detection_ocr_dataset
from data.parsers.uvh26_coco import parse_uvh26_dataset
from eda import report as report_mod
from eda.anomaly_detection import summarize_anomalies
from eda.plate_eda import (
    select_challenging_plate_samples,
    select_good_plate_samples,
    summarize_plate_eda,
)
from eda.vehicle_eda import select_vehicle_sample_grid, summarize_vehicle_eda

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parents[1]
"""Root of the project, used for default output directory if not overridden by CLI args."""


def _default_vehicle_summary() -> dict:
    """Return an empty vehicle summary payload with the expected schema."""
    return {
        "n_images": 0,
        "n_annotations_mv": 0,
        "category_counts": {},
        "vehicles_per_image": {"min": 0, "max": 0, "mean": 0.0},
        "bbox_aspect_ratio": {"min": 0.0, "max": 0.0},
        "mv_st_annotation_agreement": {
            "n_images_with_st_overlap": 0,
            "n_st_annotations": 0,
            "n_matched_same_category": 0,
            "n_matched_category_mismatch": 0,
            "category_agreement_rate": None,
        },
    }


def _default_plate_summary() -> dict:
    """Return an empty plate summary payload with the expected schema."""
    return {
        "n_images": 0,
        "n_annotations": 0,
        "n_orphaned_annotations": 0,
        "orphaned_annotations": [],
        "source_subset_counts": {},
        "line_count_distribution": {},
        "line_count_by_subset": {},
        "text_length_distribution": {},
        "state_code_distribution": {},
        "confusable_char_incidence": {},
        "format_validity": {
            "n_valid": 0,
            "n_invalid": 0,
            "invalid_rate": 0.0,
            "sample_invalid": [],
        },
        "duplicate_plate_texts": {},
    }


def _default_anomalies() -> dict:
    """Return an empty anomaly summary payload with the expected schema."""
    return {
        "n_images_scanned": 0,
        "n_duplicate_groups": 0,
        "n_images_in_duplicate_groups": 0,
        "largest_duplicate_groups": [],
        "n_corrupt_images": 0,
        "corrupt_image_samples": [],
        "n_degenerate_boxes": 0,
        "degenerate_box_samples": [],
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for EDA execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["vehicle", "plate", "all"],
        default="all",
        help="Which dataset(s) to process (default: all).",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override the dataset root directory (defaults to ANPR_DATA_ROOT env var "
        "or configs/dataset_paths.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "reports"),
        help="Directory to write the HTML report, JSON summary, and figures into.",
    )
    parser.add_argument(
        "--skip-image-anomaly-scan",
        action="store_true",
        help="Skip expensive duplicate/corrupt image scanning; still computes box-level anomalies.",
    )
    return parser.parse_args(argv)


def run_vehicle_pipeline(
    config,
    output_dir: Path,
    *,
    skip_image_anomaly_scan: bool,
) -> dict:
    """Run vehicle EDA, render figures, and return summary + anomaly outputs."""
    _logger.info("[vehicle] Parsing UVH-26-Val COCO annotations")
    t0 = time.time()
    records = parse_uvh26_dataset(config)
    _logger.info(f"[vehicle] Parsed {len(records)} images in {time.time() - t0:.1f}s")

    summary = summarize_vehicle_eda(records)
    _logger.info(
        f"[vehicle] EDA summary: {summary['n_annotations_mv']} MV annotations across "
        f"{summary['n_images']} images"
    )

    figures_dir = report_mod.ensure_output_dirs(output_dir)
    _logger.info(f"[vehicle] Writing figures to {figures_dir}")
    report_mod.save_bar_chart(
        summary["category_counts"],
        title="Vehicle category distribution (majority-vote)",
        xlabel="category",
        ylabel="count",
        path=figures_dir / "vehicle_category_distribution.png",
    )
    # Histograms are computed from raw records here (kept separate from the
    # JSON-serializable summary dict, which only stores aggregates):
    from eda.vehicle_eda import compute_bbox_stats, compute_vehicles_per_image

    vehicles_per_image = compute_vehicles_per_image(records, rater="mv")
    report_mod.save_histogram(
        vehicles_per_image,
        title="Vehicles per image",
        xlabel="# vehicles",
        path=figures_dir / "vehicle_count_histogram.png",
        bins=range(0, max(vehicles_per_image, default=1) + 2),
    )
    bbox_stats = compute_bbox_stats(records, rater="mv")
    valid_min_aspect_ratio = 0.25
    valid_max_aspect_ratio = 8.0
    valid_aspect_ratios = [
        s.aspect_ratio
        for s in bbox_stats
        if valid_min_aspect_ratio <= s.aspect_ratio <= valid_max_aspect_ratio
    ]
    report_mod.save_histogram(
        valid_aspect_ratios,
        title="Vehicle bounding box aspect ratio (width/height)",
        xlabel="aspect ratio",
        path=figures_dir / "vehicle_bbox_aspect_histogram.png",
    )
    report_mod.save_sample_grid(
        select_vehicle_sample_grid(records, n=6),
        title="Densest multi-vehicle MLFF gantry frames",
        path=figures_dir / "vehicle_sample_grid.png",
    )

    image_paths = [r.file_path for r in records if r.file_path]
    boxes = [
        (r.file_path, a.bbox.width, a.bbox.height)
        for r in records
        for a in r.annotations
        if a.rater == "mv" and r.file_path
    ]
    anomalies = summarize_anomalies(
        image_paths,
        boxes,
        min_area=64.0,
        skip_image_scan=skip_image_anomaly_scan,
    )
    _logger.info(
        f"[vehicle] Anomaly summary: {anomalies['n_duplicate_groups']} duplicate groups, "
        f"{anomalies['n_corrupt_images']} corrupt images, {anomalies['n_degenerate_boxes']} "
        "degenerate boxes"
    )

    return {"summary": summary, "anomalies": anomalies}


def run_plate_pipeline(
    config,
    output_dir: Path,
    *,
    skip_image_anomaly_scan: bool,
) -> dict:
    """Run plate EDA, render figures, and return summary + anomaly outputs."""
    _logger.info("[plate] Parsing plate_detection_ocr Pascal-VOC annotations")
    t0 = time.time()
    plate_detection_ocr_result = parse_plate_detection_ocr_dataset(config)
    _logger.info(
        f"[plate] Parsed {len(plate_detection_ocr_result.records)} images "
        f"({len(plate_detection_ocr_result.orphaned_annotations)} orphaned) "
        f"in {time.time() - t0:.1f}s"
    )

    summary = summarize_plate_eda(plate_detection_ocr_result)
    records = list(plate_detection_ocr_result.records)
    _logger.info(
        f"[plate] EDA summary: {summary['n_annotations']} annotations across {summary['n_images']} "
        "images"
    )

    figures_dir = report_mod.ensure_output_dirs(output_dir)
    _logger.info(f"[plate] Writing figures to {figures_dir}")
    report_mod.save_bar_chart(
        summary["source_subset_counts"],
        title="Images per source subset",
        xlabel="subset",
        ylabel="count",
        path=figures_dir / "plate_source_subset.png",
    )
    report_mod.save_pie_chart(
        summary["line_count_distribution"],
        title="1-line vs 2-line plates (heuristic)",
        path=figures_dir / "plate_line_count_pie.png",
    )
    report_mod.save_bar_chart(
        {
            f"{subset}:{line}": n
            for subset, counts in summary["line_count_by_subset"].items()
            for line, n in counts.items()
        },
        title="Line count by source subset",
        xlabel="subset:line_count",
        ylabel="count",
        path=figures_dir / "plate_line_count_by_subset.png",
        horizontal=True,
    )
    report_mod.save_bar_chart(
        {str(k): v for k, v in summary["text_length_distribution"].items()},
        title="Plate text length distribution",
        xlabel="character length",
        ylabel="count",
        path=figures_dir / "plate_text_length_histogram.png",
    )
    report_mod.save_bar_chart(
        summary["state_code_distribution"],
        title="State / UT code distribution",
        xlabel="state code",
        ylabel="count",
        path=figures_dir / "plate_state_code_distribution.png",
        top_n=20,
        horizontal=True,
    )
    report_mod.save_bar_chart(
        summary["confusable_char_incidence"],
        title="OCR-confusable character incidence",
        xlabel="character",
        ylabel="# plates containing it",
        path=figures_dir / "plate_confusable_chars.png",
    )
    report_mod.save_sample_grid(
        select_good_plate_samples(records, n=6),
        title="Clean samples: 1-line, valid format, no confusable chars",
        path=figures_dir / "plate_sample_grid_good.png",
    )
    report_mod.save_sample_grid(
        select_challenging_plate_samples(records, n=6),
        title="Challenging samples: 2-line / invalid format / confusable chars",
        path=figures_dir / "plate_sample_grid_challenging.png",
    )

    image_paths = [r.file_path for r in records if r.file_path]
    boxes = [
        (r.file_path, a.bbox.width, a.bbox.height)
        for r in records
        for a in r.annotations
        if r.file_path
    ]
    anomalies = summarize_anomalies(
        image_paths,
        boxes,
        min_area=64.0,
        skip_image_scan=skip_image_anomaly_scan,
    )
    _logger.info(
        f"[plate] Anomaly summary: {anomalies['n_duplicate_groups']} duplicate groups, "
        f"{anomalies['n_corrupt_images']} corrupt images, {anomalies['n_degenerate_boxes']} "
        "degenerate boxes"
    )

    return {"summary": summary, "anomalies": anomalies}


def main(argv: list[str] | None = None) -> int:
    """Run EDA for the selected dataset(s) and write report artifacts."""
    args = _parse_args(argv)
    _logger.info(f"Starting EDA pipeline for dataset={args.dataset}")
    config = load_dataset_config(data_root_override=args.data_root)
    _logger.info(f"Using dataset root: {config.root}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _logger.info(f"Writing outputs under: {output_dir}")

    vehicle_result = {"summary": _default_vehicle_summary(), "anomalies": _default_anomalies()}
    plate_result = {"summary": _default_plate_summary(), "anomalies": _default_anomalies()}

    if args.dataset in ("vehicle", "all"):
        vehicle_result = run_vehicle_pipeline(
            config,
            output_dir,
            skip_image_anomaly_scan=args.skip_image_anomaly_scan,
        )
    if args.dataset in ("plate", "all"):
        plate_result = run_plate_pipeline(
            config,
            output_dir,
            skip_image_anomaly_scan=args.skip_image_anomaly_scan,
        )

    full_summary = {
        "vehicle": vehicle_result["summary"],
        "vehicle_anomalies": vehicle_result["anomalies"],
        "plate": plate_result["summary"],
        "plate_anomalies": plate_result["anomalies"],
        "two_line_aspect_ratio_max": config.two_line_aspect_ratio_max,
    }
    report_mod.write_summary_json(full_summary, output_dir / "eda_summary.json")
    report_mod.render_html_report(full_summary, output_dir / "eda_report.html")
    _logger.info(f"Report written to {output_dir / 'eda_report.html'}")
    _logger.info(f"JSON summary written to {output_dir / 'eda_summary.json'}")

    _logger.info("Pipeline completed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
