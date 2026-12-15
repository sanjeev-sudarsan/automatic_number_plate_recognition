"""Static HTML + JSON report generation for the ANPR EDA pipeline.

Produces a self-contained ``reports/eda_report.html`` (embedding matplotlib
PNG figures) plus a machine-readable ``reports/eda_summary.json``, so the
EDA results are reviewable without needing to launch the interactive
FiftyOne App (which remains available as an optional secondary view - see
``python -m cli.build_fiftyone_datasets --dataset all``).
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

# sets Matplotlib's rendering engine to Anti-Grain Geometry (Agg), a non-interactive backend used
#  for saving plots directly to files without opening a GUI window
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from jinja2 import Environment, FileSystemLoader, TemplateNotFound, select_autoescape
from PIL import Image, ImageDraw

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def ensure_output_dirs(output_dir: Path) -> Path:
    """Create ``output_dir/figures/eda`` if needed and return its path."""
    figures_dir = output_dir / "figures" / "eda"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def save_bar_chart(
    counts: dict[str, int],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    top_n: int | None = None,
    horizontal: bool = False,
) -> None:
    """Render and save a bar chart from a label -> count mapping."""
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    if top_n:
        items = items[:top_n]
    labels = [str(k) for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(labels)) if horizontal else 5))
    if horizontal:
        ax.barh(labels[::-1], values[::-1], color="#3B6FB6")
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
    else:
        ax.bar(labels, values, color="#3B6FB6")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.xticks(rotation=45, ha="right")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_histogram(
    values: list[float],
    *,
    title: str,
    xlabel: str,
    path: Path,
    bins: int | range | list[float] = 30,
) -> None:
    """Render and save a histogram of numeric values."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=bins, color="#3B6FB6", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_pie_chart(counts: dict[str, int], *, title: str, path: Path) -> None:
    """Render and save a pie chart from a label -> count mapping."""
    labels = list(counts.keys())
    values = list(counts.values())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        colors=["#3B6FB6", "#E67E22", "#2ECC71", "#9B59B6"],
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_sample_grid(
    samples: list[tuple[str, tuple[float, float, float, float], str]],
    *,
    title: str,
    path: Path,
    n_cols: int = 3,
    thumb_size: int = 260,
) -> None:
    """Render a grid of images with their bounding box overlaid, plus a caption.

    Args:
        samples: ``(file_path, (xmin, ymin, xmax, ymax), caption)`` triples.
        title: Figure suptitle.
        path: Output PNG path.
        n_cols: Number of grid columns.
        thumb_size: Max thumbnail edge length in pixels.
    """
    valid_samples = []
    for file_path, bbox, caption in samples:
        try:
            with Image.open(file_path) as img:
                img = img.convert("RGB").copy()
        except (OSError, FileNotFoundError):
            continue
        draw = ImageDraw.Draw(img)
        draw.rectangle(bbox, outline=(230, 30, 30), width=max(2, img.width // 200))
        img.thumbnail((thumb_size, thumb_size))
        valid_samples.append((img, caption))

    if not valid_samples:
        return

    n_rows = (len(valid_samples) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.2, n_rows * 3.2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (img, caption) in zip(axes, valid_samples, strict=False):
        ax.imshow(img)
        ax.set_title(caption, fontsize=8)
        ax.axis("off")
    for ax in axes[len(valid_samples) :]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    """Write the full EDA summary as pretty-printed JSON."""
    output_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


def render_html_report(context: dict[str, Any], output_path: Path) -> None:
    """Render the Jinja2 HTML report template to ``output_path``.

    Args:
        context: Template variables (see ``templates/report.html.j2``).
        output_path: Destination ``.html`` file path.
    """
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    try:
        template = env.get_template("report.html.j2")
    except TemplateNotFound as exc:
        raise FileNotFoundError(
            "Required report template 'report.html.j2' was not found. "
            f"Expected under: {_TEMPLATE_DIR}"
        ) from exc
    output_path.write_text(template.render(**context), encoding="utf-8")
