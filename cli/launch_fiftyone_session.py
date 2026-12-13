"""Launch a FiftyOne App session for an existing dataset.

Usage:
        python scripts/launch_fiftyone_session.py --dataset_name anpr-vehicle-detection
"""

import argparse
import logging

import fiftyone as fo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for launching a FiftyOne dataset session."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_name",
        required=True,
        help="Name of an existing FiftyOne dataset to launch.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load a dataset and block on a live FiftyOne session."""
    args = _parse_args(argv)

    dataset = fo.load_dataset(args.dataset_name)

    _logger.info(f"Loaded dataset '{args.dataset_name}'")

    session = fo.launch_app(dataset=dataset)

    session.wait(-1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
