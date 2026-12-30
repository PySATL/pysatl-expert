"""Argument definitions shared by the console and individual training stages."""

import argparse
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DEFAULT_GRID_PATH = CONFIG_DIR / "generation_grid.json"
DEFAULT_STORAGE_CONNECTION = "sqlite:///training_samples.sqlite"
CONFIG_INDEX = "generation_files.txt"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def generate_arguments(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Execute generated files")
    mode.add_argument(
        "--configs-only", dest="run", action="store_false", help="Only write JSON configs"
    )
    parser.set_defaults(run=False)
    parser.add_argument("--registry", type=Path, help="Defaults to OUTPUT_DIR/registry.sqlite")
    parser.add_argument("--grid-config", type=Path, default=DEFAULT_GRID_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/generation"))
    parser.add_argument("--storage-connection", type=str, default=DEFAULT_STORAGE_CONNECTION)
    parser.add_argument("--samples-count", type=int, default=None)
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--families", type=str, nargs="+", default=None)
    parser.add_argument("--run-mode", choices=["reuse", "overwrite"], default="reuse")
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--uniform-unit-fraction", type=float, default=None)
    parser.add_argument("--include-shift-test", action="store_true")
    parser.add_argument("--ood-samples-count", type=int, default=None)


def build_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-dir", type=Path, default=Path("artifacts/generation"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dataset"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--families", type=str, nargs="+", default=None)
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--samples-count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--include-shift-test", action="store_true")
    parser.add_argument("--shift-seed", type=int, default=20260913)


def select_features_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "feature_selection.json",
    )
    parser.add_argument(
        "--families",
        type=Path,
        default=CONFIG_DIR / "domain_distribution_families.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/hrf/model/selected_features.json"),
    )
    parser.add_argument(
        "--dataset", type=Path, help="Override the frozen dataset path in the config"
    )
    parser.add_argument("--workers", type=positive_int, default=2)
    parser.add_argument("--overwrite", action="store_true")


def train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--families",
        type=Path,
        default=CONFIG_DIR / "domain_distribution_families.json",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("artifacts/hrf/model/selected_features.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/hrf/model/rf_expert_model.joblib"),
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=Path("artifacts/hrf/model/model_metrics.json"),
    )
    parser.add_argument("--estimators", type=positive_int, default=200)
    parser.add_argument("--workers", type=positive_int, default=2)
    parser.add_argument("--overwrite", action="store_true")


def pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    """Leave unspecified values unset so command-line overrides win over the config."""
    parser.add_argument("--config", type=Path, help="YAML or JSON pipeline options")
    parser.add_argument("--output-dir", type=Path, help="Artifact root (default: artifacts)")
    parser.add_argument("--grid-config", type=Path, help="JSON generation grid")
    parser.add_argument("--selection-config", type=Path, help="HRF selection settings")
    parser.add_argument("--family-map", type=Path, help="JSON mapping from groups to distributions")
    parser.add_argument("--families", nargs="+", help="Distribution names, e.g. Normal Uniform")
    parser.add_argument(
        "--sample-sizes", type=positive_int, nargs="+", help="Observations per sample"
    )
    parser.add_argument(
        "--samples-count", type=positive_int, help="Samples per distribution and size (at least 2)"
    )
    parser.add_argument("--seed", type=int, help="Generation and split seed")
    parser.add_argument("--workers", type=positive_int, help="Workers for each stage (default: 1)")
    parser.add_argument(
        "--batch-size", type=positive_int, help="Rows per feature batch (default: 128)"
    )
    parser.add_argument(
        "--estimators", type=positive_int, help="Tree count for selection and training"
    )
    parser.add_argument(
        "--include-shift-test",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Generate and evaluate the extra shift_test split",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace selection and model outputs, reusing compatible data",
    )
