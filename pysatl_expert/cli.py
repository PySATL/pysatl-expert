import argparse
import logging
import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

import numpy as np

from pysatl_expert.app import analyze_sample, recommend_ml
from pysatl_expert.models.analysis_result import RecommendationResult
from pysatl_expert.models.model_manifest import ModelCompatibilityError as ModelCompatibilityError
from pysatl_expert.reporting.result_report import (
    ReportOptions,
    render_result_report,
    write_result_pdf,
)
from pysatl_expert.training import commands


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


class _ExpertParser(argparse.ArgumentParser):
    """Accept the original option-only form as an alias for predict."""

    def parse_args(self, args=None, namespace=None):
        tokens = sys.argv[1:] if args is None else args
        if tokens and tokens[0].startswith("-") and tokens[0] not in ("-h", "--help"):
            tokens = ["predict", *tokens]
        return super().parse_args(tokens, namespace)


def _prediction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, default=Path("sample.csv"))
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to a trusted joblib model with an adjacent manifest",
    )
    parser.add_argument("--output", type=Path, default=Path("output/report.pdf"))
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--skip-header-rows", type=_non_negative_int, default=0)
    parser.add_argument("--bootstraps", type=_non_negative_int, default=0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--pdf-mode", choices=("summary", "full"), default="summary")


_TRAINING: dict[str, tuple[str, Callable[[argparse.ArgumentParser], None], str]] = {
    "generate": (
        "generate_experiment_configs",
        commands.generate_arguments,
        "Generate labelled samples",
    ),
    "build-dataset": (
        "build_feature_dataset",
        commands.build_dataset_arguments,
        "Build Parquet features",
    ),
    "select-features": (
        "select_features",
        commands.select_features_arguments,
        "Select HRF features",
    ),
    "train": ("train_model", commands.train_arguments, "Train an HRF from selected features"),
    "train-pipeline": ("pipeline", commands.pipeline_arguments, "Run all four training stages"),
}


def build_parser() -> argparse.ArgumentParser:
    """Register commands without importing optional generation or Parquet libraries."""
    parser = _ExpertParser(
        prog="pysatl-expert", description="Analyze samples and train distribution classifiers."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, configure, description) in _TRAINING.items():
        stage = sub.add_parser(name, help=description, description=description)
        configure(stage)
        if name == "generate":
            stage.set_defaults(run=True)
    _prediction_arguments(sub.add_parser("predict", help="Recommend a distribution and save a PDF"))
    analysis = sub.add_parser("analyze", help="Compute fitted parameters and raw statistics")
    analysis.add_argument("--input", type=Path, default=Path("sample.csv"))
    analysis.add_argument("--delimiter", default=",")
    analysis.add_argument("--skip-header-rows", type=_non_negative_int, default=0)
    analysis.add_argument("--distributions", nargs="+", required=True)
    analysis.add_argument("--statistics", nargs="+", required=True)
    return parser


def _run_training(args: argparse.Namespace) -> None:
    module_name = _TRAINING[args.command][0]
    try:
        module = import_module(f"pysatl_expert.training.{module_name}")
        module.run(args)
    except ImportError as exc:
        if args.command in {"select-features", "train"}:
            raise RuntimeError(f"{exc}. Install Parquet support with 'poetry install -E parquet'.")
        if exc.name == "pysatl_experiment.generation":
            raise RuntimeError(
                "Installed Experiment lacks the generation API. Set PYSATL_EXPERIMENT_PATH "
                "to a compatible checkout and run 'poetry run python "
                "scripts/setup_environment.py --local'."
            )
        raise RuntimeError(
            f"{exc}. Install training dependencies with 'poetry install -E training'. "
            "For generation and dataset building, install a compatible Experiment checkout "
            "with 'poetry run python scripts/setup_environment.py --local' (see CONTRIBUTING.md)."
        ) from exc


def load_sample(
    input_path: Path,
    *,
    delimiter: str = ",",
    skip_header_rows: int = 0,
) -> np.ndarray:
    """Read exactly one numeric column from a user-provided file."""
    values = np.loadtxt(input_path, delimiter=delimiter, skiprows=skip_header_rows, ndmin=2)
    if values.shape[1] != 1:
        raise ValueError("Input file must contain exactly one column of observations")
    return values[:, 0]


def main(argv: list[str] | None = None) -> RecommendationResult | None:
    """Dispatch a command, retaining the original option-only prediction form."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("pysatl_expert.training").setLevel(logging.INFO)
    args = build_parser().parse_args(argv)
    if args.command in _TRAINING:
        _run_training(args)
        return None
    if args.command == "analyze":
        sample = load_sample(
            args.input, delimiter=args.delimiter, skip_header_rows=args.skip_header_rows
        )
        analysis = analyze_sample(
            sample, distributions=args.distributions, statistics=args.statistics
        )
        print(render_result_report(analysis))
        return None
    if args.output.exists():
        raise FileExistsError(f"Report already exists; choose another --output path: {args.output}")
    sample = load_sample(
        args.input,
        delimiter=args.delimiter,
        skip_header_rows=args.skip_header_rows,
    )
    result = recommend_ml(
        sample,
        model_path=args.model,
        n_bootstraps=args.bootstraps,
        random_state=args.random_state,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_result_pdf(result, path=args.output, options=ReportOptions(detail=args.pdf_mode))
    if isinstance(result, RecommendationResult) and result.prediction:
        print(f"Distribution: {result.prediction['label']}")
    print(f"Report: {args.output}")
    return result


def entrypoint() -> int:
    """Run the console command without passing its result to ``sys.exit``."""
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(entrypoint())
