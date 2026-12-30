"""Orchestrate generation, Parquet extraction, feature selection and HRF training."""

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt
from pysatl_experiment.service.configuration import ConfigLoader

from pysatl_expert.models.model_manifest import manifest_path_for, verify_model_manifest
from pysatl_expert.training.build_feature_dataset import (
    DISTRIBUTION_TO_TARGET,
    build_feature_dataset,
)
from pysatl_expert.training.commands import CONFIG_DIR, DEFAULT_GRID_PATH
from pysatl_expert.training.generate_experiment_configs import generate_configs, run_configs
from pysatl_expert.training.select_features import select, validate_run_config
from pysatl_expert.training.train_model import train


class PipelineOptions(BaseModel):
    """Paths supplied in a config are resolved relative to that file."""

    model_config = ConfigDict(extra="forbid")
    output_dir: Path = Path("artifacts")
    grid_config: Path = DEFAULT_GRID_PATH
    selection_config: Path = CONFIG_DIR / "feature_selection.json"
    family_map: Path = CONFIG_DIR / "domain_distribution_families.json"
    families: list[str] | None = None
    samples_count: StrictInt | None = Field(default=None, ge=2)
    sample_sizes: list[StrictInt] | None = None
    seed: StrictInt = Field(default=20260912, ge=0)
    workers: StrictInt = Field(default=1, ge=1)
    batch_size: StrictInt = Field(default=128, ge=1)
    estimators: StrictInt | None = Field(default=None, ge=1)
    include_shift_test: StrictBool = False


def _options(args: argparse.Namespace) -> PipelineOptions:
    settings: dict[str, Any] = {}
    if args.config:
        settings = ConfigLoader().load(args.config).raw.to_dict()
        for key in ("output_dir", "grid_config", "selection_config", "family_map"):
            if key in settings and isinstance(settings[key], str):
                settings[key] = args.config.resolve().parent / settings[key]
    for key in PipelineOptions.model_fields:
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    return PipelineOptions.model_validate(settings)


def _plan(options: PipelineOptions, dataset: Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    grid = json.loads(options.grid_config.read_text(encoding="utf-8"))
    count = options.samples_count or grid["default_samples_count"]
    if count < 2:
        raise ValueError("At least two samples per cell are required for train and outer_test")
    names = list(grid["families"]) if options.families is None else options.families
    if len(set(names)) < 2 or len(set(names)) != len(names):
        raise ValueError("Specify at least two distinct distributions without duplicates")
    for name in names:
        spec = grid["families"].get(name)
        if not spec or DISTRIBUTION_TO_TARGET.get(spec["distribution"]) != name:
            raise ValueError(f"Unknown or inconsistent distribution: {name}")
    mapping = json.loads(options.family_map.read_text(encoding="utf-8"))
    groups = {k: [v for v in members if v in names] for k, members in mapping.items()}
    groups = {k: members for k, members in groups.items() if members}
    if sorted(v for members in groups.values() for v in members) != sorted(names):
        raise ValueError("Each distribution must occur exactly once in the family map")
    config = json.loads(options.selection_config.read_text(encoding="utf-8"))
    config["dataset"] = {"kind": "frozen_parquet", "path": str(dataset)}
    config["stage2_feature_counts"] = {
        k: budget
        for k, budget in config["stage2_feature_counts"].items()
        if len(groups.get(k, [])) > 1
    }
    if options.estimators:
        config["forest"]["estimators"] = options.estimators
    return groups, validate_run_config(config, groups)


def run(args: argparse.Namespace) -> None:
    """Run all four stages in one output directory."""
    options = _options(args)
    root = options.output_dir.resolve()
    generation = root / "generation"
    dataset_dir = root / "dataset"
    model_dir = root / "hrf" / "model"
    features = model_dir / "selected_features.json"
    model = model_dir / "rf_expert_model.joblib"
    metrics = model_dir / "model_metrics.json"
    for path in (features, model, manifest_path_for(model), metrics):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists. Use --overwrite or another --output-dir")
    groups, config = _plan(options, dataset_dir / "dataset.parquet")
    print("[1/4] Generating labelled samples", flush=True)
    paths = generate_configs(
        grid_path=options.grid_config,
        output_dir=generation,
        families=options.families,
        samples_count=options.samples_count,
        sample_sizes=options.sample_sizes,
        seed=options.seed,
        workers=options.workers,
        include_shift_test=options.include_shift_test,
    )
    run_configs(paths, registry_path=generation / "registry.sqlite")
    print("[2/4] Building Parquet features", flush=True)
    dataset = build_feature_dataset(
        config_dir=generation,
        output_dir=dataset_dir,
        workers=options.workers,
        batch_size=options.batch_size,
        seed=options.seed,
        include_shift_test=options.include_shift_test,
    )
    print("[3/4] Selecting features", flush=True)
    select(
        config=config,
        family_map=groups,
        output_path=features,
        workers=options.workers,
        overwrite=args.overwrite,
    )
    print("[4/4] Training and evaluating the hierarchical Random Forest", flush=True)
    train(
        family_map=groups,
        features_path=features,
        model_path=model,
        metrics_path=metrics,
        workers=options.workers,
        estimators=options.estimators or 200,
        overwrite=args.overwrite,
    )
    verify_model_manifest(model)
    print(
        f"Dataset: {dataset}\nModel: {model}\n"
        f"Manifest: {manifest_path_for(model)}\nMetrics: {metrics}"
    )
