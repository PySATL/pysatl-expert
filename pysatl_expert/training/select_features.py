"""Select fixed HRF features from one frozen training dataset."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from pysatl_expert.models.feature_selection_contract import (
    build_selection_document,
    validate_dataset_config,
    validate_selection_document,
)
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.models.hierarchical_model import HierarchicalExpertModel
from pysatl_expert.training.commands import select_features_arguments
from pysatl_expert.training.training_data import load_training_data


logger = logging.getLogger(__name__)


def validate_run_config(
    config: object,
    family_map: dict[str, list[str]],
) -> dict[str, Any]:
    """Validate the tracked research decision before loading large datasets."""
    if not isinstance(config, dict):
        raise ValueError("Feature selection config must be a JSON object")
    stage1_count = config.get("stage1_feature_count")
    stage2_counts = config.get("stage2_feature_counts")
    expected_stage2 = {family for family, members in family_map.items() if len(members) > 1}
    if not isinstance(stage1_count, int) or stage1_count < 1:
        raise ValueError("stage1_feature_count must be positive")
    if not isinstance(stage2_counts, dict) or set(stage2_counts) != expected_stage2:
        raise ValueError("stage2_feature_counts must cover every multi-distribution family")
    if any(not isinstance(count, int) or count < 1 for count in stage2_counts.values()):
        raise ValueError("Every Stage 2 feature count must be positive")
    if config.get("stage1_missing_policy") != "allow_nan_and_report":
        raise ValueError("Stage 1 missing policy must be allow_nan_and_report")
    if config.get("stage2_missing_policy") != "complete_within_family":
        raise ValueError("Stage 2 missing policy must be complete_within_family")

    dataset = config.get("dataset")
    forest = config.get("forest")
    validate_dataset_config(dataset)
    if not isinstance(forest, dict):
        raise ValueError("forest configuration is required")
    if forest.get("random_state") != 42 or forest.get("selection_max_depth") != 15:
        raise ValueError("Forest selection must use random_state=42 and max_depth=15")
    if not isinstance(forest.get("estimators"), int) or forest["estimators"] < 1:
        raise ValueError("forest.estimators must be positive")
    return config


def build_missingness_audit(
    training: pd.DataFrame,
    targets: pd.Series,
    family_map: dict[str, list[str]],
    stage1_features: list[str],
    stage2_features: dict[str, list[str]],
) -> dict[str, Any]:
    """Record the exact missingness policy applied during feature selection."""
    columns = list(FeatureVector.FEATURE_NAMES)
    stage1_rates = training[stage1_features].isna().mean()
    stage2_audit: dict[str, Any] = {}
    for family, members in family_map.items():
        if family not in stage2_features:
            continue
        family_rows = training[targets.isin(members)]
        missing = family_rows[columns].columns[family_rows[columns].isna().any()].tolist()
        selected_rates = family_rows[stage2_features[family]].isna().mean()
        stage2_audit[family] = {
            "eligible_feature_count": len(columns) - len(missing),
            "excluded_missing_features": missing,
            "selected_missing_rates": selected_rates.to_dict(),
        }
    return {
        "stage1": {
            "eligible_feature_count": len(columns),
            "selected_missing_rates": stage1_rates.to_dict(),
        },
        "stage2": stage2_audit,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    select_features_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    run(build_parser().parse_args(argv))


def run(args: argparse.Namespace) -> None:
    family_map = json.loads(args.families.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dataset is not None:
        config["dataset"]["path"] = str(args.dataset.resolve())
    select(
        config=config,
        family_map=family_map,
        output_path=args.output,
        workers=args.workers,
        overwrite=args.overwrite,
    )


def select(
    *,
    config: dict[str, Any],
    family_map: dict[str, list[str]],
    output_path: Path,
    workers: int,
    overwrite: bool = False,
) -> None:
    """Select features on the training partition and write the handoff document."""
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists: {output_path}; pass --overwrite to replace it"
        )
    validate_run_config(config, family_map)
    dataset_config = dict(config["dataset"])
    dataset_path = Path(dataset_config["path"]).resolve()
    dataset_config["path"] = str(dataset_path)
    logger.info(
        "Approved selection: Stage 1=%d; Stage 2=%s; dataset=%s",
        config["stage1_feature_count"],
        config["stage2_feature_counts"],
        dataset_path,
    )
    data = load_training_data(dataset_path, train_only=True)
    training = data.frames["train"]
    outer_test_rows = data.counts["outer_test"]
    if data.dataset_sha256:
        dataset_config["dataset_sha256"] = data.dataset_sha256
    logger.info(
        "Feature selection uses %d mixture rows; %d outer-test rows remain untouched",
        len(training),
        outer_test_rows,
    )

    targets = training.pop("Target")
    selector = HierarchicalExpertModel(family_map)
    stage1_features, stage2_features = selector.select_features(
        training,
        targets,
        n_stage1=config["stage1_feature_count"],
        n_stage2=config["stage2_feature_counts"],
        complete_stage2=True,
        n_estimators=config["forest"]["estimators"],
        n_jobs=workers,
    )
    document = build_selection_document(
        family_map=family_map,
        feature_schema=list(FeatureVector.FEATURE_NAMES),
        stage1_features=stage1_features,
        stage2_features=stage2_features,
        test_size=dataset_config.get("outer_test_size"),
        random_state=dataset_config.get("outer_seed"),
        split_counts=data.counts,
        stage1_count=config["stage1_feature_count"],
        stage2_count=config["stage2_feature_counts"],
        estimators=config["forest"]["estimators"],
        dataset_config=dataset_config,
        stage1_missing_policy=config["stage1_missing_policy"],
        stage2_missing_policy=config["stage2_missing_policy"],
    )
    document["selection_audit"] = build_missingness_audit(
        training, targets, family_map, stage1_features, stage2_features
    )
    if dataset_config["kind"] == "frozen_csv":
        document["split"].update(
            {"training_rows": len(training), "outer_test_rows": outer_test_rows}
        )
    validate_selection_document(document, family_map, list(FeatureVector.FEATURE_NAMES))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(document, output, indent=2, ensure_ascii=False)
    temporary_path.replace(output_path)
    logger.info("Selected feature contract saved to %s", output_path)


if __name__ == "__main__":
    main()
