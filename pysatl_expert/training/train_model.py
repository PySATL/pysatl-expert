"""Training script for 2-stage Hierarchical Expert Model."""

import argparse
import json
import logging
from pathlib import Path
from typing import cast

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from pysatl_expert.models.feature_selection_contract import validate_selection_document
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.models.hierarchical_model import HierarchicalExpertModel
from pysatl_expert.models.model_manifest import manifest_path_for, write_model_manifest
from pysatl_expert.training.commands import train_arguments
from pysatl_expert.training.training_data import load_training_data


logger = logging.getLogger(__name__)


def save_training_artifacts(
    *,
    model_path: Path,
    metrics_path: Path,
    model: HierarchicalExpertModel,
    metrics: dict[str, object],
    feature_selection: dict[str, object],
) -> dict[str, object]:
    """Atomically save model and metrics, then complete the bundle manifest."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_suffix(f"{model_path.suffix}.tmp")
    temporary_metrics_path = metrics_path.with_suffix(f"{metrics_path.suffix}.tmp")
    joblib.dump(model, temporary_model_path)
    with temporary_metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2, ensure_ascii=False)
        metrics_file.write("\n")
    temporary_model_path.replace(model_path)
    temporary_metrics_path.replace(metrics_path)
    return write_model_manifest(model_path, model, feature_selection)


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, object]:
    """Return JSON-serializable evaluation metrics for one classifier."""
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_hierarchical_stages(
    model: HierarchicalExpertModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, object]:
    """Evaluate family routing and conditional classifiers independently."""
    if model.stage1_model is None or model.stage1_features is None:
        raise RuntimeError("Hierarchical model must be fitted before evaluation")

    true_families = y_test.map(model.dist_to_family)
    predicted_families = model.stage1_model.predict(X_test[model.stage1_features])
    stage2_metrics: dict[str, dict[str, object]] = {}

    for family_name, members in model.family_map.items():
        family_mask = y_test.isin(members)
        family_target = y_test.loc[family_mask]
        if family_target.empty:
            continue
        if family_name in model.stage2_models:
            family_model = model.stage2_models[family_name]
            family_features = model.stage2_features[family_name]
            predictions = family_model.predict(X_test.loc[family_mask, family_features])
        else:
            predictions = np.repeat(members[0], len(family_target))
        stage2_metrics[family_name] = _classification_metrics(family_target, predictions)

    return {
        "stage1_family": _classification_metrics(true_families, predicted_families),
        "stage2_by_family": stage2_metrics,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    train_arguments(parser)
    return parser


def main(argv: list[str] | None = None):
    """Train HierarchicalExpertModel and evaluate accuracy on test split."""
    logging.basicConfig(level=logging.INFO)
    run(build_parser().parse_args(argv))


def run(args: argparse.Namespace) -> None:
    train(
        family_map=json.loads(args.families.read_text(encoding="utf-8")),
        features_path=args.features,
        model_path=args.output,
        metrics_path=args.metrics_output,
        workers=args.workers,
        estimators=args.estimators,
        overwrite=args.overwrite,
    )


def train(
    *,
    family_map: dict[str, list[str]],
    features_path: Path,
    model_path: Path,
    metrics_path: Path,
    workers: int,
    estimators: int,
    overwrite: bool = False,
) -> None:
    """Train, evaluate and export an HRF using a validated selection artifact."""
    manifest_path = manifest_path_for(model_path)
    for path in (model_path, metrics_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"output already exists: {path}; pass --overwrite to replace it")
    logger.info("Loading selected features from %s", features_path)
    with features_path.open(encoding="utf-8") as f:
        feature_selection = json.load(f)
    validate_selection_document(
        feature_selection,
        family_map,
        list(FeatureVector.FEATURE_NAMES),
    )
    dataset_config = feature_selection["dataset"]
    dataset_path = Path(dataset_config["path"])
    data = load_training_data(dataset_path, expected_sha256=dataset_config.get("dataset_sha256"))
    if (
        dataset_config["kind"] == "frozen_parquet"
        and data.counts != feature_selection["split"]["counts"]
    ):
        raise ValueError("Dataset split counts differ from feature selection")
    training, outer_test = data.frames["train"], data.frames["outer_test"]
    for split, frame in data.frames.items():
        if not frame["Target"].isin(training["Target"]).all():
            raise ValueError(f"Unknown target in {split}")
    X_train = training[list(FeatureVector.FEATURE_NAMES)]
    y_train = training["Target"]
    X_test = outer_test[list(FeatureVector.FEATURE_NAMES)]
    y_test = outer_test["Target"]

    logger.info(f"Dataset split: {len(X_train)} training samples, {len(X_test)} test samples.")

    metrics: dict[str, object] = {}
    metrics["run_config"] = {
        "family_map": family_map,
        "training_data": dataset_config,
        "estimators": estimators,
        "workers": workers,
        "selected_features": str(features_path),
        "stage1_feature_count": len(feature_selection["selection"]["stage1_features"]),
        "stage2_feature_count": {
            family: len(features)
            for family, features in feature_selection["selection"]["stage2_features"].items()
        },
        "split_counts": data.counts,
        **{
            key: feature_selection["split"][key]
            for key in ("test_size", "random_state")
            if key in feature_selection["split"]
        },
    }
    metrics["feature_policy"] = {
        "excluded_training_features": sorted(FeatureVector.EXCLUDED_TRAINING_FEATURES),
        "excluded_numerically_unstable_features": sorted(FeatureVector.EXCLUDED_TRAINING_FEATURES),
        "omitted_location_features": ["max", "min"],
        "training_feature_count": len(FeatureVector.FEATURE_NAMES),
        "full_schema_feature_count": len(FeatureVector.FEATURE_NAMES),
    }

    model = HierarchicalExpertModel(family_map)
    model.fit_selected(
        X_train,
        y_train,
        stage1_features=feature_selection["selection"]["stage1_features"],
        stage2_features=feature_selection["selection"]["stage2_features"],
        n_estimators=estimators,
        n_jobs=workers,
    )

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    hierarchical_metrics = _classification_metrics(y_test, y_pred)
    hierarchical_metrics["stage1_features"] = model.stage1_features
    hierarchical_metrics["stage2_features"] = model.stage2_features
    hierarchical_metrics.update(evaluate_hierarchical_stages(model, X_test, y_test))
    metrics["hierarchical_random_forest"] = hierarchical_metrics
    for split in ("val", "shift_test"):
        if split in data.frames:
            frame = data.frames[split]
            predictions = model.predict(frame[list(FeatureVector.FEATURE_NAMES)])
            metrics[split] = _classification_metrics(frame["Target"], predictions)
    stage1_metrics = cast(dict[str, object], hierarchical_metrics["stage1_family"])
    stage1_accuracy = cast(float, stage1_metrics["accuracy"])

    logger.info(f"Overall Test Accuracy: {acc * 100:.2f}%")
    logger.info(f"Stage 1 Family Accuracy: {stage1_accuracy * 100:.2f}%")
    logger.info(
        "Classification Report:\n"
        + classification_report(y_test, y_pred, digits=4, zero_division=0)
    )

    save_training_artifacts(
        model_path=model_path,
        metrics_path=metrics_path,
        model=model,
        metrics=metrics,
        feature_selection=feature_selection,
    )
    logger.info(f"Successfully saved trained model to '{model_path}'")
    logger.info(f"Evaluation metrics saved to '{metrics_path}'")
    logger.info(f"Model manifest saved to '{manifest_path}'")


if __name__ == "__main__":
    main()
