"""Train and compare flat tabular models across feature representations on dataset.parquet."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from pysatl_expert.models.feature_preprocessors import build_feature_preprocessor
from pysatl_expert.models.model_manifest import ModelCompatibilityError, write_model_manifest
from pysatl_expert.models.tabular_model import (
    VALID_FEATURE_REPRESENTATIONS,
    VALID_TABULAR_MODEL_TYPES,
    TabularExpertModel,
    apply_temperature_scaling,
)


MODEL_TYPES: tuple[str, ...] = ("flat_rf", "hgb", "catboost", "sgd_logloss", "mlp")
FEATURE_REPRESENTATIONS: tuple[str, ...] = ("raw", "empirical_cdf", "robust_scaled_mask")
IMPUTED_MODEL_TYPES: frozenset[str] = frozenset({"sgd_logloss", "mlp"})
METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "Target",
        "Split",
        "shift_kind",
        "true_params_json",
        "sample_seed",
        "generation_run_id",
        "sample_index",
    }
)
TEMPERATURE_BOUNDS: tuple[float, float] = (0.05, 20.0)
ECE_BINS: int = 15
HASH_CHUNK_BYTES: int = 1024 * 1024

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "model_type",
    "feature_representation",
    "status",
    "error",
    "temperature",
    "val_log_loss_uncalibrated",
    "val_log_loss",
    "val_ece_uncalibrated",
    "val_ece",
    "outer_accuracy",
    "outer_top3_accuracy",
    "outer_macro_f1",
    "outer_log_loss_uncalibrated",
    "outer_log_loss",
    "outer_brier_uncalibrated",
    "outer_brier",
    "outer_ece_uncalibrated",
    "outer_ece",
    "outer_mrr",
    "outer_mean_true_rank",
    "shift_accuracy",
    "shift_top3_accuracy",
    "shift_macro_f1",
    "shift_log_loss_uncalibrated",
    "shift_log_loss",
    "shift_brier",
    "shift_ece",
    "shift_mrr",
    "shift_mean_true_rank",
    "fit_seconds",
    "predict_outer_seconds",
    "model_size_bytes",
)


@dataclass(frozen=True)
class SplitData:
    """Features, status codes, targets, and slice metadata for one dataset split."""

    X: np.ndarray
    status_codes: np.ndarray
    y: np.ndarray
    y_idx: np.ndarray
    shift_kind: np.ndarray
    sample_size: np.ndarray | None


@dataclass(frozen=True)
class ExperimentDataset:
    """Validated Parquet dataset split into train, val, outer_test, and optional shift_test."""

    dataset_path: Path
    dataset_sha256: str
    feature_names: tuple[str, ...]
    classes: tuple[str, ...]
    train: SplitData
    val: SplitData
    outer_test: SplitData
    shift_test: SplitData | None


def load_experiment_dataset(dataset_path: Path) -> ExperimentDataset:
    """Load dataset.parquet, validate schema/splits/labels, and compute chunked SHA-256."""
    # 1. Verify file presence, hash bytes in chunks, and read Parquet table.
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset Parquet file not found: {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK_BYTES):
            hasher.update(chunk)
    dataset_sha256 = hasher.hexdigest()

    table = pq.read_table(path)
    column_names = tuple(table.column_names)
    column_set = set(column_names)
    missing_meta = [name for name in ("Target", "Split") if name not in column_set]
    if missing_meta:
        raise ValueError(f"Dataset missing required columns: {', '.join(missing_meta)}")

    # 2. Extract ordered feature columns and verify paired status__* columns.
    feature_names = tuple(
        name
        for name in column_names
        if name not in METADATA_COLUMNS and not name.startswith("status__")
    )
    if not feature_names:
        raise ValueError("Dataset contains no feature columns")
    missing_status = [
        f"status__{name}" for name in feature_names if f"status__{name}" not in column_set
    ]
    if missing_status:
        raise ValueError(f"Dataset missing paired status columns: {', '.join(missing_status)}")

    # 3. Materialize dense arrays and validate splits and class labels.
    X_all = np.column_stack(
        [
            table[name].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for name in feature_names
        ]
    )
    status_all = np.column_stack(
        [
            table[f"status__{name}"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
            for name in feature_names
        ]
    )
    targets_all = np.asarray(table["Target"].to_pylist(), dtype=str)
    splits_all = np.asarray(table["Split"].to_pylist(), dtype=str)
    shift_all = (
        np.asarray(table["shift_kind"].to_pylist(), dtype=str)
        if "shift_kind" in column_set
        else np.full(len(targets_all), "", dtype=str)
    )

    train_mask = splits_all == "train"
    classes = tuple(sorted(set(targets_all[train_mask].tolist())))
    if len(classes) < 2:
        raise ValueError("Training split must contain at least two distinct target classes")
    class_to_idx = {label: idx for idx, label in enumerate(classes)}

    known_split_mask = np.isin(splits_all, ("train", "val", "outer_test", "shift_test"))
    unknown_labels = sorted(set(targets_all[known_split_mask].tolist()) - set(classes))
    if unknown_labels:
        raise ValueError(f"Unknown target classes outside train split: {', '.join(unknown_labels)}")

    # 4. Partition rows into required and optional SplitData objects.
    sample_size_idx = feature_names.index("sample_size") if "sample_size" in feature_names else None
    splits_by_name: dict[str, SplitData] = {}
    for split_name in ("train", "val", "outer_test", "shift_test"):
        mask = splits_all == split_name
        if not np.any(mask):
            if split_name != "shift_test":
                raise ValueError(f"Dataset split {split_name!r} is empty")
            continue
        y_split = targets_all[mask]
        x_split = X_all[mask]
        sample_size_arr = (
            np.rint(x_split[:, sample_size_idx]).astype(np.int64)
            if sample_size_idx is not None and np.isfinite(x_split[:, sample_size_idx]).all()
            else None
        )
        splits_by_name[split_name] = SplitData(
            X=x_split,
            status_codes=status_all[mask],
            y=y_split,
            y_idx=np.asarray([class_to_idx[label] for label in y_split], dtype=np.int64),
            shift_kind=shift_all[mask],
            sample_size=sample_size_arr,
        )

    return ExperimentDataset(
        dataset_path=path,
        dataset_sha256=dataset_sha256,
        feature_names=feature_names,
        classes=classes,
        train=splits_by_name["train"],
        val=splits_by_name["val"],
        outer_test=splits_by_name["outer_test"],
        shift_test=splits_by_name.get("shift_test"),
    )


def build_estimator(
    model_type: str,
    *,
    seed: int = 42,
    workers: int = 1,
    rf_estimators: int = 300,
    hgb_max_iter: int = 300,
    catboost_iterations: int = 500,
    sgd_max_iter: int = 1000,
    mlp_max_iter: int = 200,
) -> Any:
    """Create one unfitted baseline estimator with fixed hyperparameters."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if model_type == "flat_rf":
        return RandomForestClassifier(
            n_estimators=rf_estimators,
            n_jobs=workers,
            random_state=seed,
        )
    if model_type == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=hgb_max_iter,
            early_stopping=False,
            warm_start=True,
            random_state=seed,
        )
    if model_type == "catboost":
        try:
            catboost_module = importlib.import_module("catboost")
        except ImportError as exc:
            raise ImportError(
                "catboost is required for model_type='catboost'; "
                "install with: poetry install --with experiments"
            ) from exc
        return catboost_module.CatBoostClassifier(
            iterations=catboost_iterations,
            depth=6,
            learning_rate=0.1,
            loss_function="MultiClass",
            random_seed=seed,
            thread_count=workers,
            verbose=0,
            allow_writing_files=False,
        )
    if model_type == "sgd_logloss":
        return SGDClassifier(
            loss="log_loss",
            max_iter=sgd_max_iter,
            tol=1e-3,
            random_state=seed,
        )
    if model_type == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=mlp_max_iter,
            early_stopping=False,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def fit_temperature(proba_val: np.ndarray, y_val_idx: np.ndarray) -> float:
    """Fit post-hoc temperature T > 0 on validation probabilities by minimizing NLL."""
    probs = np.asarray(proba_val, dtype=np.float64)
    targets = np.asarray(y_val_idx, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[0] != targets.shape[0]:
        raise ValueError("proba_val must be a non-empty 2D array aligned with y_val_idx")
    if not np.isfinite(probs).all():
        raise ValueError("proba_val contains non-finite values")

    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    row_indices = np.arange(probs.shape[0])

    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        scaled = log_probs / temp
        scaled -= np.max(scaled, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(scaled), axis=1))
        return float(np.mean(log_sum_exp - scaled[row_indices, targets]))

    result = minimize_scalar(
        _nll,
        bounds=(float(np.log(TEMPERATURE_BOUNDS[0])), float(np.log(TEMPERATURE_BOUNDS[1]))),
        method="bounded",
    )
    if not np.isfinite(result.fun) or float(result.fun) >= _nll(0.0):
        return 1.0
    return float(np.exp(float(result.x)))


def evaluate_predictions(
    proba: np.ndarray,
    y_true_idx: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    """Compute classification, ranking, and calibration metrics for multiclass probabilities."""
    probs = np.asarray(proba, dtype=np.float64)
    targets = np.asarray(y_true_idx, dtype=np.int64)
    if probs.ndim != 2 or probs.shape != (targets.shape[0], n_classes) or targets.size == 0:
        raise ValueError(
            f"Expected non-empty probabilities of shape ({targets.shape[0]}, {n_classes}), "
            f"got {probs.shape}"
        )
    if not np.isfinite(probs).all():
        raise ValueError("Predicted probabilities contain non-finite values")

    # 1. Classification and ranking metrics (deterministic tie-breaking via mergesort).
    n_samples = targets.shape[0]
    row_indices = np.arange(n_samples)
    y_pred_idx = np.argmax(probs, axis=1)
    accuracy = float(np.mean(y_pred_idx == targets))

    order = np.argsort(-probs, axis=1, kind="mergesort")
    ranks = np.argmax(order == targets[:, None], axis=1) + 1
    top_k = min(3, n_classes)
    top3_accuracy = float(np.mean(ranks <= top_k))
    mrr = float(np.mean(1.0 / ranks))
    mean_true_rank = float(np.mean(ranks))

    present_labels = np.unique(targets)
    macro_f1 = float(
        f1_score(targets, y_pred_idx, labels=present_labels, average="macro", zero_division=0)
    )

    # 2. Proper scoring rules and Expected Calibration Error (ECE).
    clipped = np.clip(probs, 1e-12, 1.0)
    normalized = clipped / np.sum(clipped, axis=1, keepdims=True)
    log_loss_val = float(-np.mean(np.log(normalized[row_indices, targets])))

    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[row_indices, targets] = 1.0
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    confidences = np.max(probs, axis=1)
    correct = (y_pred_idx == targets).astype(np.float64)
    bin_ids = np.minimum((confidences * ECE_BINS).astype(np.int64), ECE_BINS - 1)
    ece = 0.0
    for bin_idx in range(ECE_BINS):
        in_bin = bin_ids == bin_idx
        if np.any(in_bin):
            ece += float(np.mean(in_bin)) * abs(
                float(np.mean(correct[in_bin])) - float(np.mean(confidences[in_bin]))
            )

    return {
        "n_samples": float(n_samples),
        "accuracy": accuracy,
        "top3_accuracy": top3_accuracy,
        "macro_f1": macro_f1,
        "log_loss": log_loss_val,
        "brier_score": brier_score,
        "ece": ece,
        "mrr": mrr,
        "mean_true_rank": mean_true_rank,
    }


def train_and_evaluate_combo(
    dataset: ExperimentDataset,
    *,
    model_type: str,
    feature_representation: str,
    output_dir: Path,
    seed: int = 42,
    workers: int = 1,
    rf_estimators: int = 300,
    hgb_max_iter: int = 300,
    catboost_iterations: int = 500,
    sgd_max_iter: int = 1000,
    mlp_max_iter: int = 200,
) -> dict[str, Any]:
    """Train, calibrate on val, evaluate on all splits, and save one (model, representation) run."""
    n_classes = len(dataset.classes)
    impute_missing = model_type in IMPUTED_MODEL_TYPES

    # 1. Fit preprocessor strictly on train and fit baseline estimator.
    preprocessor = build_feature_preprocessor(
        feature_representation,
        impute_missing=impute_missing,
    )
    estimator = build_estimator(
        model_type,
        seed=seed,
        workers=workers,
        rf_estimators=rf_estimators,
        hgb_max_iter=hgb_max_iter,
        catboost_iterations=catboost_iterations,
        sgd_max_iter=sgd_max_iter,
        mlp_max_iter=mlp_max_iter,
    )
    t_fit_start = perf_counter()
    preprocessor.fit(dataset.train.X, status_codes=dataset.train.status_codes)
    X_train_t = preprocessor.transform(dataset.train.X, status_codes=dataset.train.status_codes)
    estimator.fit(X_train_t, dataset.train.y_idx)
    fit_seconds = perf_counter() - t_fit_start

    # 2. Wrap into TabularExpertModel, compute raw probabilities, and fit temperature on val.
    model = TabularExpertModel(
        model_type=model_type,
        estimator=estimator,
        feature_names=dataset.feature_names,
        classes_=dataset.classes,
        feature_representation=feature_representation,
        preprocessor=preprocessor,
        temperature=1.0,
    )
    proba_val_raw = model.predict_proba(dataset.val.X, status_codes=dataset.val.status_codes)
    proba_outer_raw = model.predict_proba(
        dataset.outer_test.X, status_codes=dataset.outer_test.status_codes
    )
    proba_shift_raw = (
        model.predict_proba(dataset.shift_test.X, status_codes=dataset.shift_test.status_codes)
        if dataset.shift_test is not None
        else None
    )

    temperature = fit_temperature(proba_val_raw, dataset.val.y_idx)
    model.temperature = temperature

    proba_val = apply_temperature_scaling(proba_val_raw, temperature)
    t_pred_start = perf_counter()
    proba_outer = model.predict_proba(
        dataset.outer_test.X, status_codes=dataset.outer_test.status_codes
    )
    predict_outer_seconds = perf_counter() - t_pred_start

    # 3. Evaluate val, outer_test (overall, confusion matrix, by sample_size), and shift_test.
    val_uncalibrated = evaluate_predictions(proba_val_raw, dataset.val.y_idx, n_classes)
    val_metrics = evaluate_predictions(proba_val, dataset.val.y_idx, n_classes)
    outer_uncalibrated = evaluate_predictions(proba_outer_raw, dataset.outer_test.y_idx, n_classes)
    outer_metrics = evaluate_predictions(proba_outer, dataset.outer_test.y_idx, n_classes)
    outer_cm = confusion_matrix(
        dataset.outer_test.y_idx,
        np.argmax(proba_outer, axis=1),
        labels=list(range(n_classes)),
    ).tolist()

    outer_by_size: dict[str, dict[str, float]] = {}
    if dataset.outer_test.sample_size is not None:
        for size in sorted(set(dataset.outer_test.sample_size.tolist())):
            size_mask = dataset.outer_test.sample_size == size
            outer_by_size[str(size)] = evaluate_predictions(
                proba_outer[size_mask], dataset.outer_test.y_idx[size_mask], n_classes
            )

    shift_uncalibrated: dict[str, float] | None = None
    shift_metrics: dict[str, float] | None = None
    shift_by_kind: dict[str, dict[str, float]] = {}
    if dataset.shift_test is not None and proba_shift_raw is not None:
        proba_shift = apply_temperature_scaling(proba_shift_raw, temperature)
        shift_uncalibrated = evaluate_predictions(
            proba_shift_raw, dataset.shift_test.y_idx, n_classes
        )
        shift_metrics = evaluate_predictions(proba_shift, dataset.shift_test.y_idx, n_classes)
        for kind in sorted(set(dataset.shift_test.shift_kind.tolist())):
            kind_mask = dataset.shift_test.shift_kind == kind
            shift_by_kind[kind] = evaluate_predictions(
                proba_shift[kind_mask], dataset.shift_test.y_idx[kind_mask], n_classes
            )

    # 4. Atomically save model bundle and validated flat manifest.
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_type}__{feature_representation}"
    model_path = models_dir / f"{stem}.joblib"
    tmp_model_path = model_path.with_suffix(".joblib.tmp")
    joblib.dump(model, tmp_model_path)
    tmp_model_path.replace(model_path)

    constraints: dict[str, Any] = {
        "positive_distributions_loc": 0.0,
        "beta_support": [0.0, 1.0],
        "score_interpretation": "temperature_calibrated_recommendation",
    }
    if dataset.train.sample_size is not None:
        constraints["validated_sample_size"] = {
            "min": int(np.min(dataset.train.sample_size)),
            "max": int(np.max(dataset.train.sample_size)),
        }
    try:
        write_model_manifest(model_path, model, constraints=constraints)
    except Exception:
        model_path.unlink(missing_ok=True)
        raise

    return {
        "model_type": model_type,
        "feature_representation": feature_representation,
        "status": "ok",
        "error": None,
        "impute_missing": impute_missing,
        "temperature": temperature,
        "fit_seconds": fit_seconds,
        "predict_outer_seconds": predict_outer_seconds,
        "model_size_bytes": model_path.stat().st_size,
        "model_path": str(model_path.relative_to(output_dir)),
        "manifest_path": str(model_path.with_suffix(".manifest.json").relative_to(output_dir)),
        "val_uncalibrated": val_uncalibrated,
        "val": val_metrics,
        "outer_test_uncalibrated": outer_uncalibrated,
        "outer_test": outer_metrics,
        "outer_test_by_sample_size": outer_by_size,
        "outer_test_confusion_matrix": outer_cm,
        "shift_test_uncalibrated": shift_uncalibrated,
        "shift_test": shift_metrics,
        "shift_test_by_kind": shift_by_kind,
    }


def _validate_run_parameters(
    *,
    models: Sequence[str],
    representations: Sequence[str],
    seed: int,
    workers: int,
    rf_estimators: int,
    hgb_max_iter: int,
    catboost_iterations: int,
    sgd_max_iter: int,
    mlp_max_iter: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    positive_limits = {
        "rf_estimators": rf_estimators,
        "hgb_max_iter": hgb_max_iter,
        "catboost_iterations": catboost_iterations,
        "sgd_max_iter": sgd_max_iter,
        "mlp_max_iter": mlp_max_iter,
    }
    for name, value in positive_limits.items():
        if value < 1:
            raise ValueError(f"{name} must be positive")
    selected_models = tuple(dict.fromkeys(models))
    selected_reps = tuple(dict.fromkeys(representations))
    if not selected_models or any(m not in VALID_TABULAR_MODEL_TYPES for m in selected_models):
        raise ValueError(f"Invalid models selection: {selected_models!r}")
    if not selected_reps or any(r not in VALID_FEATURE_REPRESENTATIONS for r in selected_reps):
        raise ValueError(f"Invalid representations selection: {selected_reps!r}")
    return selected_models, selected_reps


def run_tabular_experiment(
    *,
    dataset_path: Path,
    output_dir: Path,
    models: Sequence[str] = MODEL_TYPES,
    representations: Sequence[str] = FEATURE_REPRESENTATIONS,
    seed: int = 42,
    workers: int = 1,
    overwrite: bool = False,
    rf_estimators: int = 300,
    hgb_max_iter: int = 300,
    catboost_iterations: int = 500,
    sgd_max_iter: int = 1000,
    mlp_max_iter: int = 200,
) -> dict[str, Any]:
    """Run full (model x representation) comparison and write summary.json and summary.csv."""
    # 1. Fail-fast validation of arguments, optional dependencies, overwrite guard, and dataset.
    selected_models, selected_reps = _validate_run_parameters(
        models=models,
        representations=representations,
        seed=seed,
        workers=workers,
        rf_estimators=rf_estimators,
        hgb_max_iter=hgb_max_iter,
        catboost_iterations=catboost_iterations,
        sgd_max_iter=sgd_max_iter,
        mlp_max_iter=mlp_max_iter,
    )

    out_dir = Path(output_dir)
    summary_json_path = out_dir / "summary.json"
    summary_csv_path = out_dir / "summary.csv"
    models_dir = out_dir / "models"
    existing_artifacts = (
        summary_json_path.exists()
        or summary_csv_path.exists()
        or (models_dir.exists() and any(models_dir.iterdir()))
    )
    if existing_artifacts and not overwrite:
        raise FileExistsError(
            f"Experiment artifacts already exist in {out_dir}; pass --overwrite to replace them"
        )
    if "catboost" in selected_models:
        try:
            importlib.import_module("catboost")
        except ImportError as exc:
            raise ImportError(
                "catboost is required for model_type='catboost'; "
                "install with: poetry install --with experiments"
            ) from exc

    dataset = load_experiment_dataset(dataset_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Execute each (model_type, feature_representation) run, isolating numerical divergence.
    runs: list[dict[str, Any]] = []
    for model_type in selected_models:
        for representation in selected_reps:
            try:
                run_record = train_and_evaluate_combo(
                    dataset,
                    model_type=model_type,
                    feature_representation=representation,
                    output_dir=out_dir,
                    seed=seed,
                    workers=workers,
                    rf_estimators=rf_estimators,
                    hgb_max_iter=hgb_max_iter,
                    catboost_iterations=catboost_iterations,
                    sgd_max_iter=sgd_max_iter,
                    mlp_max_iter=mlp_max_iter,
                )
            except ModelCompatibilityError:
                raise
            except (ValueError, FloatingPointError, ArithmeticError) as exc:
                run_record = {
                    "model_type": model_type,
                    "feature_representation": representation,
                    "status": "failed",
                    "error": str(exc),
                    "impute_missing": model_type in IMPUTED_MODEL_TYPES,
                    "temperature": None,
                    "fit_seconds": None,
                    "predict_outer_seconds": None,
                    "model_size_bytes": None,
                    "model_path": None,
                    "manifest_path": None,
                    "val_uncalibrated": None,
                    "val": None,
                    "outer_test_uncalibrated": None,
                    "outer_test": None,
                    "outer_test_by_sample_size": {},
                    "outer_test_confusion_matrix": None,
                    "shift_test_uncalibrated": None,
                    "shift_test": None,
                    "shift_test_by_kind": {},
                }
            runs.append(run_record)

    # 3. Atomically persist summary.json and flat summary.csv.
    summary: dict[str, Any] = {
        "dataset_path": str(dataset.dataset_path),
        "dataset_sha256": dataset.dataset_sha256,
        "classes": list(dataset.classes),
        "feature_names": list(dataset.feature_names),
        "split_counts": {
            "train": int(dataset.train.y.size),
            "val": int(dataset.val.y.size),
            "outer_test": int(dataset.outer_test.y.size),
            "shift_test": int(dataset.shift_test.y.size) if dataset.shift_test is not None else 0,
        },
        "config": {
            "models": list(selected_models),
            "representations": list(selected_reps),
            "seed": seed,
            "workers": workers,
            "rf_estimators": rf_estimators,
            "hgb_max_iter": hgb_max_iter,
            "catboost_iterations": catboost_iterations,
            "sgd_max_iter": sgd_max_iter,
            "mlp_max_iter": mlp_max_iter,
        },
        "runs": runs,
    }
    tmp_json_path = summary_json_path.with_suffix(".json.tmp")
    tmp_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp_json_path.replace(summary_json_path)

    tmp_csv_path = summary_csv_path.with_suffix(".csv.tmp")
    with tmp_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for run in runs:
            val_u = run["val_uncalibrated"] or {}
            val_m = run["val"] or {}
            out_u = run["outer_test_uncalibrated"] or {}
            out_m = run["outer_test"] or {}
            sh_u = run["shift_test_uncalibrated"] or {}
            sh_m = run["shift_test"] or {}
            writer.writerow(
                {
                    "model_type": run["model_type"],
                    "feature_representation": run["feature_representation"],
                    "status": run["status"],
                    "error": run["error"] or "",
                    "temperature": run["temperature"],
                    "val_log_loss_uncalibrated": val_u.get("log_loss"),
                    "val_log_loss": val_m.get("log_loss"),
                    "val_ece_uncalibrated": val_u.get("ece"),
                    "val_ece": val_m.get("ece"),
                    "outer_accuracy": out_m.get("accuracy"),
                    "outer_top3_accuracy": out_m.get("top3_accuracy"),
                    "outer_macro_f1": out_m.get("macro_f1"),
                    "outer_log_loss_uncalibrated": out_u.get("log_loss"),
                    "outer_log_loss": out_m.get("log_loss"),
                    "outer_brier_uncalibrated": out_u.get("brier_score"),
                    "outer_brier": out_m.get("brier_score"),
                    "outer_ece_uncalibrated": out_u.get("ece"),
                    "outer_ece": out_m.get("ece"),
                    "outer_mrr": out_m.get("mrr"),
                    "outer_mean_true_rank": out_m.get("mean_true_rank"),
                    "shift_accuracy": sh_m.get("accuracy"),
                    "shift_top3_accuracy": sh_m.get("top3_accuracy"),
                    "shift_macro_f1": sh_m.get("macro_f1"),
                    "shift_log_loss_uncalibrated": sh_u.get("log_loss"),
                    "shift_log_loss": sh_m.get("log_loss"),
                    "shift_brier": sh_m.get("brier_score"),
                    "shift_ece": sh_m.get("ece"),
                    "shift_mrr": sh_m.get("mrr"),
                    "shift_mean_true_rank": sh_m.get("mean_true_rank"),
                    "fit_seconds": run["fit_seconds"],
                    "predict_outer_seconds": run["predict_outer_seconds"],
                    "model_size_bytes": run["model_size_bytes"],
                }
            )
    tmp_csv_path.replace(summary_csv_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for tabular model experiments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_TYPES, default=list(MODEL_TYPES))
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=FEATURE_REPRESENTATIONS,
        default=list(FEATURE_REPRESENTATIONS),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rf-estimators", type=int, default=300)
    parser.add_argument("--hgb-max-iter", type=int, default=300)
    parser.add_argument("--catboost-iterations", type=int, default=500)
    parser.add_argument("--sgd-max-iter", type=int, default=1000)
    parser.add_argument("--mlp-max-iter", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    run_tabular_experiment(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        models=args.models,
        representations=args.representations,
        seed=args.seed,
        workers=args.workers,
        overwrite=args.overwrite,
        rf_estimators=args.rf_estimators,
        hgb_max_iter=args.hgb_max_iter,
        catboost_iterations=args.catboost_iterations,
        sgd_max_iter=args.sgd_max_iter,
        mlp_max_iter=args.mlp_max_iter,
    )
    print(f"Experiment summary written to {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
