import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from pysatl_expert.models.model_manifest import validate_loaded_model, verify_model_manifest
from pysatl_expert.models.tabular_model import TabularExpertModel


pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from scripts.train_tabular_experiment import (  # noqa: E402
    evaluate_predictions,
    fit_temperature,
    load_experiment_dataset,
    main,
    run_tabular_experiment,
)


def _write_synthetic_parquet(
    path: Path,
    *,
    include_shift_test: bool = True,
    seed: int = 123,
) -> Path:
    """Create a small, separable synthetic Parquet dataset matching build_feature_dataset schema."""
    rng = np.random.default_rng(seed)
    classes = ("Beta", "Gamma", "Normal", "Uniform")
    feature_names = ("sample_size", "f_signal_a", "f_signal_b", "f_tail")
    status_names = tuple(f"status__{name}" for name in feature_names)

    centers = {
        "Beta": np.array([-2.5, -2.0, 0.5]),
        "Gamma": np.array([2.5, -2.0, 1.5]),
        "Normal": np.array([-2.5, 2.0, -1.0]),
        "Uniform": np.array([2.5, 2.0, -0.5]),
    }
    split_plan = (
        ("train", 24, ""),
        ("val", 8, ""),
        ("outer_test", 8, ""),
    )

    rows_x: list[list[float]] = []
    rows_s: list[list[int]] = []
    targets: list[str] = []
    splits: list[str] = []
    shift_kinds: list[str] = []

    for split_name, per_class, shift_kind in split_plan:
        for cls_name in classes:
            for idx in range(per_class):
                sample_n = 50.0 if idx % 2 == 0 else 300.0
                vals = centers[cls_name] + rng.normal(scale=0.5, size=3)
                feat_row = [sample_n, float(vals[0]), float(vals[1]), float(vals[2])]
                stat_row = [0, 0, 0, 0]
                if cls_name == "Normal" and idx % 4 == 0:
                    feat_row[3] = float("nan")
                    stat_row[3] = 1
                elif idx % 7 == 0:
                    feat_row[2] = float("nan")
                    stat_row[2] = 2
                rows_x.append(feat_row)
                rows_s.append(stat_row)
                targets.append(cls_name)
                splits.append(split_name)
                shift_kinds.append(shift_kind)

    if include_shift_test:
        shift_specs = (
            ("Gamma", "positive_loc_shift", 100.0),
            ("Beta", "beta_affine_shift", 100.0),
            ("Normal", "scale_shift", 500.0),
            ("Uniform", "ood_shape_and_n", 500.0),
        )
        for cls_name, kind, sample_n in shift_specs:
            for idx in range(4):
                vals = centers[cls_name] + rng.normal(scale=0.8, size=3)
                feat_row = [sample_n, float(vals[0]), float(vals[1]), float(vals[2])]
                stat_row = [0, 0, 0, 0]
                if idx == 0:
                    feat_row[3] = float("nan")
                    stat_row[3] = 1
                rows_x.append(feat_row)
                rows_s.append(stat_row)
                targets.append(cls_name)
                splits.append("shift_test")
                shift_kinds.append(kind)

    x_arr = np.asarray(rows_x, dtype=np.float32)
    s_arr = np.asarray(rows_s, dtype=np.int8)
    columns: dict[str, pa.Array] = {}
    for col_idx, name in enumerate(feature_names):
        columns[name] = pa.array(x_arr[:, col_idx], type=pa.float32())
    for col_idx, name in enumerate(status_names):
        columns[name] = pa.array(s_arr[:, col_idx], type=pa.int8())
    columns["Target"] = pa.array(targets, type=pa.string())
    columns["Split"] = pa.array(splits, type=pa.string())
    columns["shift_kind"] = pa.array(shift_kinds, type=pa.string())
    columns["true_params_json"] = pa.array(["{}"] * len(targets), type=pa.string())
    columns["sample_seed"] = pa.array(list(range(len(targets))), type=pa.int64())
    columns["generation_run_id"] = pa.array([1] * len(targets), type=pa.int64())

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return path


def test_fit_temperature_improves_overconfident_nll_and_matches_tabular_model() -> None:
    rng = np.random.default_rng(7)
    n_samples = 200
    y_idx = rng.integers(0, 3, size=n_samples)
    logits = rng.normal(scale=1.0, size=(n_samples, 3))
    logits[np.arange(n_samples), y_idx] += 0.9
    overconfident_logits = logits * 5.0
    overconfident_logits -= overconfident_logits.max(axis=1, keepdims=True)
    proba = np.exp(overconfident_logits)
    proba /= proba.sum(axis=1, keepdims=True)

    before = evaluate_predictions(proba, y_idx, n_classes=3)
    temperature = fit_temperature(proba, y_idx)

    assert temperature > 1.5

    class _FixedEstimator:
        classes_ = np.array([0, 1, 2])

        def predict_proba(self, _X: np.ndarray) -> np.ndarray:
            return proba

    model = TabularExpertModel(
        model_type="flat_rf",
        estimator=_FixedEstimator(),
        feature_names=["f1", "f2"],
        classes_=["A", "B", "C"],
        temperature=temperature,
    )
    calibrated_proba = model.predict_proba(np.zeros((n_samples, 2)))
    after = evaluate_predictions(calibrated_proba, y_idx, n_classes=3)

    assert np.array_equal(np.argmax(proba, axis=1), np.argmax(calibrated_proba, axis=1))
    assert after["log_loss"] < before["log_loss"]
    assert after["accuracy"] == pytest.approx(before["accuracy"])


def test_evaluate_predictions_invariants_and_partial_class_slice() -> None:
    # Perfect predictions on 4 classes
    proba_perfect = np.eye(4, dtype=np.float64)
    y_perfect = np.array([0, 1, 2, 3], dtype=np.int64)
    perfect = evaluate_predictions(proba_perfect, y_perfect, n_classes=4)
    assert perfect["n_samples"] == 4
    assert perfect["accuracy"] == pytest.approx(1.0)
    assert perfect["top3_accuracy"] == pytest.approx(1.0)
    assert perfect["macro_f1"] == pytest.approx(1.0)
    assert perfect["mrr"] == pytest.approx(1.0)
    assert perfect["mean_true_rank"] == pytest.approx(1.0)
    assert perfect["brier_score"] == pytest.approx(0.0)
    assert perfect["ece"] == pytest.approx(0.0)
    assert perfect["log_loss"] < 1e-10

    # Partial-class slice (only class 1 present, as in beta_affine_shift)
    proba_slice = np.array(
        [
            [0.10, 0.70, 0.15, 0.05],  # true rank 1
            [0.50, 0.30, 0.15, 0.05],  # true rank 2
            [0.50, 0.05, 0.25, 0.20],  # true rank 4
        ],
        dtype=np.float64,
    )
    y_slice = np.array([1, 1, 1], dtype=np.int64)
    metrics = evaluate_predictions(proba_slice, y_slice, n_classes=4)
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["top3_accuracy"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1.0 + 0.5 + 0.25) / 3.0)
    assert metrics["mean_true_rank"] == pytest.approx((1.0 + 2.0 + 4.0) / 3.0)
    assert metrics["macro_f1"] == pytest.approx(0.5)


def test_run_tabular_experiment_e2e_sklearn_models_and_manifests(tmp_path: Path) -> None:
    dataset_path = _write_synthetic_parquet(tmp_path / "dataset.parquet", include_shift_test=True)
    output_dir = tmp_path / "exp_out"

    summary = run_tabular_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        models=("flat_rf", "hgb", "sgd_logloss", "mlp"),
        representations=("raw", "empirical_cdf", "robust_scaled_mask"),
        seed=42,
        workers=1,
        rf_estimators=10,
        hgb_max_iter=10,
        sgd_max_iter=100,
        mlp_max_iter=20,
    )

    assert len(summary["runs"]) == 12
    assert all(run["status"] == "ok" for run in summary["runs"])
    assert (output_dir / "summary.json").is_file()
    assert (output_dir / "summary.csv").is_file()

    saved_summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(saved_summary["dataset_sha256"]) == 64
    assert saved_summary["classes"] == ["Beta", "Gamma", "Normal", "Uniform"]
    assert saved_summary["split_counts"] == {
        "train": 96,
        "val": 32,
        "outer_test": 32,
        "shift_test": 16,
    }

    with (output_dir / "summary.csv").open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 12
    assert {row["status"] for row in csv_rows} == {"ok"}
    assert "outer_mean_true_rank" in csv_rows[0]
    assert "outer_log_loss_uncalibrated" in csv_rows[0]

    loaded_dataset = load_experiment_dataset(dataset_path)
    for run in saved_summary["runs"]:
        assert run["temperature"] > 0.0
        assert set(run["outer_test_by_sample_size"]) == {"50", "300"}
        assert set(run["shift_test_by_kind"]) == {
            "beta_affine_shift",
            "ood_shape_and_n",
            "positive_loc_shift",
            "scale_shift",
        }
        assert len(run["outer_test_confusion_matrix"]) == 4
        assert "val_uncalibrated" in run and "outer_test_uncalibrated" in run
        assert "shift_test_uncalibrated" in run

        model_path = output_dir / run["model_path"]
        manifest = verify_model_manifest(model_path)
        model = joblib.load(model_path)
        validate_loaded_model(model, manifest)

        assert manifest["constraints"]["validated_sample_size"] == {"min": 50, "max": 300}
        assert manifest["constraints"]["score_interpretation"] == (
            "temperature_calibrated_recommendation"
        )
        proba = model.predict_proba(
            loaded_dataset.outer_test.X,
            status_codes=loaded_dataset.outer_test.status_codes,
        )
        assert proba.shape == (32, 4)
        assert np.isfinite(proba).all()
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_run_tabular_experiment_catboost_optional(tmp_path: Path) -> None:
    pytest.importorskip("catboost")
    dataset_path = _write_synthetic_parquet(tmp_path / "dataset.parquet", include_shift_test=False)
    output_dir = tmp_path / "cb_out"

    summary = run_tabular_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        models=("catboost",),
        representations=("raw", "robust_scaled_mask"),
        seed=42,
        workers=1,
        catboost_iterations=8,
    )

    assert len(summary["runs"]) == 2
    for run in summary["runs"]:
        assert run["status"] == "ok"
        assert run["shift_test"] is None
        assert run["shift_test_by_kind"] == {}
        model_path = output_dir / run["model_path"]
        manifest = verify_model_manifest(model_path)
        assert "catboost" in manifest["runtime"]
        model = joblib.load(model_path)
        validate_loaded_model(model, manifest)


def test_overwrite_guard_and_input_validation(tmp_path: Path) -> None:
    dataset_path = _write_synthetic_parquet(tmp_path / "dataset.parquet", include_shift_test=False)
    output_dir = tmp_path / "guard_out"

    run_tabular_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        models=("flat_rf",),
        representations=("raw",),
        rf_estimators=5,
    )
    with pytest.raises(FileExistsError, match="overwrite"):
        run_tabular_experiment(
            dataset_path=dataset_path,
            output_dir=output_dir,
            models=("flat_rf",),
            representations=("raw",),
            rf_estimators=5,
            overwrite=False,
        )

    # CLI with --overwrite succeeds
    main(
        [
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(output_dir),
            "--models",
            "flat_rf",
            "--representations",
            "raw",
            "--rf-estimators",
            "5",
            "--overwrite",
        ]
    )

    # Missing status column fails validation
    bad_path = tmp_path / "bad.parquet"
    pq.write_table(
        pa.table(
            {
                "f1": pa.array([1.0, 2.0, 3.0], type=pa.float32()),
                "Target": pa.array(["A", "B", "A"], type=pa.string()),
                "Split": pa.array(["train", "val", "outer_test"], type=pa.string()),
            }
        ),
        bad_path,
    )
    with pytest.raises(ValueError, match="status__f1"):
        load_experiment_dataset(bad_path)

    # Unknown class in outer_test fails validation
    bad_cls_path = tmp_path / "bad_cls.parquet"
    pq.write_table(
        pa.table(
            {
                "f1": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float32()),
                "status__f1": pa.array([0, 0, 0, 0], type=pa.int8()),
                "Target": pa.array(["A", "B", "A", "UnknownClass"], type=pa.string()),
                "Split": pa.array(["train", "train", "val", "outer_test"], type=pa.string()),
            }
        ),
        bad_cls_path,
    )
    with pytest.raises(ValueError, match="Unknown target classes"):
        load_experiment_dataset(bad_cls_path)


def test_numerical_divergence_isolated_to_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_path = _write_synthetic_parquet(tmp_path / "dataset.parquet", include_shift_test=False)
    output_dir = tmp_path / "div_out"

    class _NaNEstimator:
        classes_ = np.array([0, 1, 2, 3])

        def fit(self, X: np.ndarray, y: np.ndarray) -> "_NaNEstimator":
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.full((len(X), 4), np.nan, dtype=np.float64)

    import scripts.train_tabular_experiment as exp_mod

    real_build = exp_mod.build_estimator

    def _patched_build(model_type: str, **kwargs: object) -> object:
        if model_type == "sgd_logloss":
            return _NaNEstimator()
        return real_build(model_type, **kwargs)

    monkeypatch.setattr(exp_mod, "build_estimator", _patched_build)

    summary = run_tabular_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        models=("sgd_logloss", "flat_rf"),
        representations=("raw",),
        rf_estimators=5,
    )

    by_model = {run["model_type"]: run for run in summary["runs"]}
    assert by_model["sgd_logloss"]["status"] == "failed"
    assert "non-finite" in by_model["sgd_logloss"]["error"].lower()
    assert not (output_dir / "models" / "sgd_logloss__raw.joblib").exists()

    assert by_model["flat_rf"]["status"] == "ok"
    assert (output_dir / "models" / "flat_rf__raw.joblib").is_file()


def test_manifest_error_propagates_and_cleans_up_orphan_joblib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pysatl_expert.models.model_manifest import ModelCompatibilityError

    dataset_path = _write_synthetic_parquet(tmp_path / "dataset.parquet", include_shift_test=False)
    output_dir = tmp_path / "manifest_fail"

    def _fail_manifest(*args: object, **kwargs: object) -> None:
        raise ModelCompatibilityError("missing criterion git metadata")

    monkeypatch.setattr("scripts.train_tabular_experiment.write_model_manifest", _fail_manifest)

    with pytest.raises(ModelCompatibilityError, match="missing criterion git metadata"):
        run_tabular_experiment(
            dataset_path=dataset_path,
            output_dir=output_dir,
            models=("flat_rf",),
            representations=("raw",),
            rf_estimators=5,
        )
    assert not (output_dir / "models" / "flat_rf__raw.joblib").exists()


def test_run_tabular_experiment_validates_hyperparameters_and_partial_overwrite(
    tmp_path: Path,
) -> None:
    dataset_path = _write_synthetic_parquet(tmp_path / "dataset.parquet", include_shift_test=False)
    with pytest.raises(ValueError, match="seed"):
        run_tabular_experiment(dataset_path=dataset_path, output_dir=tmp_path / "bad_seed", seed=-1)
    with pytest.raises(ValueError, match="rf_estimators"):
        run_tabular_experiment(
            dataset_path=dataset_path, output_dir=tmp_path / "bad_rf", rf_estimators=0
        )

    partial_dir = tmp_path / "partial_dir"
    (partial_dir / "models").mkdir(parents=True)
    (partial_dir / "models" / "stale.joblib").write_bytes(b"stale")
    with pytest.raises(FileExistsError, match="Experiment artifacts already exist"):
        run_tabular_experiment(
            dataset_path=dataset_path,
            output_dir=partial_dir,
            models=("flat_rf",),
            representations=("raw",),
            rf_estimators=5,
        )
