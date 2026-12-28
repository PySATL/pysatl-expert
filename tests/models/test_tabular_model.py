import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier

from pysatl_expert.models.analysis_result import AnalysisResult
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.models.tabular_model import TabularExpertModel


def _synthetic_batch(seed: int = 0, n_samples: int = 60):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, 4))
    y = np.where(X[:, 0] > 0.0, "Normal", "Uniform")
    return X, y


def test_flat_rf_rejects_partial_fit():
    X, y = _synthetic_batch()
    rf = RandomForestClassifier(n_estimators=5, random_state=42).fit(
        X, np.where(y == "Normal", 0, 1)
    )
    model = TabularExpertModel(
        model_type="flat_rf",
        estimator=rf,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=["Normal", "Uniform"],
    )

    assert model.supports_incremental_update is False
    assert model.required_features == frozenset({"f1", "f2", "f3", "f4"})
    with pytest.raises(NotImplementedError, match="incremental"):
        model.partial_fit(X, y)


@pytest.mark.parametrize("model_type", ["sgd_logloss", "mlp", "hgb"])
def test_incremental_models_support_partial_fit_and_reject_unknown_class(model_type: str):
    X_base, y_base = _synthetic_batch(seed=1, n_samples=60)
    y_idx = np.where(y_base == "Normal", 0, 1)

    if model_type == "sgd_logloss":
        est = SGDClassifier(loss="log_loss", random_state=42).fit(X_base, y_idx)
    elif model_type == "mlp":
        est = MLPClassifier(hidden_layer_sizes=(8,), max_iter=5, random_state=42).fit(X_base, y_idx)
    else:
        est = HistGradientBoostingClassifier(max_iter=5, warm_start=True, random_state=42).fit(
            X_base, y_idx
        )

    model = TabularExpertModel(
        model_type=model_type,
        estimator=est,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=["Normal", "Uniform"],
    )
    assert model.supports_incremental_update is True

    X_inc, y_inc = _synthetic_batch(seed=2, n_samples=20)
    updated = model.partial_fit(X_inc, y_inc)
    assert updated is model
    proba = model.predict_proba(X_inc)
    assert proba.shape == (20, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    with pytest.raises(ValueError, match="Class-incremental"):
        model.partial_fit(X_inc[:2], np.array(["Normal", "Gamma"]))


def test_temperature_scaling_preserves_argmax_and_changes_entropy():
    X, y = _synthetic_batch(seed=3, n_samples=40)
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(
        X, np.where(y == "Normal", 0, 1)
    )
    base = TabularExpertModel(
        model_type="flat_rf",
        estimator=rf,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=["Normal", "Uniform"],
        temperature=1.0,
    )
    hot = TabularExpertModel(
        model_type="flat_rf",
        estimator=rf,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=["Normal", "Uniform"],
        temperature=2.5,
    )

    p_base = base.predict_proba(X)
    p_hot = hot.predict_proba(X)

    assert np.array_equal(np.argmax(p_base, axis=1), np.argmax(p_hot, axis=1))
    ent_base = -np.sum(np.clip(p_base, 1e-12, 1.0) * np.log(np.clip(p_base, 1e-12, 1.0)), axis=1)
    ent_hot = -np.sum(np.clip(p_hot, 1e-12, 1.0) * np.log(np.clip(p_hot, 1e-12, 1.0)), axis=1)
    assert np.mean(ent_hot) > np.mean(ent_base)


def test_extract_status_codes_distinguishes_ok_inapplicable_and_failed():
    analysis = AnalysisResult(
        sample_stats={"sample_size": np.int64(100), "skew": float("nan"), "entropy": True},
        parameters={},
        statistics={
            "Normal": {"ks": np.float32(0.12)},
            "log_normal": {"ks": np.float64(0.34)},
            "Exponential": {},
        },
        failures={
            "fit:Exponential": "sample outside distribution support",
            "fit:Gamma": "FitDataError: failed",
        },
    )
    schema = [
        "sample_size",
        "skew",
        "entropy",
        "normal__ks",
        "lognormal__ks",
        "exponential__ks",
        "gamma__ks",
    ]

    codes = FeatureVector.extract_status_codes(analysis, schema)
    flat = FeatureVector(analysis.sample_stats, analysis.statistics).as_flat_list(
        feature_names=schema
    )

    assert codes.dtype == np.int8
    np.testing.assert_array_equal(codes, np.array([0, 2, 2, 0, 0, 1, 2], dtype=np.int8))
    assert np.isfinite(flat[4]) and flat[4] == pytest.approx(0.34)


def test_tabular_model_validates_schema_and_estimator_classes():
    X, y = _synthetic_batch(seed=7, n_samples=30)
    rf = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)

    with pytest.raises(ValueError, match="feature_names"):
        TabularExpertModel(
            model_type="flat_rf",
            estimator=rf,
            feature_names=["f1", "f1", "f3", "f4"],
            classes_=["Normal", "Uniform"],
        )

    with pytest.raises(ValueError, match="estimator.classes_"):
        TabularExpertModel(
            model_type="flat_rf",
            estimator=rf,
            feature_names=["f1", "f2", "f3", "f4"],
            classes_=["Uniform", "Normal"],
        )

    valid = TabularExpertModel(
        model_type="flat_rf",
        estimator=rf,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=rf.classes_.tolist(),
    )
    with pytest.raises(ValueError, match="Expected 2D feature matrix"):
        valid.predict_proba(X[:, :2])


def test_catboost_optional_smoke():
    catboost = pytest.importorskip("catboost")
    X, y = _synthetic_batch(seed=5, n_samples=40)
    y_idx = np.where(y == "Normal", 0, 1)
    est = catboost.CatBoostClassifier(
        iterations=5,
        depth=3,
        loss_function="MultiClass",
        verbose=0,
        random_seed=42,
        allow_writing_files=False,
    )
    est.fit(X, y_idx)
    model = TabularExpertModel(
        model_type="catboost",
        estimator=est,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=["Normal", "Uniform"],
    )

    model.partial_fit(X[:10], y[:10])
    proba = model.predict_proba(X[:5])
    assert proba.shape == (5, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_integer_estimator_classes_order_is_validated():
    class MisorderedEstimator:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    with pytest.raises(ValueError, match="range\\(len\\(classes_\\)\\)"):
        TabularExpertModel(
            model_type="flat_rf",
            estimator=MisorderedEstimator(),
            feature_names=["f1", "f2"],
            classes_=["Normal", "Uniform"],
        )


def test_hgb_partial_fit_rejects_missing_class_without_mutating_max_iter():
    X, y = _synthetic_batch(seed=7, n_samples=60)
    y_idx = np.where(y == "Normal", 0, 1)
    est = HistGradientBoostingClassifier(max_iter=5, warm_start=True, random_state=42).fit(X, y_idx)
    model = TabularExpertModel(
        model_type="hgb",
        estimator=est,
        feature_names=["f1", "f2", "f3", "f4"],
        classes_=["Normal", "Uniform"],
    )

    with pytest.raises(ValueError, match="require all known classes"):
        model.partial_fit(X[:5], np.array(["Normal"] * 5), extra_iters=3)
    assert est.max_iter == 5


def test_predict_proba_rejects_nan_and_handles_empty_batch():
    class NanEstimator:
        classes_ = np.array(["Normal", "Uniform"])

        def predict_proba(self, X):
            return np.full((len(X), 2), np.nan)

    model = TabularExpertModel(
        model_type="flat_rf",
        estimator=NanEstimator(),
        feature_names=["f1", "f2"],
        classes_=["Normal", "Uniform"],
        temperature=1.5,
    )

    empty = model.predict_proba(np.empty((0, 2)))
    assert empty.shape == (0, 2)
    with pytest.raises(ValueError, match="non-finite"):
        model.predict_proba(np.ones((2, 2)))
