import numpy as np
import pytest

from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.models.model_manifest import (
    ModelCompatibilityError,
    write_model_manifest,
)
from pysatl_expert.strategy.ml_strategy import MLStrategy


def test_ml_strategy_verifies_manifest_before_loading_model(tmp_path, monkeypatch):
    class CompatibleModel:
        classes_ = np.array(["Normal", "Student"])
        feature_names = list(FeatureVector.FEATURE_NAMES)

        def predict_proba(self, _features):
            return np.array([[0.3, 0.7]])

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"placeholder")
    calls = []
    monkeypatch.setattr(
        "pysatl_expert.strategy.ml_strategy.verify_model_manifest",
        lambda *_: calls.append("verify")
        or {
            "model": {"sha256": "a" * 64, "filename": "model.joblib"},
            "feature_schema": {
                "sha256": "b" * 64,
                "names": list(FeatureVector.FEATURE_NAMES),
            },
        },
    )
    monkeypatch.setattr(
        "pysatl_expert.strategy.ml_strategy.load_model",
        lambda _: calls.append("load") or CompatibleModel(),
    )
    monkeypatch.setattr(
        "pysatl_expert.strategy.ml_strategy.validate_loaded_model",
        lambda *_: calls.append("validate"),
    )

    strategy = MLStrategy(model_path)
    prediction = strategy.predict(
        np.arange(10), _catalog_analysis({"sample_size": 10}, {"Normal": {"ks": 0.2}})
    )

    assert calls == ["verify", "load", "validate"]
    assert prediction["label"] == "Student"
    assert list(prediction["scores"]) == ["Normal", "Student"]
    assert prediction["scores"] == {"Normal": 0.3, "Student": 0.7}
    assert prediction["artifact"] == {
        "sha256": "a" * 64,
        "identifier": "model.joblib",
        "architecture": "hierarchical",
        "model_type": "hierarchical_rf",
        "feature_representation": "raw",
        "supports_incremental_update": False,
        "feature_schema": {
            "sha256": "b" * 64,
            "names": list(FeatureVector.FEATURE_NAMES),
        },
    }


def test_ml_strategy_does_not_deserialize_model_when_manifest_is_invalid(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"placeholder")
    loaded = False

    def reject(*_):
        raise ModelCompatibilityError("Model SHA-256 mismatch")

    def load(_):
        nonlocal loaded
        loaded = True

    monkeypatch.setattr("pysatl_expert.strategy.ml_strategy.verify_model_manifest", reject)
    monkeypatch.setattr("pysatl_expert.strategy.ml_strategy.load_model", load)

    with pytest.raises(ModelCompatibilityError, match="SHA-256"):
        MLStrategy(model_path)

    assert loaded is False


def test_ml_strategy_rejects_criterion_revision_before_deserialization(tmp_path, monkeypatch):
    class CompatibleModel:
        feature_names = list(FeatureVector.FEATURE_NAMES)
        family_map = {
            "SymmetricUnbounded": ["Normal", "Student"],
            "PositiveUnbounded": ["Exponential", "Gamma", "LogNormal", "Weibull"],
            "Bounded": ["Beta", "Uniform"],
        }
        stage1_features = ["normal__ks", "skew"]
        stage2_features = {
            "SymmetricUnbounded": ["normal__ks"],
            "PositiveUnbounded": ["gamma__ks"],
            "Bounded": ["beta__ks"],
        }
        classes_ = np.array(sorted(member for members in family_map.values() for member in members))

    selection_document = {
        "schema_version": 1,
        "family_map": CompatibleModel.family_map,
        "feature_schema": list(FeatureVector.FEATURE_NAMES),
        "selector": {"stage1_feature_count": 2},
        "selection": {
            "stage1_features": CompatibleModel.stage1_features,
            "stage2_features": CompatibleModel.stage2_features,
        },
    }
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"placeholder")
    monkeypatch.setattr(
        "pysatl_expert.models.model_manifest._installed_criterion_revision",
        lambda: "a" * 40,
    )
    write_model_manifest(model_path, CompatibleModel(), selection_document)
    monkeypatch.setattr(
        "pysatl_expert.models.model_manifest._installed_criterion_revision",
        lambda: "b" * 40,
    )
    loaded = False

    def load(_):
        nonlocal loaded
        loaded = True

    monkeypatch.setattr("pysatl_expert.strategy.ml_strategy.load_model", load)

    with pytest.raises(ModelCompatibilityError, match="Criterion source revision is not validated"):
        MLStrategy(model_path)

    assert loaded is False


def test_ml_strategy_uses_the_model_bundle_feature_schema(tmp_path, monkeypatch):
    class BundledModel:
        classes_ = np.array(["Normal"])
        feature_names = ["sample_size", "normal__ks"]

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"placeholder")
    monkeypatch.setattr(
        "pysatl_expert.strategy.ml_strategy.verify_model_manifest",
        lambda *_: {
            "model": {"sha256": "a" * 64, "filename": "model.joblib"},
            "feature_schema": {
                "sha256": "b" * 64,
                "names": BundledModel.feature_names,
            },
        },
    )
    monkeypatch.setattr("pysatl_expert.strategy.ml_strategy.validate_loaded_model", lambda *_: None)
    monkeypatch.setattr("pysatl_expert.strategy.ml_strategy.load_model", lambda _: BundledModel())

    strategy = MLStrategy(model_path)

    assert strategy.feature_names == BundledModel.feature_names


def _catalog_analysis(
    sample_stats: dict,
    statistics: dict[str, dict[str, float]] | None = None,
    failures: dict[str, str] | None = None,
) -> AnalysisResult:
    procedure_results: dict[str, ProcedureResult] = {}
    catalog_ids: dict[str, dict[str, str]] = {}
    for family, scores in (statistics or {}).items():
        catalog_ids[family] = {}
        for code, value in scores.items():
            key = f"{family.lower()}__{code}"
            catalog_ids[family][code] = key
            procedure_results[key] = ProcedureResult(value)
    return AnalysisResult(
        sample_stats=sample_stats,
        failures=failures or {},
        procedure_results=procedure_results,
        catalog_ids=catalog_ids,
    )


def test_recommendation_adapter_uses_manifest_order_and_runs_inference_once():
    class CountingModel:
        calls = 0

        def predict_proba(self, features):
            self.calls += 1
            assert features.shape == (1, len(FeatureVector.FEATURE_NAMES))
            assert features[0, FeatureVector.FEATURE_NAMES.index("normal__ks")] == 0.5
            return np.array([[0.75, 0.25]])

    strategy = MLStrategy.from_model(
        CountingModel(),
        feature_names=FeatureVector.FEATURE_NAMES,
        class_names=["Normal", "Student"],
    )
    analysis = _catalog_analysis({"sample_size": 100}, {"Normal": {"ks": 0.5}})

    prediction = strategy.predict(np.arange(100), analysis)

    assert prediction == {
        "label": "Normal",
        "scores": {"Normal": 0.75, "Student": 0.25},
        "evidence": {},
        "artifact": {},
    }
    assert strategy.model.calls == 1


def test_ml_strategy_rejects_absent_catalog_but_preserves_nan_features_and_scores():
    class NaNAwareModel:
        calls = 0

        def predict_proba(self, features):
            self.calls += 1
            assert features.shape == (1, 2)
            assert np.isnan(features[0, 1])
            return np.array([[0.2, 0.8]])

    strategy = MLStrategy.from_model(
        NaNAwareModel(),
        feature_names=["sample_size", "normal__ks"],
        class_names=["Normal", "Uniform"],
    )

    empty = _catalog_analysis({"sample_size": 80})
    with pytest.raises(ValueError, match="Catalog analysis has no statistic results"):
        strategy.predict(np.arange(80), empty)

    partial = _catalog_analysis(
        {"sample_size": 80, "mean": 0.5},
        {"Normal": {}},
        {"normal__ks": "criterion unavailable"},
    )
    prediction = strategy.predict(np.arange(80), partial)
    assert prediction == {
        "label": "Uniform",
        "scores": {"Normal": 0.2, "Uniform": 0.8},
        "evidence": {},
        "artifact": {},
    }
    assert strategy.model.calls == 1


def test_ml_strategy_loads_tabular_model_round_trip_and_forwards_status_codes(
    tmp_path, monkeypatch
):
    from joblib import dump as dump_model
    from sklearn.linear_model import SGDClassifier

    from pysatl_expert.core.distribution import OUTSIDE_SUPPORT_REASON
    from pysatl_expert.models.feature_preprocessors import RobustScaledMaskPreprocessor
    from pysatl_expert.models.tabular_model import TabularExpertModel

    monkeypatch.setattr(
        "pysatl_expert.models.model_manifest._installed_criterion_revision",
        lambda: "a" * 40,
    )
    rng = np.random.default_rng(11)
    X = rng.normal(size=(24, 2))
    status = np.zeros((24, 2), dtype=np.int8)
    y_idx = np.where(X[:, 0] > 0.0, 0, 1)
    preprocessor = RobustScaledMaskPreprocessor().fit(X, status_codes=status)
    est = SGDClassifier(loss="log_loss", random_state=42).fit(
        preprocessor.transform(X, status_codes=status), y_idx
    )
    model = TabularExpertModel(
        model_type="sgd_logloss",
        estimator=est,
        feature_names=["sample_size", "normal__ks"],
        classes_=["Normal", "Uniform"],
        feature_representation="robust_scaled_mask",
        preprocessor=preprocessor,
    )
    model_path = tmp_path / "flat.joblib"
    dump_model(model, model_path)
    write_model_manifest(model_path, model)

    strategy = MLStrategy(model_path)
    assert strategy.required_features == frozenset({"sample_size", "normal__ks"})
    forwarded_status_codes: list[np.ndarray | None] = []
    original_predict_proba = strategy.model.predict_proba

    def spy_predict_proba(X_in, *, status_codes=None):
        forwarded_status_codes.append(status_codes)
        return original_predict_proba(X_in, status_codes=status_codes)

    monkeypatch.setattr(strategy.model, "predict_proba", spy_predict_proba)
    analysis = _catalog_analysis(
        {"sample_size": 50},
        {"Uniform": {"ks": 0.2}},
        failures={"fit:Normal": OUTSIDE_SUPPORT_REASON},
    )
    prediction = strategy.predict(np.arange(50), analysis)
    assert prediction["label"] in {"Normal", "Uniform"}
    assert prediction["artifact"]["architecture"] == "flat"
    assert prediction["artifact"]["model_type"] == "sgd_logloss"
    assert prediction["artifact"]["feature_representation"] == "robust_scaled_mask"
    assert prediction["artifact"]["supports_incremental_update"] is True
    assert len(forwarded_status_codes) == 1
    assert forwarded_status_codes[0] is not None
    assert forwarded_status_codes[0].tolist() == [[0, 1]]


def test_ml_strategy_preserves_unsorted_tabular_class_order(tmp_path, monkeypatch):
    from joblib import dump as dump_model
    from sklearn.linear_model import SGDClassifier

    from pysatl_expert.models.tabular_model import TabularExpertModel

    monkeypatch.setattr(
        "pysatl_expert.models.model_manifest._installed_criterion_revision",
        lambda: "a" * 40,
    )
    rng = np.random.default_rng(13)
    X = rng.normal(size=(40, 2))
    # Class index 0 = Uniform (X[:, 0] > 0), class index 1 = Normal (X[:, 0] <= 0)
    y_idx = np.where(X[:, 0] > 0.0, 0, 1)
    est = SGDClassifier(loss="log_loss", random_state=42).fit(X, y_idx)
    model = TabularExpertModel(
        model_type="sgd_logloss",
        estimator=est,
        feature_names=["sample_size", "normal__ks"],
        classes_=["Uniform", "Normal"],
    )
    model_path = tmp_path / "flat_unsorted.joblib"
    dump_model(model, model_path)
    write_model_manifest(model_path, model)

    strategy = MLStrategy(model_path)

    analysis = _catalog_analysis({"sample_size": 50}, {"Normal": {"ks": 0.2}})
    expected_proba = model.predict_proba(np.array([[50.0, 0.2]]))[0]
    prediction = strategy.predict(np.arange(50), analysis)

    assert list(prediction["scores"]) == ["Uniform", "Normal"]

    assert prediction["scores"]["Uniform"] == pytest.approx(float(expected_proba[0]))
    assert prediction["scores"]["Normal"] == pytest.approx(float(expected_proba[1]))
    expected_label = "Uniform" if expected_proba[0] >= expected_proba[1] else "Normal"
    assert prediction["label"] == expected_label
