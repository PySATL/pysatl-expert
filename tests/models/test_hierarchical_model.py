import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from pysatl_expert.models.hierarchical_model import HierarchicalExpertModel


class _FixedForest:
    def __init__(self, classes, probabilities):
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray(probabilities)
        self.calls = 0

    def predict_proba(self, features):
        self.calls += 1
        assert len(features) == len(self.probabilities)
        return self.probabilities


def _training_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    labels = np.repeat(["A", "B", "C", "D"], 8)
    class_centers = {"A": 0.0, "B": 1.0, "C": 3.0, "D": 4.0}
    values = np.array(
        [[class_centers[label] + rng.normal(0, 0.05), rng.normal(0, 0.05)] for label in labels]
    )
    return pd.DataFrame(values, columns=["shape", "aux"]), pd.Series(labels)


def test_hierarchical_model_fits_predicts_and_returns_normalized_probabilities():
    features, target = _training_data()
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})

    stage1, stage2 = model.select_features(
        features, target, n_stage1=None, n_stage2=None, n_estimators=3, n_jobs=1
    )
    model.fit_selected(
        features,
        target,
        stage1_features=stage1,
        stage2_features=stage2,
        n_estimators=3,
        n_jobs=1,
    )
    probabilities = model.predict_proba(features)
    predictions = model.predict(features)

    assert probabilities.shape == (len(features), 4)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(predictions) <= {"A", "B", "C", "D"}


def test_hierarchical_model_supports_missing_raw_statistics() -> None:
    features, target = _training_data()
    features.loc[features.index[::3], "aux"] = np.nan
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})

    stage1, stage2 = model.select_features(
        features, target, n_stage1=None, n_stage2=None, n_estimators=3, n_jobs=1
    )
    model.fit_selected(
        features,
        target,
        stage1_features=stage1,
        stage2_features=stage2,
        n_estimators=3,
        n_jobs=1,
    )
    probabilities = model.predict_proba(features.iloc[:2])

    assert probabilities.shape == (2, 4)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_hierarchical_model_rejects_duplicate_distribution_in_family_map():
    with pytest.raises(ValueError, match="more than one family"):
        HierarchicalExpertModel({"first": ["A", "B"], "second": ["B", "C"]})


def test_hierarchical_forward_returns_stage_evidence_from_the_same_forest_pass(monkeypatch):
    from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
    from pysatl_expert.strategy.ml_strategy import MLStrategy

    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C"]})
    model.feature_names = ["sample_size", "normal__ks"]
    model.stage1_features = ["sample_size", "normal__ks"]
    model.stage1_model = _FixedForest(["high", "low"], [[0.4, 0.6]])
    model.stage2_features = {"low": ["sample_size"]}
    model.stage2_models = {"low": _FixedForest(["A", "B"], [[0.2, 0.8]])}
    analysis = AnalysisResult(
        sample_stats={"sample_size": 10.0},
        procedure_results={"normal__ks": ProcedureResult(20.0)},
        catalog_ids={"Normal": {"ks": "normal__ks"}},
    )
    strategy = MLStrategy.from_model(model, feature_names=model.feature_names)

    prediction = strategy.predict(np.arange(10), analysis)

    assert prediction["label"] == "B"
    assert prediction["scores"] == {
        "A": pytest.approx(0.12, rel=0, abs=1e-15),
        "B": pytest.approx(0.48, rel=0, abs=1e-15),
        "C": pytest.approx(0.4, rel=0, abs=1e-15),
    }
    assert prediction["evidence"] == {
        "stage1_scores": {"high": 0.4, "low": 0.6},
        "stage2_scores": {"low": {"A": 0.2, "B": 0.8}, "high": {"C": 1.0}},
        "stage1_features": {"sample_size": 10.0, "normal__ks": 20.0},
        "stage2_features": {"low": {"sample_size": 10.0}, "high": {}},
    }
    assert model.stage1_model.calls == 1
    assert model.stage2_models["low"].calls == 1

    def reject_feature_map(_):
        raise AssertionError("predict_proba should not build evidence feature maps")

    monkeypatch.setattr(pd.Series, "to_dict", reject_feature_map)
    row = pd.DataFrame([[10.0, 20.0]], columns=model.feature_names)
    public_probabilities = model.predict_proba(row)
    np.testing.assert_allclose(public_probabilities, [[0.12, 0.48, 0.4]], rtol=0, atol=1e-15)
    assert model.stage1_model.calls == 2
    assert model.stage2_models["low"].calls == 2


def test_hierarchical_model_requires_family_map_to_match_training_targets():
    features, target = _training_data()
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C"]})

    with pytest.raises(ValueError, match="family map does not match"):
        model.select_features(features, target)


def test_hierarchical_model_rejects_ndarray_with_wrong_feature_count():
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})
    model.feature_names = ["shape", "aux"]

    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict(np.zeros((1, 3)))


def test_hierarchical_model_never_selects_numerically_unstable_features():
    features, target = _training_data()
    features["normal__glb"] = np.tile([0.0, 1.0], len(features) // 2)
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})

    stage1_features, stage2_features = model.select_features(
        features,
        target,
        n_stage1=None,
        n_stage2=None,
        n_estimators=1,
        n_jobs=1,
    )

    assert "normal__glb" not in stage1_features
    assert all("normal__glb" not in family_features for family_features in stage2_features.values())


def test_hierarchical_model_trains_final_forests_on_explicit_features():
    features, target = _training_data()
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})

    model.fit_selected(
        features,
        target,
        stage1_features=["shape"],
        stage2_features={"low": ["aux"], "high": ["shape"]},
        n_estimators=7,
        n_jobs=1,
    )

    assert model.stage1_features == ["shape"]
    assert model.stage2_features == {"low": ["aux"], "high": ["shape"]}
    assert model.stage1_model.n_features_in_ == 1
    assert all(forest.n_features_in_ == 1 for forest in model.stage2_models.values())
    assert model.stage1_model.n_estimators == 7
    assert model.stage1_model.n_jobs == 1
    assert all(forest.n_estimators == 7 for forest in model.stage2_models.values())
    assert all(forest.n_jobs == 1 for forest in model.stage2_models.values())


def test_hierarchical_model_rejects_invalid_explicit_feature_selection():
    features, target = _training_data()
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})

    with pytest.raises(ValueError, match="missing Stage 2 selections"):
        model.fit_selected(
            features,
            target,
            stage1_features=["shape"],
            stage2_features={"low": ["aux"]},
        )

    with pytest.raises(ValueError, match="unknown feature"):
        model.fit_selected(
            features,
            target,
            stage1_features=["unknown"],
            stage2_features={"low": ["aux"], "high": ["shape"]},
        )


def test_feature_selection_supports_per_family_budgets_and_complete_stage2():
    features, target = _training_data()
    features["third"] = np.linspace(0.0, 1.0, len(features))
    features.loc[target == "A", "aux"] = np.nan
    model = HierarchicalExpertModel({"low": ["A", "B"], "high": ["C", "D"]})

    stage1, stage2 = model.select_features(
        features,
        target,
        n_stage1=2,
        n_stage2={"low": 1, "high": 2},
        complete_stage2=True,
        n_estimators=7,
        n_jobs=1,
    )

    assert len(stage1) == 2
    assert len(stage2["low"]) == 1
    assert len(stage2["high"]) == 2
    assert "aux" not in stage2["low"]


def test_batched_selection_returns_zero_importance_for_constant_features():
    result = HierarchicalExpertModel._batched_feature_importances(
        np.ones((10, 3)), np.arange(10) % 2, n_estimators=3, n_jobs=1, batch_size=2
    )
    np.testing.assert_array_equal(result, np.zeros(3))


@pytest.mark.research
def test_batched_selection_importances_match_one_complete_forest():
    rng = np.random.RandomState(7)
    features = rng.normal(size=(1_000, 12)).astype(np.float32)
    target = (
        features[:, 0] + 0.7 * features[:, 3] + rng.normal(size=len(features)) * 0.2 > 0
    ).astype(int)
    complete_forest = RandomForestClassifier(
        n_estimators=37,
        max_depth=15,
        bootstrap=True,
        random_state=42,
        n_jobs=1,
    ).fit(features, target)

    batched_importances = HierarchicalExpertModel._batched_feature_importances(
        features,
        target,
        n_estimators=37,
        n_jobs=1,
        batch_size=7,
    )

    np.testing.assert_array_equal(
        batched_importances,
        complete_forest.feature_importances_,
    )


def test_hierarchical_model_declares_required_features():
    model = HierarchicalExpertModel({"A": ["Normal", "Student"], "B": ["Beta", "Uniform"]})
    model.stage1_features = ["sample_size", "normal__ks"]
    model.stage2_features = {"A": ["normal__ks", "student__ks"], "B": ["beta__ks"]}

    assert model.supports_incremental_update is False
    assert model.required_features == frozenset(
        {"sample_size", "normal__ks", "student__ks", "beta__ks"}
    )
