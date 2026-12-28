import joblib
import numpy as np
import pytest
from sklearn.linear_model import SGDClassifier

from pysatl_expert.models.analysis_result import AnalysisResult
from pysatl_expert.models.feature_preprocessors import (
    EmpiricalCDFPreprocessor,
    RawFeaturePreprocessor,
    RobustScaledMaskPreprocessor,
    build_feature_preprocessor,
)
from pysatl_expert.models.model_manifest import write_model_manifest
from pysatl_expert.models.tabular_model import TabularExpertModel
from pysatl_expert.strategy.ml_strategy import MLStrategy


def test_raw_preprocessor_sanitizes_infinities_and_imputes_only_when_requested():
    X_train = np.array(
        [
            [1.0, np.nan, np.nan],
            [3.0, 10.0, np.nan],
            [5.0, 20.0, np.nan],
        ],
        dtype=np.float64,
    )
    X_test = np.array([[np.inf, -np.inf, np.nan], [2.0, 15.0, 4.0]], dtype=np.float64)

    keep_nan = RawFeaturePreprocessor(impute_missing=False).fit(X_train)
    out_nan = keep_nan.transform(X_test)
    assert np.all(np.isnan(out_nan[0]))
    np.testing.assert_allclose(out_nan[1], [2.0, 15.0, 4.0])

    imputed = RawFeaturePreprocessor(impute_missing=True).fit(X_train)
    out_imp = imputed.transform(X_test)
    assert np.all(np.isfinite(out_imp))
    np.testing.assert_allclose(out_imp[0], [3.0, 15.0, 0.0])
    np.testing.assert_allclose(out_imp[1], [2.0, 15.0, 4.0])


def test_empirical_cdf_preprocessor_maps_quantiles_handles_ties_and_empty_column():
    X_train = np.array(
        [
            [0.0, 5.0, np.nan],
            [10.0, 5.0, np.nan],
            [20.0, 5.0, np.nan],
            [30.0, 5.0, np.nan],
            [40.0, 5.0, np.nan],
        ],
        dtype=np.float64,
    )
    X_test = np.array(
        [
            [-5.0, 4.0, 1.0],
            [20.0, 5.0, np.nan],
            [50.0, 6.0, np.inf],
        ],
        dtype=np.float64,
    )

    cdf_nan = EmpiricalCDFPreprocessor(n_quantiles=101, impute_missing=False).fit(X_train)
    out_nan = cdf_nan.transform(X_test)
    np.testing.assert_allclose(out_nan[:, 0], [0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(out_nan[:, 1], [0.0, 0.5, 1.0], atol=1e-6)
    assert np.all(np.isnan(out_nan[:, 2]))

    cdf_imp = EmpiricalCDFPreprocessor(n_quantiles=101, impute_missing=True).fit(X_train)
    out_imp = cdf_imp.transform(X_test)
    assert np.all(np.isfinite(out_imp))
    np.testing.assert_allclose(out_imp[:, 2], [0.5, 0.5, 0.5])


def test_robust_scaled_mask_distinguishes_status_codes_and_falls_back_on_zero_iqr():
    # Col 0: normal spread; Col 1: zero IQR but non-zero std; Col 2: constant
    X_train = np.array(
        [
            [0.0, 1.0, 7.0],
            [1.0, 1.0, 7.0],
            [2.0, 1.0, 7.0],
            [3.0, 1.0, 7.0],
            [4.0, 9.0, 7.0],
        ],
        dtype=np.float64,
    )
    prep = RobustScaledMaskPreprocessor().fit(X_train)
    assert prep.scales_ is not None
    assert prep.scales_[0] == pytest.approx(2.0)
    assert prep.scales_[1] > 0.0
    assert prep.scales_[2] == pytest.approx(1.0)

    X_test = np.array([[1000.0, np.nan, np.nan], [2.0, 9.0, 7.0]], dtype=np.float64)
    codes = np.array([[0, 1, 2], [0, 0, 0]], dtype=np.int8)
    out = prep.transform(X_test, status_codes=codes)

    assert out.shape == (2, 9)
    assert np.all(np.isfinite(out))
    # Row 0: col 0 is large positive finite, col 1 inapplicable, col 2 failed
    assert out[0, 0] > out[1, 0] == pytest.approx(0.0)
    assert out[0, 1] == 0.0 and out[0, 2] == 0.0
    np.testing.assert_array_equal(out[0, 3:6], [0.0, 1.0, 0.0])  # is_inapplicable
    np.testing.assert_array_equal(out[0, 6:9], [0.0, 0.0, 1.0])  # is_failed

    # Fallback without status_codes: NaN goes to is_failed, is_inapplicable stays 0
    out_no_codes = prep.transform(X_test)
    np.testing.assert_array_equal(out_no_codes[0, 3:6], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(out_no_codes[0, 6:9], [0.0, 1.0, 1.0])


def test_preprocessors_reject_unfitted_shape_mismatch_and_unknown_name():
    prep = build_feature_preprocessor("robust_scaled_mask")
    with pytest.raises(RuntimeError, match="fitted"):
        prep.transform(np.ones((2, 3)))

    prep.fit(np.ones((4, 3)))
    with pytest.raises(ValueError, match="columns"):
        prep.transform(np.ones((2, 2)))
    with pytest.raises(ValueError, match="status_codes shape"):
        prep.transform(np.ones((2, 3)), status_codes=np.zeros((2, 2), dtype=np.int8))

    with pytest.raises(ValueError, match="Unsupported feature_representation"):
        build_feature_preprocessor("unknown_repr")


def test_robust_scaled_mask_round_trip_inside_tabular_model_and_ml_strategy(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pysatl_expert.models.model_manifest._installed_criterion_revision",
        lambda: "a" * 40,
    )
    rng = np.random.default_rng(19)
    X_raw = rng.normal(size=(60, 2))
    codes = np.zeros((60, 2), dtype=np.int8)
    # Inject inapplicable and failed patterns correlated with class
    X_raw[:15, 1] = np.nan
    codes[:15, 1] = 1
    y = np.where(X_raw[:, 0] > 0.0, "Normal", "Exponential")

    prep = build_feature_preprocessor("robust_scaled_mask").fit(X_raw, status_codes=codes)
    X_t = prep.transform(X_raw, status_codes=codes)
    est = SGDClassifier(loss="log_loss", random_state=42).fit(X_t, y)

    model = TabularExpertModel(
        model_type="sgd_logloss",
        estimator=est,
        feature_names=["sample_size", "exponential__ks"],
        classes_=est.classes_.tolist(),
        feature_representation="robust_scaled_mask",
        preprocessor=prep,
    )
    model_path = tmp_path / "robust_sgd.joblib"
    joblib.dump(model, model_path)
    write_model_manifest(model_path, model)

    strategy = MLStrategy(model_path)
    analysis = AnalysisResult(
        sample_stats={"sample_size": 100},
        parameters={},
        statistics={"Exponential": {}},
        failures={"fit:Exponential": "sample outside distribution support"},
    )
    prediction = strategy.predict(np.arange(100), analysis)
    assert prediction["label"] in {"Normal", "Exponential"}
    assert prediction["artifact"]["feature_representation"] == "robust_scaled_mask"
    assert sum(prediction["scores"].values()) == pytest.approx(1.0)


def test_preprocessors_stay_finite_on_extreme_float64_values():
    ecdf = EmpiricalCDFPreprocessor(n_quantiles=5).fit(np.array([[1.0], [10.0], [1e40]]))
    ecdf_out = ecdf.transform(np.array([[1e39], [1e40]]))
    assert ecdf_out[1, 0] > 0.9

    robust = RobustScaledMaskPreprocessor().fit(np.array([[0.0], [0.5], [1.0]]))
    robust_out = robust.transform(np.array([[1e308], [-1e308]]))
    assert np.all(np.isfinite(robust_out))
    assert robust_out[0, 0] > 700.0
    assert robust_out[1, 0] < -700.0
