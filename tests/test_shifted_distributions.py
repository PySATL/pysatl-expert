import numpy as np
import pytest

from pysatl_expert.core.distribution import OUTSIDE_SUPPORT_REASON
from pysatl_expert.core.pipeline_components import PipelineComponents
from pysatl_expert.criteria.selectors.selector import CriterionSelector
from pysatl_expert.distributions import create_all_distributions
from pysatl_expert.distributions.beta import BetaDistribution
from pysatl_expert.distributions.exponential import ExponentialDistribution
from pysatl_expert.distributions.gamma import GammaDistribution
from pysatl_expert.distributions.log_normal import LogNormalDistribution
from pysatl_expert.distributions.normal import NormalDistribution
from pysatl_expert.distributions.student import StudentDistribution
from pysatl_expert.distributions.uniform import UniformDistribution
from pysatl_expert.distributions.weibull import WeibullDistribution
from pysatl_expert.models.feature_extractor import FeatureExtractor
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.pipeline import DistributionPipeline


def test_analyze_catalog_rejects_negative_data_for_fixed_origin_and_beta():
    distributions = [
        ExponentialDistribution(),
        WeibullDistribution(),
        GammaDistribution(),
        LogNormalDistribution(),
        BetaDistribution(),
    ]
    components = PipelineComponents(
        distributions=distributions,
        criterion_selector=CriterionSelector(feature_names=["exponential__ks"]),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    result = DistributionPipeline(components).analyze_catalog(np.array([-3.5, 0.5, 2.0, 10.2]))

    assert result.parameters == {}
    for dist in distributions:
        assert result.failures[f"fit:{dist.name}"] == OUTSIDE_SUPPORT_REASON


@pytest.mark.parametrize(
    "sample",
    [
        np.array([0.0, 0.25, 0.5]),
        np.array([0.5, 0.75, 1.0]),
        np.array([0.1, 0.5, 1.2]),
    ],
    ids=["zero-endpoint", "one-endpoint", "above-one"],
)
def test_analyze_catalog_rejects_beta_outside_open_unit_interval(sample):
    components = PipelineComponents(
        distributions=[BetaDistribution()],
        criterion_selector=CriterionSelector(feature_names=["beta__ks"]),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    result = DistributionPipeline(components).analyze_catalog(sample)

    assert "Beta" not in result.parameters
    assert result.failures["fit:Beta"] == OUTSIDE_SUPPORT_REASON


def test_analyze_catalog_accepts_beta_inside_open_unit_interval():
    components = PipelineComponents(
        distributions=[BetaDistribution()],
        criterion_selector=CriterionSelector(feature_names=["beta__ks"]),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    result = DistributionPipeline(components).analyze_catalog(np.array([0.1, 0.35, 0.6, 0.9]))

    assert "Beta" in result.parameters
    assert "fit:Beta" not in result.failures
    assert np.isfinite(result.statistics["Beta"]["ks"])


@pytest.mark.parametrize(
    "distribution",
    [
        ExponentialDistribution(),
        WeibullDistribution(),
        GammaDistribution(),
        LogNormalDistribution(),
    ],
)
def test_fixed_origin_distribution_fit_keeps_positive_observations_inside_support(
    distribution,
):
    sample = np.array([0.2, 0.5, 0.9, 1.7, 2.5, 4.0])

    params = distribution.fit(sample)
    cdf_values = distribution.cdf(sample, params)

    assert params["loc"] == 0.0
    assert params["scale"] > 0
    assert np.all(np.isfinite(cdf_values))
    assert np.all((0.0 < cdf_values) & (cdf_values <= 1.0))


def test_selected_seven_ks_raw_statistics_are_scale_invariant():
    selected_ks = [
        "normal__ks",
        "exponential__ks",
        "weibull__ks",
        "uniform__ks",
        "student__ks",
        "gamma__ks",
        "lognormal__ks",
    ]
    feature_names = [*FeatureVector.STAT_KEYS, *selected_ks]
    components = PipelineComponents(
        distributions=[
            NormalDistribution(),
            ExponentialDistribution(),
            WeibullDistribution(),
            UniformDistribution(),
            StudentDistribution(),
            GammaDistribution(),
            LogNormalDistribution(),
        ],
        criterion_selector=CriterionSelector(feature_names=selected_ks),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    pipeline = DistributionPipeline(components)
    data = np.random.default_rng(20260914).lognormal(0.5, 0.75, size=200) + 2.0

    base = pipeline.analyze_catalog(data)
    transformed = pipeline.analyze_catalog(7.0 * data)
    base_values = np.asarray(
        FeatureVector(base.sample_stats, base.statistics).as_flat_list(feature_names=feature_names)
    )
    transformed_values = np.asarray(
        FeatureVector(transformed.sample_stats, transformed.statistics).as_flat_list(
            feature_names=feature_names
        )
    )

    assert base_values.shape == transformed_values.shape == (len(feature_names),)
    assert np.isfinite(base_values).all()
    assert np.isfinite(transformed_values).all()
    assert set(base.failures).isdisjoint(selected_ks)
    assert set(transformed.failures).isdisjoint(selected_ks)
    base_by_distribution = {
        name.lower().replace("_", ""): scores for name, scores in base.statistics.items()
    }
    transformed_by_distribution = {
        name.lower().replace("_", ""): scores for name, scores in transformed.statistics.items()
    }
    for distribution, criterion in (feature.split("__") for feature in selected_ks):
        assert criterion in base_by_distribution[distribution]
        assert criterion in transformed_by_distribution[distribution]
    np.testing.assert_allclose(transformed_values, base_values, rtol=1e-7, atol=1e-7)


def test_analyze_sample_records_support_exclusion_without_calling_fit_on_zero_boundary():
    components = PipelineComponents(
        distributions=create_all_distributions(),
        criterion_selector=CriterionSelector(feature_names=["normal__ks", "exponential__ks"]),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    pipeline = DistributionPipeline(components)
    sample = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

    result = pipeline.analyze_catalog(sample)

    assert set(result.parameters) == {"Normal", "Student", "Laplace", "Hyperbolic", "Uniform"}
    for positive_or_beta in (
        "Exponential",
        "Gamma",
        "LogNormal",
        "Weibull",
        "Pareto",
        "LogLogistic",
        "InverseGamma",
        "ExponentiatedWeibull",
        "Beta",
    ):
        assert result.failures[f"fit:{positive_or_beta}"] == "sample outside distribution support"
    assert "ks" in result.statistics["Normal"]
    assert result.statistics["Exponential"] == {}


def test_analyze_sample_shift_warning_and_zero_iqr_safety():
    components = PipelineComponents(
        distributions=[NormalDistribution()],
        criterion_selector=CriterionSelector(feature_names=["normal__ks"]),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    pipeline = DistributionPipeline(components)
    rng = np.random.default_rng(123)

    shifted = 100.0 + rng.normal(loc=0.0, scale=1.0, size=100)
    shifted_res = pipeline.analyze_catalog(shifted)
    assert len(shifted_res.warnings) == 1
    assert "min/IQR > 5.0" in shifted_res.warnings[0]

    near_zero = rng.exponential(scale=1.0, size=100)
    near_zero_res = pipeline.analyze_catalog(near_zero)
    assert near_zero_res.warnings == []

    zero_iqr = np.array([10.0] * 18 + [1.0, 20.0])
    zero_iqr_res = pipeline.analyze_catalog(zero_iqr)
    assert zero_iqr_res.warnings == []
