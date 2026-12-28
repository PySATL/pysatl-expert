from unittest.mock import Mock

import numpy as np
import pytest

from pysatl_expert.core.recommendation import ProcedureRequest
from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
from pysatl_expert.pipeline import DistributionPipeline


def make_pipeline():
    components = Mock()
    components.feature_extractor.calculate_sample_stats.return_value = {
        "min": 1.0,
        "max": 4.0,
        "mean": 2.5,
    }
    return DistributionPipeline(components), components


def test_analyze_procedures_returns_analysis_without_prediction():
    pipeline, _ = make_pipeline()
    procedure = Mock()
    procedure.calculate.return_value = 7.5

    result = pipeline.analyze_procedures(
        [1, 2, 3, 4], required_statistics=["custom"], procedures={"custom": procedure}
    )

    assert isinstance(result, AnalysisResult)
    assert result.special_statistics == {"custom": 7.5}
    procedure.calculate.assert_called_once()


def test_procedure_result_rejects_boolean_as_statistic():
    with pytest.raises(TypeError, match="finite real scalar"):
        ProcedureResult(statistic=True)


def test_procedure_request_records_optional_unavailable_p_value():
    pipeline, _ = make_pipeline()
    procedure = Mock()
    procedure.evaluate.return_value = ProcedureResult(
        statistic=3.0,
        alternative="greater",
        calibration_error="p-value unavailable",
    )

    result = pipeline.analyze_procedures(
        [1, 2, 3, 4],
        required_statistics=["custom"],
        procedures={"custom": procedure},
        procedure_requests={"custom": ProcedureRequest(p_value=True, required=False)},
    )

    assert result.special_statistics["custom"] == 3.0
    assert result.calibration_failures["custom"] == "p-value unavailable"


def test_invalid_configuration_precedes_procedure_calls():
    pipeline, _ = make_pipeline()
    procedure = Mock()

    with pytest.raises(ValueError, match="Unavailable statistics"):
        pipeline.analyze_procedures(
            [1, 2, 3, 4],
            required_statistics=["missing"],
            procedures={"custom": procedure},
        )

    procedure.calculate.assert_not_called()


def test_invalid_sample_precedes_procedure_execution():
    pipeline, _ = make_pipeline()
    procedure = Mock()

    with pytest.raises(ValueError, match="non-constant"):
        pipeline.analyze_procedures(
            np.array([2.0, 2.0]),
            required_statistics=["custom"],
            procedures={"custom": procedure},
            procedure_requests={"custom": ProcedureRequest(p_value=True)},
            allow_calibration=True,
        )

    procedure.evaluate.assert_not_called()


def test_procedure_result_rejects_booleans_in_calibration_fields():
    with pytest.raises(ValueError, match="p-value"):
        ProcedureResult(
            statistic=1.0,
            alternative="two-sided",
            calibration_method="mc",
            p_value=True,
        )
    with pytest.raises(ValueError, match="Critical values must be finite"):
        ProcedureResult(
            statistic=1.0,
            alternative="greater",
            calibration_method="mc",
            critical_values=(True,),
            alpha=0.05,
        )
    with pytest.raises(ValueError, match="0 < alpha < 1"):
        ProcedureResult(
            statistic=1.0,
            alternative="greater",
            calibration_method="mc",
            critical_values=(1.5,),
            alpha=True,
        )


def test_analyze_procedures_does_not_emit_shift_warning_without_catalog_distributions():
    from pysatl_expert.core.pipeline_components import PipelineComponents
    from pysatl_expert.models.feature_extractor import FeatureExtractor

    pipeline = DistributionPipeline(PipelineComponents([], None, None, FeatureExtractor()))
    procedure = Mock()
    procedure.calculate.return_value = 1.25

    result = pipeline.analyze_procedures(
        [100.0, 101.0, 102.0, 103.0],
        required_statistics=["custom"],
        procedures={"custom": procedure},
    )

    assert result.warnings == []
    assert result.special_statistics == {"custom": 1.25}


def test_seeded_calibration_disabled_reexecutes_when_calibration_enabled():
    pipeline, _ = make_pipeline()
    sample = [1.0, 2.0, 3.0, 4.0]
    seeded = AnalysisResult(
        {"min": 1.0, "max": 4.0},
        {},
        {},
        {},
        procedure_results={
            "custom": ProcedureResult(
                statistic=2.0,
                alternative="greater",
                unavailable={"p_value": "calibration not enabled"},
            )
        },
        sample_snapshot=tuple(sample),
    )
    procedure = Mock()
    procedure.matches_identity.return_value = True
    procedure.evaluate.return_value = ProcedureResult(
        statistic=2.0,
        alternative="greater",
        p_value=0.25,
        calibration_method="exact",
    )
    method = Mock()
    method.required_statistics = ["custom"]
    method.procedure_requests = {"custom": ProcedureRequest(p_value=True, required=True)}
    method.predict.return_value = "Normal"

    recommendation = pipeline.recommend(
        sample,
        method=method,
        procedures={"custom": procedure},
        allow_calibration=True,
        analysis_provider=lambda _data: seeded,
    )

    assert recommendation.error is None
    assert recommendation.prediction == "Normal"
    assert recommendation.analysis.procedure_results["custom"].p_value == 0.25
    procedure.evaluate.assert_called_once()
