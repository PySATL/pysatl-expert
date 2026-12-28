from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from pysatl_expert.core.pipeline_components import PipelineComponents
from pysatl_expert.core.recommendation import ProcedureRequest
from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
from pysatl_expert.models.feature_extractor import FeatureExtractor
from pysatl_expert.pipeline import DistributionPipeline


def make_pipeline():
    return DistributionPipeline(PipelineComponents([], None, None, FeatureExtractor()))


def test_analyze_procedures_returns_analysis_without_prediction():
    pipeline = make_pipeline()
    procedure = SimpleNamespace(calculate=MagicMock(return_value=7.5))

    result = pipeline.analyze_procedures(
        [1, 2, 3, 4], required_statistics=["custom"], procedures={"custom": procedure}
    )

    assert isinstance(result, AnalysisResult)
    assert list(result.procedure_results) == ["custom"]
    assert result.procedure_results["custom"].statistic == 7.5
    procedure.calculate.assert_called_once()


def test_procedure_result_rejects_boolean_as_statistic():
    with pytest.raises(TypeError, match="finite real scalar"):
        ProcedureResult(statistic=True)


def test_procedure_request_records_optional_unavailable_p_value():
    pipeline = make_pipeline()
    procedure = SimpleNamespace(
        evaluate=MagicMock(
            return_value=ProcedureResult(
                statistic=3.0,
                alternative="greater",
                calibration_error="p-value unavailable",
            )
        )
    )

    result = pipeline.analyze_procedures(
        [1, 2, 3, 4],
        required_statistics=["custom"],
        procedures={"custom": procedure},
        procedure_requests={"custom": ProcedureRequest(p_value=True, required=False)},
    )

    assert result.procedure_results["custom"].statistic == 3.0
    assert result.procedure_results["custom"].calibration_error == "p-value unavailable"


def test_invalid_configuration_precedes_procedure_calls():
    pipeline = make_pipeline()
    procedure = SimpleNamespace(calculate=MagicMock())

    with pytest.raises(ValueError, match="Unavailable statistics"):
        pipeline.analyze_procedures(
            [1, 2, 3, 4],
            required_statistics=["missing"],
            procedures={"custom": procedure},
        )

    procedure.calculate.assert_not_called()


def test_invalid_sample_precedes_procedure_execution():
    pipeline = make_pipeline()
    procedure = SimpleNamespace(evaluate=MagicMock())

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


def test_unavailable_field_cannot_also_be_returned():
    with pytest.raises(ValueError, match="both available and unavailable"):
        ProcedureResult(
            statistic=0.9,
            alternative="less",
            p_value=0.1,
            calibration_method="test",
            unavailable={"p_value": "missing"},
        )


def test_analyze_procedures_does_not_emit_shift_warning_without_catalog_distributions():
    pipeline = make_pipeline()
    procedure = SimpleNamespace(calculate=MagicMock(return_value=1.25))

    result = pipeline.analyze_procedures(
        [100.0, 101.0, 102.0, 103.0],
        required_statistics=["custom"],
        procedures={"custom": procedure},
    )

    assert result.warnings == []
    assert list(result.procedure_results) == ["custom"]
    assert result.procedure_results["custom"].statistic == 1.25


def test_seeded_calibration_disabled_reexecutes_when_calibration_enabled():
    pipeline = make_pipeline()
    sample = [1.0, 2.0, 3.0, 4.0]
    seeded = AnalysisResult(
        {"min": 1.0, "max": 4.0},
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
    procedure = SimpleNamespace(
        matches_identity=lambda _previous: True,
        evaluate=MagicMock(
            return_value=ProcedureResult(
                statistic=2.0,
                alternative="greater",
                p_value=0.25,
                calibration_method="exact",
            )
        ),
    )
    method = SimpleNamespace(
        required_statistics=["custom"],
        procedure_requests={"custom": ProcedureRequest(p_value=True, required=True)},
        predict=MagicMock(return_value="Normal"),
    )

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
