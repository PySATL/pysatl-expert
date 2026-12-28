from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import pytest
from matplotlib.figure import Figure

from pysatl_expert.models.analysis_result import (
    AnalysisResult,
    ProcedureResult,
    RecommendationResult,
)
from pysatl_expert.reporting.common import get_scipy_dist
from pysatl_expert.reporting.plot import generate_plot_report
from pysatl_expert.reporting.result_report import (
    ReportOptions,
    render_result_report,
    write_result_pdf,
)


def _capture_pdf_pages(monkeypatch) -> list[list[str]]:
    captured_pages: list[list[str]] = []

    class CapturingPdf:
        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def savefig(self, figure):
            texts = [text.get_text() for text in figure.texts]
            for axis in figure.axes:
                texts.extend(item.get_text() for item in axis.texts)
                if axis.get_title():
                    texts.append(axis.get_title())
                for table in axis.tables:
                    texts.extend(cell.get_text().get_text() for cell in table.get_celld().values())
            captured_pages.append(texts)

    monkeypatch.setattr("pysatl_expert.reporting._pdf_layout.PdfPages", CapturingPdf)
    return captured_pages


def analysis(marker="primary"):
    return AnalysisResult(
        sample_stats={"n": 3, "mean": 0.25},
        parameters={marker: 1.5},
        failures={"fit:Gamma": "fit failed"},
        procedure_results={
            "procedure": ProcedureResult(
                statistic=0.4,
                alternative="greater",
                p_value=1e-12,
                alpha=0.05,
                source="adapter",
                hypothesis=(("shape", 2.0),),
                configuration={"mode": "small"},
                parameter_mode="fitted",
                calibration_method="external-calibrator",
                calibration_error="optional calibration unavailable",
                unavailable={"critical_values": "provider did not return bounds"},
            )
        },
    )


def test_options_are_immutable_and_explicit_sections_override_order():
    opts = ReportOptions(detail="summary", sections=["recommendation", "sample"], precision=2)
    result = RecommendationResult(analysis(), "Normal")
    text = render_result_report(result, opts)
    assert text.index("Recommendation\n") < text.index("Sample summary\n")
    assert "Fit parameters\n" not in text
    assert opts.sections == ("recommendation", "sample")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"detail": "brief"},
        {"sections": ["unknown"]},
        {"sections": ["sample", "sample"]},
        {"sections": "sample"},
        {"precision": -1},
        {"precision": True},
    ],
)
def test_invalid_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ReportOptions(**kwargs)


def test_summary_keeps_failures_and_unavailable_status_and_small_p_value():
    summary = render_result_report(analysis())
    full = render_result_report(analysis(), ReportOptions(detail="full"))
    assert "1.0000e-12" in full
    assert "Diagnostics\n" not in summary
    assert "Analysis failures (analysis): fit:Gamma: fit failed" in summary
    assert "Unavailable procedure results (analysis): procedure.critical_values" in summary
    assert "Procedure calibration errors" in summary
    assert "Diagnostics\n" in full
    assert "Sample size | 3" in full
    assert "Sample size | 3.0000" not in full
    assert "Analysis failures (analysis): fit:Gamma: fit failed" in full
    assert "Unavailable procedure.critical_values" in full
    assert "Parameter mode: fitted" in full
    assert "Procedure calibration error" in full


def test_catalog_fact_is_reported_once_with_provenance():
    from pysatl_expert.app import analyze_sample

    result = analyze_sample(
        [0.1, 0.3, 0.8, 1.2, 1.7, 2.1],
        distributions=["Normal"],
        statistics=["normal__ad"],
    )
    text = render_result_report(result, ReportOptions(detail="full"))

    assert "Normal.ad" not in text
    rows = [line for line in text.splitlines() if "normal__ad" in line and "|" in line]
    assert len(rows) == 1
    assert "AD_NORMALITY_GOODNESS_OF_FIT" in text
    assert "Parameter mode: family" in text


def test_arbitrary_prediction_requires_explicit_formatter():
    class Secret:
        def __str__(self):
            raise AssertionError("must not call arbitrary __str__")

    result = RecommendationResult(analysis(), Secret())
    text = render_result_report(result)
    assert "unsupported type Secret" in text
    custom = render_result_report(
        result, ReportOptions(prediction_formatter=lambda obj: "custom answer")
    )
    assert "custom answer" in custom


def test_canonical_label_scores_render_as_recommendation_and_shared_class_score_table():
    scores = {
        "Beta": 0.025837551965687582,
        "Exponential": 0.00014732995853231298,
        "Gamma": 0.007349934888968124,
        "LogNormal": 0.00014435818885693655,
        "Normal": 3.3920800726341644e-05,
        "Student": 9.114768996378478e-06,
        "Uniform": 0.9589322594827658,
        "Weibull": 0.0075455299454668424,
    }
    result = RecommendationResult(analysis(), {"label": "Uniform", "scores": scores})

    text = render_result_report(result)

    assert "Answer: Uniform" in text
    header = next(
        line for line in text.splitlines() if line.strip().startswith("Class") and "|" in line
    )
    assert [cell.strip() for cell in header.split("|")] == ["Class", "Score"]
    assert "Beta" in text and "0.0258" in text
    assert "Uniform" in text and "0.9589" in text
    assert "Weibull" in text and "0.0075" in text
    assert "scores:" not in text

    custom = render_result_report(
        result, ReportOptions(prediction_formatter=lambda prediction: "custom scores")
    )
    assert "Answer: custom scores" in custom
    assert not any(line.strip().startswith("Class") and "|" in line for line in custom.splitlines())


def test_suppressed_recommendation_does_not_inspect_prediction_mapping():
    class UnreadablePrediction(Mapping):
        def __getitem__(self, key):
            raise AssertionError("suppressed prediction was inspected")

        def __iter__(self):
            raise AssertionError("suppressed prediction was inspected")

        def __len__(self):
            raise AssertionError("suppressed prediction was inspected")

    result = RecommendationResult(analysis(), UnreadablePrediction())

    text = render_result_report(result, ReportOptions(sections=[]))

    assert "Answer: available" in text
    assert "Recommendation\n" not in text


def test_procedure_table_heading_stays_with_multiple_rows_after_low_content(tmp_path, monkeypatch):
    captured_pages = _capture_pdf_pages(monkeypatch)
    result = AnalysisResult(
        procedure_results={
            f"metric_{index}": ProcedureResult(
                statistic=0.5,
                source="adapter",
                alternative="greater",
                parameter_mode="fitted" if index < 6 else None,
            )
            for index in range(8)
        },
    )

    write_result_pdf(
        result,
        tmp_path / "captured.pdf",
        ReportOptions(detail="full", sections=["provenance", "procedures"]),
    )

    procedure_pages = [
        page
        for page in captured_pages
        if "Procedure results" in page or "Procedure results (continued)" in page
    ]
    first_page = procedure_pages[0]
    procedure_rows = [text for text in first_page if text.startswith("metric_")]
    assert len(captured_pages) >= 2
    assert "Procedure / statistic" in first_page
    assert "metric_0" in procedure_rows
    assert len(procedure_rows) > 1


def test_standalone_recommendation_error_survives_section_override():
    result = RecommendationResult(analysis(), None, error="prediction could not be produced")
    text = render_result_report(result, ReportOptions(sections=[]))
    assert "Answer: error - prediction could not be produced" in text
    assert "Recommendation\n" not in text


def test_rendering_does_not_mutate_result():
    result = RecommendationResult(analysis(), {"label": np.int64(2), "scores": {np.int64(2): 0.8}})
    before = deepcopy(result)
    render_result_report(result, ReportOptions(detail="full"))
    assert result == before


def test_pdf_is_written_only_to_requested_path_and_contains_report_text(tmp_path):
    result = RecommendationResult(analysis(), "Normal")
    target = tmp_path / "nested" / "result.pdf"
    returned = write_result_pdf(
        result, target, ReportOptions(sections=["recommendation", "procedures"])
    )
    assert returned == target
    assert target.read_bytes().startswith(b"%PDF-")
    assert target.stat().st_size > 1000


def test_empty_result_sections_use_explicit_unavailable_label():
    result = AnalysisResult()
    text = render_result_report(result)
    assert "No data is recorded in sample summary for this result." in text


def test_analysis_summary_uses_only_stored_analysis_sections_and_procedure_values():
    result = AnalysisResult(
        sample_stats={"n": 24, "mean": 2.5},
        parameters={"Normal": {"loc": 2.5, "scale": 1.2}},
        procedure_results={"shapiro": ProcedureResult(statistic=0.98, alternative="two-sided")},
    )
    text = render_result_report(result)
    assert "Sample size" in text and "Mean" in text
    assert "Fit parameters" in text and "Normal" in text and "scale" in text
    assert "Procedure results" in text and "shapiro" in text
    assert "Recommendation" not in text
    assert "p-value" not in text and "alpha" not in text and "Critical values" not in text
    assert "No data" not in text


def test_explicit_unavailable_sections_are_contextual_and_internal_strings_english():
    text = render_result_report(AnalysisResult(), ReportOptions(sections=["recommendation"]))
    assert "No recommendation data is stored for this result." in text
    assert not any(0x0400 <= ord(character) <= 0x04FF for character in text)


def test_default_sections_follow_canonical_order_and_skip_unavailable_charts():
    base = analysis()
    base.sample_snapshot = (0.0, 0.5, 1.0)
    result = RecommendationResult(base, "Normal")
    text = render_result_report(result)
    headings = [
        "Sample summary\n",
        "Recommendation\n",
        "Fit parameters\n",
        "Procedure results\n",
        "Distribution charts\n",
    ]
    positions = [text.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "Distribution charts\n" in text

    missing_snapshot = AnalysisResult()
    missing_text = render_result_report(missing_snapshot)
    assert "Distribution charts\n" not in missing_text
    assert "Charts unavailable" not in missing_text
    explicit = render_result_report(missing_snapshot, ReportOptions(sections=["plots"]))
    assert "Charts unavailable: no sample snapshot" in explicit


def test_full_t_only_result_does_not_claim_missing_provenance_or_calibration():
    result = AnalysisResult(
        sample_stats={"sample_size": 12},
        procedure_results={"test": ProcedureResult(statistic=0.75)},
    )
    text = render_result_report(result, ReportOptions(detail="full"))
    assert "Procedure results" in text and "0.7500" in text
    assert "Methods and provenance" not in text
    assert "Diagnostics" not in text
    assert "Not available" not in text


def _rf_result(snapshot=(0.1, 0.4, 0.9)):
    stored = AnalysisResult(
        sample_stats={"sample_size": len(snapshot), "mean": 0.4667},
        parameters={"Normal": {"mu": 0.45, "std": 0.3}},
        sample_snapshot=snapshot,
    )
    prediction = {
        "label": "Normal",
        "scores": {"Normal": 0.8, "Gamma": 0.2},
        "evidence": {
            "stage1_scores": {"continuous": 0.9, "bounded": 0.1},
            "stage2_scores": {"continuous": {"Normal": 0.7, "Gamma": 0.3}},
            "stage1_features": {"sample_size": 3},
            "stage2_features": {"continuous": {"Normal__ks": 0.2}},
        },
        "artifact": {
            "identifier": "model.joblib",
            "sha256": "abc123",
            "feature_schema": {"sha256": "schema123", "names": ["sample_size", "Normal__ks"]},
        },
    }
    return RecommendationResult(stored, prediction)


def test_rf_four_key_prediction_renders_scores_evidence_and_artifact_without_duplicate_rank_table():
    result = _rf_result()
    summary = render_result_report(result)
    full = render_result_report(result, ReportOptions(detail="full"))

    assert "Answer: Normal" in summary
    assert any(
        line.strip().startswith("Class") and "Score" in line for line in summary.splitlines()
    )
    assert "Model evidence" in summary
    assert "Stage 1" in summary and "continuous" in summary and "0.9000" in summary
    assert "Artifact: model.joblib" in summary and "abc123" in summary
    assert "Feature schema columns: 2" in summary and "schema123" in summary
    assert "Normal__ks" not in summary
    assert "Normal__ks" in full and "0.2000" in full
    assert (
        sum(line.strip().startswith("Class") and "Score" in line for line in summary.splitlines())
        == 1
    )


def test_bootstrap_diagnostics_keep_counts_shares_and_errors_separate_from_primary_label():
    result = _rf_result()
    result.diagnostics["bootstrap"] = {
        "requested": 4,
        "successful": 3,
        "vote_counts": {"Normal": 2, "Gamma": 1},
        "vote_shares": {"Normal": 2 / 3, "Gamma": 1 / 3},
        "stability": 2 / 3,
        "failures": ["one resample failed"],
    }

    text = render_result_report(result)

    assert "Answer: Normal" in text
    assert "Bootstrap requested: 4" in text
    assert "Bootstrap successful: 3" in text
    assert "Bootstrap winner stability: 0.6667" in text
    assert any("Normal" in line and "2" in line and "0.6667" in line for line in text.splitlines())
    assert any("Gamma" in line and "1" in line and "0.3333" in line for line in text.splitlines())
    assert "one resample failed" in text


def test_plot_report_rejects_options_that_suppress_plots(tmp_path):
    output = tmp_path / "suppressed.png"
    with pytest.raises(ValueError, match="plots"):
        generate_plot_report(_rf_result(), output, ReportOptions(sections=["recommendation"]))
    assert not output.exists()


def test_png_bypasses_text_collection_and_figure_reserves_footer_band(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pysatl_expert.reporting.result_report._collect",
        lambda *_args: pytest.fail("PNG must not build text/PDF content"),
    )
    axis_bottoms: list[float] = []
    original_savefig = Figure.savefig

    def spy_savefig(figure, *args, **kwargs):
        axis_bottoms.extend(axis.get_position().y0 for axis in figure.axes)
        return original_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy_savefig)
    output = tmp_path / "chart.png"
    generate_plot_report(_rf_result(), output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert axis_bottoms and all(bottom >= 0.09 for bottom in axis_bottoms)


@pytest.mark.parametrize(
    "order",
    [
        ("plots", "sample"),
        ("recommendation", "plots", "sample"),
        ("sample", "plots"),
    ],
)
def test_pdf_chart_page_obeys_explicit_section_position(tmp_path, monkeypatch, order):
    saved_pages = _capture_pdf_pages(monkeypatch)
    section_titles = {
        "plots": "Distribution charts",
        "sample": "Sample summary",
        "recommendation": "Recommendation",
    }

    write_result_pdf(_rf_result(), tmp_path / "ordered.pdf", ReportOptions(sections=order))

    chart_page = next(
        index for index, texts in enumerate(saved_pages) if "Distribution charts" in texts
    )
    assert "Charts are generated from the stored sample snapshot." in saved_pages[chart_page]
    for name in order:
        section_page = next(
            index for index, texts in enumerate(saved_pages) if section_titles[name] in texts
        )
        if name == "plots":
            assert section_page == chart_page
        elif order.index(name) < order.index("plots"):
            assert section_page < chart_page
        else:
            assert section_page > chart_page


def test_pdf_does_not_build_or_write_chart_page_when_plots_are_suppressed(tmp_path, monkeypatch):
    from pysatl_expert.reporting import plot

    monkeypatch.setattr(
        plot, "_build_result_figure", lambda _result: pytest.fail("unexpected chart")
    )
    target = tmp_path / "no-charts.pdf"
    result = AnalysisResult()

    write_result_pdf(result, target, ReportOptions(sections=["sample"]))

    assert target.read_bytes().startswith(b"%PDF-")


def test_generate_plot_report_closes_matplotlib_figure_on_error(tmp_path):
    import matplotlib.pyplot as plt

    before = set(plt.get_fignums())
    broken = AnalysisResult(sample_snapshot=("bad", "data"))
    output = tmp_path / "broken.png"
    with pytest.raises(ValueError):
        generate_plot_report(broken, output)

    assert not output.exists()
    assert set(plt.get_fignums()) == before


def test_pdf_long_text_section_does_not_create_blank_page(tmp_path, monkeypatch):
    saved_pages = _capture_pdf_pages(monkeypatch)
    result = AnalysisResult(
        failures={f"err_{index}": f"diagnostic entry {index}" for index in range(45)}
    )

    write_result_pdf(
        result,
        tmp_path / "long.pdf",
        ReportOptions(detail="full", sections=["diagnostics"]),
    )

    assert len(saved_pages) > 1
    assert all(
        any("diagnostic entry" in text or "Diagnostics" in text for text in page)
        for page in saved_pages
    )


def test_boolean_score_is_rejected_by_scored_prediction_renderer():
    result = RecommendationResult(analysis(), {"label": "Normal", "scores": {"Normal": True}})
    text = render_result_report(result)
    assert "Answer not rendered: scores must contain numeric values and simple labels" in text


def test_default_sections_omit_empty_procedures_when_only_empty_catalog_ids_exist():
    result = AnalysisResult(
        sample_stats={"sample_size": 10},
        catalog_ids={"Weibull": {}},
    )
    text = render_result_report(result)
    assert "Procedure results\n" not in text


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("Normal", {"mu": 2.0, "std": 3.0}),
        ("LogNormal", {"s": 0.5, "loc": 0.0, "scale": 2.0}),
        ("Exponential", {"loc": 0.0, "scale": 2.0}),
        ("Uniform", {"a": -1.0, "b": 3.0}),
        ("Student", {"df": 4.0, "loc": 1.0, "scale": 2.0}),
        ("Gamma", {"shape": 2.0, "loc": 0.0, "scale": 3.0}),
        ("Weibull", {"shape": 1.5, "loc": 0.0, "scale": 2.0}),
        ("Beta", {"alpha": 2.0, "beta": 5.0}),
        ("Laplace", {"loc": 0.5, "scale": 1.5}),
        ("Pareto", {"shape": 2.5, "loc": 0.0, "scale": 1.0}),
        ("LogLogistic", {"shape": 2.0, "loc": 0.0, "scale": 1.5}),
        ("InverseGamma", {"shape": 3.0, "loc": 0.0, "scale": 2.0}),
        ("ExponentiatedWeibull", {"exponent": 1.2, "shape": 1.8, "loc": 0.0, "scale": 2.0}),
        ("Hyperbolic", {"alpha": 2.0, "beta": 0.5, "delta": 1.0, "mu": 0.0}),
    ],
)
def test_fitted_distribution_adapter_accepts_each_runtime_fit_format(name, params):
    assert get_scipy_dist(name, params) is not None


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("Normal", {}),
        ("LogNormal", {"s": 0.5, "scale": 2.0}),
        ("Exponential", {"loc": 0.0}),
        ("Uniform", {"a": 1.0, "b": 1.0}),
        ("Student", {"df": 4.0, "loc": 0.0, "scale": 0.0}),
        ("Gamma", {"shape": -1.0, "loc": 0.0, "scale": 2.0}),
        ("Weibull", {"shape": 1.5, "loc": 0.0}),
        ("Beta", {"alpha": 2.0}),
        ("Hyperbolic", {"alpha": 1.0, "beta": 1.5, "delta": 1.0, "mu": 0.0}),
        ("Normal", {"mu": "invalid", "std": 1.0}),
    ],
)
def test_fitted_distribution_adapter_marks_incomplete_parameters_unavailable(name, params):
    assert get_scipy_dist(name, params) is None


def test_plot_report_writes_png_to_nested_parent_and_closes_figure(tmp_path):
    import matplotlib.pyplot as plt

    result = _rf_result()
    initial_figures = plt.get_fignums()
    path = tmp_path / "nested" / "report.png"

    assert generate_plot_report(result, path) == path
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plt.get_fignums() == initial_figures


def test_plot_without_snapshot_shows_unavailable_reason_saves_png_and_closes_figure(
    tmp_path, monkeypatch
):
    import matplotlib.pyplot as plt

    captured_text = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        captured_text.extend(text.get_text() for text in figure.texts)
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    result = RecommendationResult(
        AnalysisResult(sample_snapshot=None),
        {"label": "Uniform", "scores": {"Uniform": 0.9, "Beta": 0.1}},
    )
    output = tmp_path / "unavailable.png"
    initial_figures = plt.get_fignums()

    generate_plot_report(result, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert any("Charts unavailable: no sample snapshot" in text for text in captured_text)
    assert plt.get_fignums() == initial_figures
