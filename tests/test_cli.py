import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def runner():
    import pysatl_expert.cli

    return importlib.reload(pysatl_expert.cli)


def test_console_entrypoint_discards_result_and_returns_success(runner, monkeypatch):
    result = object()
    monkeypatch.setattr(runner, "main", lambda: result)

    assert runner.entrypoint() == 0


def test_console_entrypoint_reports_incompatible_model_without_traceback(
    runner, monkeypatch, capsys
):
    message = "Criterion source revision is not validated for this model"

    def reject():
        raise runner.ModelCompatibilityError(message)

    monkeypatch.setattr(runner, "main", reject)

    assert runner.entrypoint() == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {message}\n"


def test_cli_requires_explicit_model_bundle(runner):
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args([])

    model_path = Path("custom-model.joblib")
    args = runner.build_parser().parse_args(["--model", str(model_path)])

    assert args.input == Path("sample.csv")
    assert args.model == model_path
    assert args.output == Path("output/report.pdf")
    assert args.pdf_mode == "summary"
    assert args.bootstraps == 0
    assert args.random_state == 42


def test_loads_explicit_single_column_file(runner, tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("value\n1.5\n2.5\n", encoding="utf-8")
    np.testing.assert_array_equal(runner.load_sample(path, skip_header_rows=1), [1.5, 2.5])


def test_rejects_multiple_columns(runner, tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("1,2\n3,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one column"):
        runner.load_sample(path)


def test_rejects_existing_output_before_loading_model(runner, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(b"existing report")
    with pytest.raises(FileExistsError, match="choose another --output path"):
        runner.main(["--model", "model.joblib", "--output", str(path)])
    assert path.read_bytes() == b"existing report"


def test_nonnumeric_input_is_not_silently_removed(runner, tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("1\nwrong\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wrong"):
        runner.load_sample(path)


def test_main_passes_canonical_result_and_settings_to_pdf_writer(runner, tmp_path, monkeypatch):
    sample = np.array([0.1, 0.2, 0.3])
    input_path = tmp_path / "sample.csv"
    np.savetxt(input_path, sample)
    output_path = tmp_path / "nested" / "report.pdf"
    result = object()
    captured = {}

    def recommend(data, **kwargs):
        np.testing.assert_array_equal(data, sample)
        captured["recommend"] = kwargs
        return result

    def write(value, path, options):
        captured["write"] = (value, path, options)
        return path

    monkeypatch.setattr(runner, "recommend_ml", recommend)
    monkeypatch.setattr(runner, "write_result_pdf", write)
    model_path = tmp_path / "model.joblib"
    returned = runner.main(
        [
            "--input",
            str(input_path),
            "--model",
            str(model_path),
            "--output",
            str(output_path),
            "--bootstraps",
            "3",
            "--random-state",
            "17",
            "--pdf-mode",
            "full",
        ]
    )

    assert returned is result
    assert captured["recommend"] == {
        "model_path": model_path,
        "n_bootstraps": 3,
        "random_state": 17,
    }
    written_result, written_path, options = captured["write"]
    assert written_result is result
    assert written_path == output_path
    assert options.detail == "full"
    assert output_path.parent.is_dir()


def test_unified_help_does_not_import_training_backends(runner, monkeypatch, capsys):
    def unexpected_import(name):
        raise AssertionError(name)

    monkeypatch.setattr(runner, "import_module", unexpected_import)
    with pytest.raises(SystemExit) as stopped:
        runner.main(["--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "generate",
        "build-dataset",
        "select-features",
        "train",
        "train-pipeline",
        "predict",
        "analyze",
    ):
        assert command in help_text


def test_missing_optional_training_package_returns_install_hint(runner, monkeypatch, capsys):
    def missing(name):
        raise ModuleNotFoundError("No module named 'pyarrow'")

    monkeypatch.setattr(runner, "import_module", missing)
    monkeypatch.setattr("sys.argv", ["pysatl-expert", "train-pipeline"])
    assert runner.entrypoint() == 2
    assert "poetry install -E training" in capsys.readouterr().err


def test_generate_defaults_and_legacy_prediction_options(runner):
    parser = runner.build_parser()
    assert parser.parse_args(["generate"]).run
    assert not parser.parse_args(["generate", "--configs-only"]).run
    assert parser.parse_args(["predict", "--model", "rf.joblib"]).model == Path("rf.joblib")
