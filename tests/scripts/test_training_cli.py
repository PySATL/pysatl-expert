"""Verify the shared training workflow with a small, isolated generation registry."""

import json

import pytest

from pysatl_expert.cli import main
from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
from pysatl_expert.models.model_manifest import verify_model_manifest


pytest.importorskip("pyarrow")
pytest.importorskip("pysatl_experiment")


def test_pipeline_from_yaml_reuses_artifacts_and_checks_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("PYSATL_EXPERIMENT_LOCK_DIRECTORY", str(tmp_path / "locks"))
    config = tmp_path / "training.yaml"
    config.write_text(
        "output_dir: run\nfamilies: [Normal, Uniform]\nsample_sizes: [30]\n"
        "samples_count: 8\nestimators: 3\n",
        encoding="utf-8",
    )
    calls = []

    def analyze(self, data):
        calls.append(len(data))
        return AnalysisResult(
            sample_stats={"sample_size": len(data), "skew": data.mean()},
            parameters={},
            procedure_results={"normal__ks": ProcedureResult(float(data.std()))},
            catalog_ids={"Normal": {"ks": "normal__ks"}},
        )

    monkeypatch.setattr("pysatl_expert.pipeline.DistributionPipeline.analyze_catalog", analyze)
    args = ["train-pipeline", "--config", str(config), "--samples-count", "3"]
    main(args)
    root = tmp_path / "run"
    model_dir = root / "hrf/model"
    model = model_dir / "rf_expert_model.joblib"
    assert verify_model_manifest(model)["classes"] == ["Normal", "Uniform"]
    assert calls == [30] * 6
    selection = json.loads((model_dir / "selected_features.json").read_text())
    assert selection["split"]["counts"] == {"train": 2, "val": 2, "outer_test": 2}
    assert selection["selection"]["stage2_features"] == {}
    metrics = json.loads((model_dir / "model_metrics.json").read_text())
    assert metrics["run_config"]["estimators"] == 3
    assert (root / "generation/registry.sqlite").is_file()
    assert (root / "dataset/dataset.parquet").is_file()

    with pytest.raises(FileExistsError, match="--overwrite"):
        main(args)
    main([*args, "--overwrite"])
    assert len(calls) == 6


def test_pipeline_rejects_invalid_settings_before_generation(tmp_path):
    args = ["train-pipeline", "--output-dir", str(tmp_path / "run")]
    with pytest.raises(ValueError, match="samples_count"):
        main([*args, "--samples-count", "1"])
    with pytest.raises(ValueError, match="Unknown"):
        main([*args, "--families", "Normal", "Missing"])
    config = tmp_path / "bad.json"
    config.write_text('{"workres": 3}')
    with pytest.raises(ValueError, match="workres"):
        main([*args, "--config", str(config)])
    assert not (tmp_path / "run").exists()
