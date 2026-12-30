"""Explicit CI test of the installed wheel. Run outside the source checkout."""

import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pyarrow.parquet as pq
from pysatl_experiment.generation import iter_labelled_samples

import pysatl_expert.cli
from pysatl_expert.app import recommend_ml
from pysatl_expert.models.model_manifest import verify_model_manifest


def test_installed_training_pipeline(tmp_path: Path, monkeypatch) -> None:
    installed = distribution("pysatl-expert").locate_file("pysatl_expert/cli.py")
    assert Path(pysatl_expert.cli.__file__).samefile(installed)
    monkeypatch.setenv("PYSATL_EXPERIMENT_LOCK_DIRECTORY", str(tmp_path / "locks"))
    root = tmp_path / "run"
    subprocess.run(
        [
            str(Path(sys.executable).with_name("pysatl-expert")),
            "train-pipeline",
            "--families",
            "Normal",
            "Uniform",
            "--sample-sizes",
            "30",
            "--samples-count",
            "4",
            "--workers",
            "2",
            "--estimators",
            "5",
            "--output-dir",
            str(root),
        ],
        cwd=tmp_path,
        check=True,
        timeout=600,
    )
    table = pq.read_table(root / "dataset/dataset.parquet")
    assert table.num_rows == 8
    assert set(table["Target"].to_pylist()) == {"Normal", "Uniform"}
    assert len(set(table["sample_seed"].to_pylist())) == 8
    manifest = json.loads((root / "dataset/dataset_manifest.json").read_text())
    assert manifest["split_counts"] == {"train": 4, "val": 2, "outer_test": 2}
    model = root / "hrf/model/rf_expert_model.joblib"
    assert verify_model_manifest(model)["classes"] == ["Normal", "Uniform"]
    config = root / "generation/normal_generation_only.json"
    row = next(iter_labelled_samples(config, sample_size=30))
    result = recommend_ml(row.sample.values, model_path=model)
    assert result.prediction["label"] in {"Normal", "Uniform"}
