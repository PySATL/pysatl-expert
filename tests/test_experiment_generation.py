"""Check the optional generation API with real Criterion statistics."""

import json
import math
from pathlib import Path

import pytest

from pysatl_expert.app import analyze_sample


def test_analyze_labelled_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pysatl_experiment")
    from pysatl_experiment.generation import iter_labelled_samples, run_generation

    monkeypatch.setenv("PYSATL_EXPERIMENT_LOCK_DIRECTORY", str(tmp_path / "locks"))
    path = tmp_path / "training.json"
    config = {
        "experiment_type": "generation_only",
        "experiment_name": "training",
        "storage_connection": "sqlite:///samples.sqlite",
        "run_mode": "reuse",
        "generate": {"seed": 42, "sample_sizes": [50], "samples_count": 3},
        "distribution": {
            "distribution_type": "normal",
            "distribution_params": {"mean": 0, "var": 1},
        },
    }
    path.write_text(json.dumps(config), encoding="utf-8")
    result = run_generation(path, registry_path=tmp_path / "registry.sqlite")
    assert result.status == "succeeded"
    samples = list(iter_labelled_samples(path, batch_size=2))
    assert len(samples) == 3
    for row in samples:
        assert row.distribution_type == "normal"
        analysis = analyze_sample(
            row.sample.values, distributions=["Normal"], statistics=["normal__ks"]
        )
        assert not analysis.failures
        assert math.isfinite(analysis.statistics["Normal"]["ks"])
