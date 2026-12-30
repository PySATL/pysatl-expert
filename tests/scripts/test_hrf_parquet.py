"""Exercise the Parquet handoff between selection, training and model loading."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.models.model_manifest import verify_model_manifest
from scripts import select_features, train_model
from scripts.training_data import (
    load_frozen_training_dataset,
    load_frozen_training_partition,
    load_training_data,
)


pytest.importorskip("pyarrow")


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    rows = []
    for split in ("train", "val", "outer_test", "shift_test"):
        for index, target in enumerate(("Normal", "Laplace", "Beta", "Uniform")):
            row = dict.fromkeys(reversed(FeatureVector.FEATURE_NAMES), float(index))
            row.update(Target=target, Split=split, sample_index=index, sample_seed=17)
            row["status__normal__ks"] = 0
            row["true_params_json"] = "{}"
            rows.append(row)
    path = tmp_path / "dataset.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_selection_only_reads_training_features(dataset: Path):
    frame = pd.read_parquet(dataset)
    frame.loc[frame.Split == "val", "normal__ks"] = np.inf
    frame.loc[0, "normal__ks"] = np.nan
    frame.to_parquet(dataset, index=False)
    train, count = load_frozen_training_partition(dataset, chunksize=2)
    assert count == len(train) == 4
    assert train.columns.tolist() == [*FeatureVector.FEATURE_NAMES, "Target"]
    assert train["normal__ks"].dtype == np.float32
    assert np.isnan(train.loc[0, "normal__ks"])
    with pytest.raises(ValueError, match="Infinite features"):
        load_training_data(dataset)


@pytest.mark.parametrize("bad_split", ["unknown", None, "train"])
def test_reject_invalid_or_missing_outer_split(dataset: Path, bad_split):
    frame = pd.read_parquet(dataset)
    frame.loc[frame.Split == "outer_test", "Split"] = bad_split
    frame.to_parquet(dataset, index=False)
    with pytest.raises(ValueError, match="Split"):
        load_frozen_training_dataset(dataset)


def test_reject_incompatible_schema_and_manifest(dataset: Path):
    frame = pd.read_parquet(dataset).drop(columns=["normal__ks"])
    frame.to_parquet(dataset, index=False)
    with pytest.raises(ValueError, match="normal__ks"):
        load_training_data(dataset)
    dataset.with_name("dataset_manifest.json").write_text('{"dataset_sha256": "bad"}')
    with pytest.raises(ValueError, match="dataset_manifest.json"):
        load_training_data(dataset)


def test_select_train_and_reject_changed_parquet(dataset: Path, tmp_path: Path):
    config = json.loads(
        (Path(__file__).parents[2] / "pysatl_expert/config/feature_selection.json").read_text()
    )
    config["forest"]["estimators"] = 3
    config["stage1_feature_count"] = 2
    config["stage2_feature_counts"] = {"real": 2, "bounded": 2}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    families = tmp_path / "families.json"
    families.write_text(json.dumps({"real": ["Normal", "Laplace"], "bounded": ["Beta", "Uniform"]}))
    features = tmp_path / "selected.json"
    model = tmp_path / "model.joblib"
    metrics = tmp_path / "metrics.json"
    select_features.main(
        [
            "--config",
            str(config_path),
            "--families",
            str(families),
            "--dataset",
            str(dataset),
            "--output",
            str(features),
            "--workers",
            "1",
        ]
    )
    selection = json.loads(features.read_text())
    counts = dict.fromkeys(("train", "val", "outer_test", "shift_test"), 4)
    assert selection["split"] == {"source": "Split", "counts": counts}
    assert selection["feature_schema"] == list(FeatureVector.FEATURE_NAMES)
    args = [
        "--features",
        str(features),
        "--families",
        str(families),
        "--estimators",
        "3",
        "--workers",
        "1",
        "--output",
        str(model),
        "--metrics-output",
        str(metrics),
    ]
    train_model.main(args)
    report = json.loads(metrics.read_text())
    assert report["run_config"]["training_data"] == selection["dataset"]
    for split in ("val", "shift_test", "hierarchical_random_forest"):
        assert np.sum(report[split]["confusion_matrix"]) == 4
    assert verify_model_manifest(model)["feature_schema"]["names"] == selection["feature_schema"]

    frame = pd.read_parquet(dataset)
    frame.loc[0, "normal__ks"] = 100
    frame.to_parquet(dataset, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        train_model.main([*args, "--overwrite"])
