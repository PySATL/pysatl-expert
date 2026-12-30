import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pysatl_expert.distributions import DISTRIBUTION_REGISTRY
from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
from pysatl_expert.models.feature_vector import FeatureVector


pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("pysatl_experiment")

from scripts.build_feature_dataset import (  # noqa: E402
    DISTRIBUTION_TO_TARGET,
    SampleRecord,
    _featurize_record,
    build_feature_dataset,
)
from scripts.generate_experiment_configs import (  # noqa: E402
    DEFAULT_GRID_PATH,
    generate_configs,
    run_configs,
)
from scripts.train_tabular_experiment import load_experiment_dataset  # noqa: E402


@pytest.fixture
def fast_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real generation and storage while avoiding hundreds of criteria per row."""

    def _fake_analyze_catalog(self, data):
        arr = np.asarray(data, dtype=float)
        failures = {}
        if float(np.min(arr)) <= 0.0:
            failures["fit:Exponential"] = "sample outside distribution support"
        return AnalysisResult(
            sample_stats={
                "sample_size": float(len(arr)),
                "skew": 0.0,
                "kurtosis": 0.0,
                "relative_iqr": 1.0,
                "entropy": 1.0,
            },
            parameters={"Normal": {"mu": 0.0, "sigma": 1.0}},
            failures=failures,
            procedure_results={
                "normal__ks": ProcedureResult(0.1),
                "normal__ad": ProcedureResult(1e80),
            },
            catalog_ids={"Normal": {"ks": "normal__ks", "ad": "normal__ad"}},
        )

    monkeypatch.setattr(
        "pysatl_expert.pipeline.DistributionPipeline.analyze_catalog",
        _fake_analyze_catalog,
    )


def _create_configs(tmp_path: Path) -> Path:
    directory = tmp_path / "configs"
    paths = generate_configs(
        grid_path=DEFAULT_GRID_PATH,
        output_dir=directory,
        families=["Normal", "Exponential", "Beta"],
        sample_sizes=[30],
        samples_count=5,
        include_shift_test=True,
        ood_samples_count=1,
    )
    run_configs(paths, registry_path=tmp_path / "registry.sqlite")
    return directory


def test_distribution_mapping_covers_registry() -> None:
    assert set(DISTRIBUTION_TO_TARGET.values()) == set(DISTRIBUTION_REGISTRY.keys())


def test_generate_configs_all_families_and_shift(tmp_path: Path) -> None:
    written = generate_configs(
        grid_path=DEFAULT_GRID_PATH,
        output_dir=tmp_path,
        samples_count=20,
        sample_sizes=[30, 100],
        workers=4,
        include_shift_test=True,
    )
    # 14 families + 1 Uniform unit subrun + 4 OOD shift configs
    assert len(written) == 19

    names = set()
    for path in written:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["experiment_name"] not in names
        names.add(payload["experiment_name"])
        cfg = payload
        assert cfg["experiment_type"] == "generation_only"
        assert cfg["generate"]["parallel_workers"] == 4
        assert cfg["distribution"]["distribution_type"] in DISTRIBUTION_TO_TARGET
        assert cfg["generate"]["samples_count"] > 0

    uniform_main = json.loads(
        (tmp_path / "uniform_generation_only.json").read_text(encoding="utf-8")
    )
    uniform_unit = json.loads(
        (tmp_path / "uniform_unit_generation_only.json").read_text(encoding="utf-8")
    )
    assert uniform_main["generate"]["samples_count"] == 16
    assert uniform_unit["generate"]["samples_count"] == 4
    assert uniform_unit["distribution"]["distribution_params"] == {"a": 0.0, "b": 1.0}


def test_generate_configs_family_filter_and_validation(tmp_path: Path) -> None:
    written = generate_configs(
        grid_path=DEFAULT_GRID_PATH,
        output_dir=tmp_path,
        families=["Normal", "Hyperbolic"],
        samples_count=10,
    )
    assert len(written) == 2

    with pytest.raises(ValueError, match="Unknown families"):
        generate_configs(
            grid_path=DEFAULT_GRID_PATH,
            output_dir=tmp_path,
            families=["UnknownDist"],
        )


def test_featurize_record_real_pipeline_smoke() -> None:
    rng = np.random.default_rng(7)
    record = SampleRecord(
        target="Normal",
        sample_size=30,
        split="train",
        shift_kind="",
        parameters_json='{"mean": 0.0, "var": 1.0}',
        sample_seed=7,
        generation_run_id=1,
        sample_index=0,
        values=rng.normal(0.0, 1.0, 30),
    )
    row = _featurize_record(record)
    assert len(row["features"]) == len(FeatureVector.FEATURE_NAMES)
    assert len(row["statuses"]) == len(FeatureVector.FEATURE_NAMES)
    assert row["features"][0] == 30.0
    assert row["statuses"][0] == 0


@pytest.mark.usefixtures("fast_analysis")
def test_build_feature_dataset_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = _create_configs(tmp_path)
    out_dir = tmp_path / "out"

    dataset_path = build_feature_dataset(
        config_dir=config_dir,
        batch_size=2,
        output_dir=out_dir,
        workers=1,
        include_shift_test=True,
        seed=123,
        shift_seed=456,
    )
    assert dataset_path.exists()
    assert not list((out_dir / "shards").glob("*.tmp"))

    table = pq.read_table(dataset_path)
    df = table.to_pandas()

    for col in FeatureVector.FEATURE_NAMES:
        assert col in df.columns
        assert f"status__{col}" in df.columns
        assert set(df[f"status__{col}"].unique()).issubset({0, 1, 2})

    assert df["normal__ad"].isna().all()
    assert (df["status__normal__ad"] == 2).all()
    assert set(df["Split"].unique()) == {"train", "val", "outer_test", "shift_test"}
    shift_kinds = set(df.loc[df["Split"] == "shift_test", "shift_kind"].unique())
    expected_shifts = {"ood_shape_and_n", "positive_loc_shift", "beta_affine_shift", "scale_shift"}
    assert expected_shifts <= shift_kinds

    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_count"] == len(FeatureVector.FEATURE_NAMES)
    assert manifest["total_rows"] == len(df)
    assert manifest["dataset_sha256"]
    assert len(manifest["generation_runs"]) == 4
    assert all(run["series_id"] for run in manifest["generation_runs"])
    main = df[df["Split"] != "shift_test"]
    assert len(main) == 15
    assert set(main["sample_index"]) == set(range(5))
    assert not main.duplicated(["generation_run_id", "sample_index"]).any()
    assert tuple(load_experiment_dataset(dataset_path).feature_names) == FeatureVector.FEATURE_NAMES

    # Resume check: existing shards must not be recomputed
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("_featurize_batch should not be called when all shards exist")

    monkeypatch.setattr(
        "pysatl_expert.training.build_feature_dataset._featurize_batch", _fail_if_called
    )
    resumed_path = build_feature_dataset(
        config_dir=config_dir,
        output_dir=out_dir,
        workers=1,
        include_shift_test=True,
        seed=123,
        shift_seed=456,
    )
    assert resumed_path == dataset_path
    assert load_experiment_dataset(resumed_path).dataset_sha256 == manifest["dataset_sha256"]


@pytest.mark.usefixtures("fast_analysis")
def test_build_feature_dataset_uses_single_spawn_pool_and_thread_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = _create_configs(tmp_path)
    out_dir = tmp_path / "out"

    thread_vars = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    )
    for var in thread_vars:
        monkeypatch.delenv(var, raising=False)

    created_pools: list[dict[str, object]] = []

    class _SpyPool:
        def __init__(self, *, max_workers, mp_context=None, initializer=None):
            created_pools.append(
                {
                    "max_workers": max_workers,
                    "start_method": (
                        mp_context.get_start_method() if mp_context is not None else None
                    ),
                    "env_snapshot": {var: os.environ.get(var) for var in thread_vars},
                    "closed": False,
                }
            )
            self._idx = len(created_pools) - 1
            if initializer is not None:
                initializer()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            created_pools[self._idx]["closed"] = True
            return False

        def map(self, func, iterable, chunksize=1):
            assert chunksize >= 1
            return [func(item) for item in iterable]

    monkeypatch.setattr(
        "pysatl_expert.training.build_feature_dataset.ProcessPoolExecutor", _SpyPool
    )

    dataset_path = build_feature_dataset(
        config_dir=config_dir,
        output_dir=out_dir,
        workers=2,
        include_shift_test=True,
        seed=123,
        shift_seed=456,
    )
    assert dataset_path.exists()
    assert len(created_pools) == 1
    assert created_pools[0]["max_workers"] == 2
    assert created_pools[0]["start_method"] == "spawn"
    assert created_pools[0]["env_snapshot"] == {var: "1" for var in thread_vars}
    assert created_pools[0]["closed"] is True

    # Full resume with workers > 1 must not spin up a new pool at all.
    build_feature_dataset(
        config_dir=config_dir,
        output_dir=out_dir,
        workers=2,
        include_shift_test=True,
        seed=123,
        shift_seed=456,
    )
    assert len(created_pools) == 1


@pytest.mark.usefixtures("fast_analysis")
def test_merge_shards_hashes_in_chunks_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = _create_configs(tmp_path)
    out_dir = tmp_path / "out"

    monkeypatch.setattr("pysatl_expert.training.build_feature_dataset._HASH_CHUNK_BYTES", 64)

    def _forbid_read_bytes(self):
        raise AssertionError("Path.read_bytes() must not be called for SHA-256 hashing")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)

    dataset_path = build_feature_dataset(
        config_dir=config_dir,
        output_dir=out_dir,
        workers=1,
        include_shift_test=False,
        seed=123,
    )
    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    with dataset_path.open("rb") as fh:
        raw_bytes = fh.read()
    assert len(raw_bytes) > 64
    assert manifest["dataset_sha256"] == hashlib.sha256(raw_bytes).hexdigest()


def test_generate_configs_rejects_invalid_unit_fraction_and_ood_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uniform_unit_fraction"):
        generate_configs(
            grid_path=DEFAULT_GRID_PATH,
            output_dir=tmp_path / "bad_frac",
            families=["Uniform"],
            samples_count=10,
            uniform_unit_fraction=1.0,
        )
    with pytest.raises(ValueError, match="sample_sizes"):
        generate_configs(
            grid_path=DEFAULT_GRID_PATH,
            output_dir=tmp_path / "empty_sizes",
            sample_sizes=[],
        )
    with pytest.raises(ValueError, match="ood_samples_count"):
        generate_configs(
            grid_path=DEFAULT_GRID_PATH,
            output_dir=tmp_path / "bad_ood",
            include_shift_test=True,
            ood_samples_count=0,
        )


@pytest.mark.usefixtures("fast_analysis")
def test_build_feature_dataset_rejects_mismatched_shard_resume_params(tmp_path: Path) -> None:
    config_dir = _create_configs(tmp_path)
    out_dir = tmp_path / "out"

    build_feature_dataset(config_dir=config_dir, output_dir=out_dir, workers=1, seed=123)

    with pytest.raises(ValueError, match="different parameters"):
        build_feature_dataset(config_dir=config_dir, output_dir=out_dir, workers=1, seed=999)


@pytest.mark.usefixtures("fast_analysis")
def test_reduced_grid_drops_stale_configs(tmp_path: Path) -> None:
    directory = _create_configs(tmp_path)
    generate_configs(
        grid_path=DEFAULT_GRID_PATH,
        output_dir=directory,
        families=["Normal"],
        sample_sizes=[30],
        samples_count=5,
    )
    path = build_feature_dataset(config_dir=directory, output_dir=tmp_path / "data")
    assert pq.read_table(path)["Target"].to_pylist() == ["Normal"] * 5


def test_missing_generation_series_is_rejected(tmp_path: Path) -> None:
    directory = _create_configs(tmp_path)
    paths = generate_configs(
        grid_path=DEFAULT_GRID_PATH,
        output_dir=directory,
        families=["Normal"],
        sample_sizes=[30],
        samples_count=5,
        seed=12,
    )
    assert len(paths) == 1
    with pytest.raises(ValueError, match="Incomplete series"):
        build_feature_dataset(config_dir=directory, output_dir=tmp_path / "data")
    assert not (tmp_path / "data/dataset.parquet").exists()
    assert not list((tmp_path / "data/shards").glob("*.tmp"))


@pytest.mark.usefixtures("fast_analysis")
def test_changed_generation_cannot_reuse_cached_shards(tmp_path: Path) -> None:
    directory = _create_configs(tmp_path)

    build_feature_dataset(config_dir=directory, output_dir=tmp_path / "data")
    path = directory / "normal_generation_only.json"
    config = json.loads(path.read_text())
    config["generate"]["seed"] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different parameters"):
        build_feature_dataset(config_dir=directory, output_dir=tmp_path / "data")
