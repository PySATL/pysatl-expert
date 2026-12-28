import hashlib
import json
import os
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest

from pysatl_expert.distributions import DISTRIBUTION_REGISTRY
from pysatl_expert.models.analysis_result import AnalysisResult, ProcedureResult
from pysatl_expert.models.feature_vector import FeatureVector
from scripts.generate_experiment_configs import DEFAULT_GRID_PATH, generate_configs


pq = pytest.importorskip("pyarrow.parquet")
zstd = pytest.importorskip("zstandard")

from scripts.build_feature_dataset import (  # noqa: E402
    DISTRIBUTION_TO_TARGET,
    SampleRecord,
    _featurize_record,
    build_feature_dataset,
    unpack_compressed_float_array,
)


def _pack_compressed_float_array(values: np.ndarray, *, use_float32: bool = False) -> bytes:
    dtype = np.float32 if use_float32 else np.float64
    dtype_code = 1 if use_float32 else 2
    arr = np.asarray(values, dtype=dtype)
    compressed = zstd.ZstdCompressor().compress(arr.tobytes())
    header = struct.pack("<BBI", 1, dtype_code, len(arr))
    return header + compressed


def _create_synthetic_db(db_path: Path) -> None:
    rng = np.random.default_rng(42)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE generation_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            distribution TEXT NOT NULL,
            sample_sizes TEXT NOT NULL,
            samples_count INTEGER NOT NULL,
            parameter_config TEXT NOT NULL,
            seed INTEGER NOT NULL,
            config_fingerprint TEXT NOT NULL UNIQUE,
            is_complete INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE generated_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            generation_run_id INTEGER NOT NULL,
            sample_size INTEGER NOT NULL,
            sample_num INTEGER NOT NULL,
            parameters TEXT NOT NULL,
            sample_seed INTEGER NOT NULL,
            data BLOB NOT NULL
        )
        """
    )

    runs = [
        (
            1,
            "normal_generation_only",
            "normal",
            "[30]",
            5,
            '{"mean": {"type": "fixed", "value": 0.0}}',
            101,
            "fp1",
            1,
        ),
        (
            2,
            "exponential_generation_only",
            "exponential",
            "[30]",
            5,
            '{"lam": {"type": "fixed", "value": 1.0}}',
            102,
            "fp2",
            1,
        ),
        (
            3,
            "beta_generation_only",
            "beta",
            "[30]",
            5,
            '{"a": {"type": "fixed", "value": 2.0}}',
            103,
            "fp3",
            1,
        ),
        (
            4,
            "gamma_ood_shift_generation_only",
            "gamma",
            "[20]",
            2,
            '{"alfa": {"type": "fixed", "value": 12.0}}',
            104,
            "fp4",
            1,
        ),
    ]
    conn.executemany(
        "INSERT INTO generation_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        runs,
    )

    samples = []
    for num in range(1, 6):
        samples.append(
            (
                1,
                30,
                num,
                '{"mean": 0.0, "var": 1.0}',
                1000 + num,
                _pack_compressed_float_array(rng.normal(0.0, 1.0, 30)),
            )
        )
        samples.append(
            (
                2,
                30,
                num,
                '{"lam": 1.0}',
                2000 + num,
                _pack_compressed_float_array(rng.exponential(1.0, 30), use_float32=True),
            )
        )
        samples.append(
            (
                3,
                30,
                num,
                '{"a": 2.0, "b": 2.0}',
                3000 + num,
                _pack_compressed_float_array(rng.beta(2.0, 2.0, 30)),
            )
        )
    for num in range(1, 3):
        samples.append(
            (
                4,
                20,
                num,
                '{"alfa": 12.0, "beta": 1.0}',
                4000 + num,
                _pack_compressed_float_array(rng.gamma(12.0, 1.0, 20)),
            )
        )

    conn.executemany(
        """
        INSERT INTO generated_samples
            (generation_run_id, sample_size, sample_num, parameters, sample_seed, data)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        samples,
    )
    conn.commit()
    conn.close()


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
        assert payload["name"] not in names
        names.add(payload["name"])
        cfg = payload["config"]
        assert cfg["experiment_type"] == "generation_only"
        assert cfg["parallel_workers"] == 4
        assert cfg["distribution"] in DISTRIBUTION_TO_TARGET
        assert cfg["samples_count"] > 0

    uniform_main = json.loads(
        (tmp_path / "uniform_generation_only.json").read_text(encoding="utf-8")
    )
    uniform_unit = json.loads(
        (tmp_path / "uniform_unit_generation_only.json").read_text(encoding="utf-8")
    )
    assert uniform_main["config"]["samples_count"] == 16
    assert uniform_unit["config"]["samples_count"] == 4
    assert uniform_unit["config"]["parameters"]["a"] == {"type": "fixed", "value": 0.0}
    assert uniform_unit["config"]["parameters"]["b"] == {"type": "fixed", "value": 1.0}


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


def test_unpack_compressed_float_array_roundtrip() -> None:
    arr = np.array([1.25, -0.5, 3.75], dtype=np.float64)
    packed64 = _pack_compressed_float_array(arr, use_float32=False)
    packed32 = _pack_compressed_float_array(arr, use_float32=True)
    np.testing.assert_allclose(unpack_compressed_float_array(packed64), arr)
    np.testing.assert_allclose(unpack_compressed_float_array(packed32), arr, rtol=1e-6)


def test_featurize_record_real_pipeline_smoke() -> None:
    rng = np.random.default_rng(7)
    raw = _pack_compressed_float_array(rng.normal(0.0, 1.0, 30))
    record = SampleRecord(
        target="Normal",
        sample_size=30,
        split="train",
        shift_kind="",
        parameters_json='{"mean": 0.0, "var": 1.0}',
        sample_seed=7,
        generation_run_id=1,
        raw_data=raw,
    )
    row = _featurize_record(record)
    assert len(row["features"]) == len(FeatureVector.FEATURE_NAMES)
    assert len(row["statuses"]) == len(FeatureVector.FEATURE_NAMES)
    assert row["features"][0] == 30.0
    assert row["statuses"][0] == 0


def test_build_feature_dataset_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "synthetic.sqlite"
    _create_synthetic_db(db_path)
    out_dir = tmp_path / "out"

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
            procedure_results={"normal__ks": ProcedureResult(0.1)},
            catalog_ids={"Normal": {"ks": "normal__ks"}},
        )

    monkeypatch.setattr(
        "pysatl_expert.pipeline.DistributionPipeline.analyze_catalog",
        _fake_analyze_catalog,
    )

    dataset_path = build_feature_dataset(
        db_path=db_path,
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

    assert set(df["Split"].unique()) == {"train", "val", "outer_test", "shift_test"}
    shift_kinds = set(df.loc[df["Split"] == "shift_test", "shift_kind"].unique())
    expected_shifts = {"ood_shape_and_n", "positive_loc_shift", "beta_affine_shift", "scale_shift"}
    assert expected_shifts <= shift_kinds

    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_count"] == len(FeatureVector.FEATURE_NAMES)
    assert manifest["total_rows"] == len(df)
    assert manifest["dataset_sha256"]

    # Resume check: existing shards must not be recomputed
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("_featurize_batch should not be called when all shards exist")

    monkeypatch.setattr("scripts.build_feature_dataset._featurize_batch", _fail_if_called)
    resumed_path = build_feature_dataset(
        db_path=db_path,
        output_dir=out_dir,
        workers=1,
        include_shift_test=True,
        seed=123,
        shift_seed=456,
    )
    assert resumed_path == dataset_path


def test_build_feature_dataset_uses_single_spawn_pool_and_thread_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "synthetic.sqlite"
    _create_synthetic_db(db_path)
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

    def _fake_analyze_catalog(self, data):
        arr = np.asarray(data, dtype=float)
        return AnalysisResult(
            sample_stats={
                "sample_size": float(len(arr)),
                "skew": 0.0,
                "kurtosis": 0.0,
                "relative_iqr": 1.0,
                "entropy": 1.0,
            },
            parameters={"Normal": {"mu": 0.0, "sigma": 1.0}},
            procedure_results={"normal__ks": ProcedureResult(0.1)},
            catalog_ids={"Normal": {"ks": "normal__ks"}},
        )

    monkeypatch.setattr(
        "pysatl_expert.pipeline.DistributionPipeline.analyze_catalog",
        _fake_analyze_catalog,
    )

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

    monkeypatch.setattr("scripts.build_feature_dataset.ProcessPoolExecutor", _SpyPool)

    dataset_path = build_feature_dataset(
        db_path=db_path,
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
        db_path=db_path,
        output_dir=out_dir,
        workers=2,
        include_shift_test=True,
        seed=123,
        shift_seed=456,
    )
    assert len(created_pools) == 1


def test_merge_shards_hashes_in_chunks_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "synthetic.sqlite"
    _create_synthetic_db(db_path)
    out_dir = tmp_path / "out"

    def _fake_analyze_catalog(self, data):
        arr = np.asarray(data, dtype=float)
        return AnalysisResult(
            sample_stats={
                "sample_size": float(len(arr)),
                "skew": 0.0,
                "kurtosis": 0.0,
                "relative_iqr": 1.0,
                "entropy": 1.0,
            },
            parameters={"Normal": {"mu": 0.0, "sigma": 1.0}},
            procedure_results={"normal__ks": ProcedureResult(0.1)},
            catalog_ids={"Normal": {"ks": "normal__ks"}},
        )

    monkeypatch.setattr(
        "pysatl_expert.pipeline.DistributionPipeline.analyze_catalog",
        _fake_analyze_catalog,
    )
    monkeypatch.setattr("scripts.build_feature_dataset._HASH_CHUNK_BYTES", 64)

    def _forbid_read_bytes(self):
        raise AssertionError("Path.read_bytes() must not be called for SHA-256 hashing")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)

    dataset_path = build_feature_dataset(
        db_path=db_path,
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


def test_build_feature_dataset_rejects_mismatched_shard_resume_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "synthetic.sqlite"
    _create_synthetic_db(db_path)
    out_dir = tmp_path / "out"

    def _fake_analyze_catalog(self, data):
        arr = np.asarray(data, dtype=float)
        return AnalysisResult(
            sample_stats={
                "sample_size": float(len(arr)),
                "skew": 0.0,
                "kurtosis": 0.0,
                "relative_iqr": 1.0,
                "entropy": 1.0,
            },
            parameters={"Normal": {"mu": 0.0, "sigma": 1.0}},
            procedure_results={"normal__ks": ProcedureResult(0.1)},
            catalog_ids={"Normal": {"ks": "normal__ks"}},
        )

    monkeypatch.setattr(
        "pysatl_expert.pipeline.DistributionPipeline.analyze_catalog",
        _fake_analyze_catalog,
    )
    build_feature_dataset(db_path=db_path, output_dir=out_dir, workers=1, seed=123)

    with pytest.raises(ValueError, match="different parameters"):
        build_feature_dataset(db_path=db_path, output_dir=out_dir, workers=1, seed=999)
