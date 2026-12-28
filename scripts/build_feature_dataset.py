"""Build sharded Parquet feature dataset from pysatl-experiment SQLite DB."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sqlite3
import struct
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

from pysatl_expert.core.pipeline_components import PipelineComponents
from pysatl_expert.criteria.selectors.selector import CriterionSelector
from pysatl_expert.distributions import DISTRIBUTION_REGISTRY
from pysatl_expert.models.feature_extractor import FeatureExtractor
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.pipeline import DistributionPipeline


FEATURE_NAMES: tuple[str, ...] = FeatureVector.FEATURE_NAMES
STATUS_NAMES: tuple[str, ...] = tuple(f"status__{name}" for name in FEATURE_NAMES)

DISTRIBUTION_TO_TARGET: dict[str, str] = {
    "normal": "Normal",
    "student": "Student",
    "laplace": "Laplace",
    "hyperbolic": "Hyperbolic",
    "uniform": "Uniform",
    "beta": "Beta",
    "exponential": "Exponential",
    "weibull": "Weibull",
    "exponentiated_weibull": "ExponentiatedWeibull",
    "gamma": "Gamma",
    "log_normal": "LogNormal",
    "pareto": "Pareto",
    "log_logistic": "LogLogistic",
    "inverse_gamma": "InverseGamma",
}

POSITIVE_FAMILIES: frozenset[str] = frozenset(
    {
        "Exponential",
        "Gamma",
        "LogNormal",
        "Weibull",
        "Pareto",
        "LogLogistic",
        "InverseGamma",
        "ExponentiatedWeibull",
    }
)

_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
_HASH_CHUNK_BYTES: int = 1024 * 1024
_WORKER_PIPELINE: DistributionPipeline | None = None


@dataclass(frozen=True)
class SampleRecord:
    """One raw sample row fetched from pysatl-experiment SQLite storage."""

    target: str
    sample_size: int
    split: str
    shift_kind: str
    parameters_json: str
    sample_seed: int
    generation_run_id: int
    raw_data: bytes | str
    transform_kind: str = "identity"
    transform_arg1: float = 0.0
    transform_arg2: float = 1.0


def _build_pipeline() -> DistributionPipeline:
    distributions = [dist_cls() for dist_cls in DISTRIBUTION_REGISTRY.values()]
    components = PipelineComponents(
        distributions=distributions,
        criterion_selector=CriterionSelector(feature_names=FEATURE_NAMES),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    return DistributionPipeline(components)


def _init_worker() -> None:
    global _WORKER_PIPELINE
    os.environ.update(dict.fromkeys(_THREAD_ENV_VARS, "1"))
    _WORKER_PIPELINE = _build_pipeline()


def unpack_compressed_float_array(raw: bytes | memoryview | str) -> np.ndarray:
    """Decode CompressedFloatArray (6-byte header + zstd payload) or JSON fallback."""
    if isinstance(raw, str):
        return np.asarray(json.loads(raw), dtype=np.float64)

    buf = bytes(raw)
    if len(buf) < 6:
        raise ValueError("CompressedFloatArray payload is too short")
    version, dtype_code, length = struct.unpack("<BBI", buf[:6])
    if version != 1:
        raise ValueError(f"Unsupported CompressedFloatArray version: {version}")
    if dtype_code == 1:
        dtype: Any = np.float32
    elif dtype_code == 2:
        dtype = np.float64
    else:
        raise ValueError(f"Unsupported CompressedFloatArray dtype_code: {dtype_code}")

    decompressed = zstd.ZstdDecompressor().decompress(buf[6:])
    expected_bytes = length * np.dtype(dtype).itemsize
    if len(decompressed) != expected_bytes:
        raise ValueError("CompressedFloatArray length mismatch")
    return np.frombuffer(decompressed, dtype=dtype, count=length).astype(np.float64, copy=False)


def _apply_transform(sample: np.ndarray, record: SampleRecord) -> np.ndarray:
    if record.transform_kind == "identity":
        return sample
    if record.transform_kind == "add":
        return sample + record.transform_arg1
    if record.transform_kind == "scale":
        return sample * record.transform_arg1
    if record.transform_kind == "affine_unit":
        low, high = record.transform_arg1, record.transform_arg2
        return low + (high - low) * sample
    raise ValueError(f"Unknown transform_kind: {record.transform_kind}")


def _featurize_record(record: SampleRecord) -> dict[str, Any]:
    pipeline = _WORKER_PIPELINE if _WORKER_PIPELINE is not None else _build_pipeline()
    sample = unpack_compressed_float_array(record.raw_data)
    sample = _apply_transform(sample, record)
    analysis = pipeline.analyze_catalog(sample)
    vec = FeatureVector(analysis.sample_stats, analysis.statistics)
    values = vec.as_flat_list(feature_names=FEATURE_NAMES)
    statuses = FeatureVector.extract_status_codes(analysis, FEATURE_NAMES)
    return {
        "features": values,
        "statuses": statuses.tolist(),
        "Target": record.target,
        "Split": record.split,
        "shift_kind": record.shift_kind,
        "true_params_json": record.parameters_json,
        "sample_seed": record.sample_seed,
        "generation_run_id": record.generation_run_id,
    }


def _assign_cell_splits(count: int, rng: np.random.Generator) -> list[str]:
    """Deterministically assign train (70%), val (15%), outer_test (15%) for one cell."""
    if count <= 0:
        return []
    if count == 1:
        return ["train"]
    if count == 2:
        return ["train", "outer_test"]

    n_val = max(1, int(round(count * 0.15)))
    n_test = max(1, int(round(count * 0.15)))
    while n_val + n_test >= count:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    n_train = count - n_val - n_test
    labels = ["train"] * n_train + ["val"] * n_val + ["outer_test"] * n_test
    perm = rng.permutation(count)
    return [labels[idx] for idx in perm]


def _parquet_schema() -> pa.Schema:
    fields: list[pa.Field] = [pa.field(name, pa.float32()) for name in FEATURE_NAMES]
    fields.extend(pa.field(name, pa.int8()) for name in STATUS_NAMES)
    fields.extend(
        [
            pa.field("Target", pa.string()),
            pa.field("Split", pa.string()),
            pa.field("shift_kind", pa.string()),
            pa.field("true_params_json", pa.string()),
            pa.field("sample_seed", pa.int64()),
            pa.field("generation_run_id", pa.int64()),
        ]
    )
    return pa.schema(fields)


def _rows_to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    columns: dict[str, Any] = {}
    if rows:
        feat_matrix = np.asarray([row["features"] for row in rows], dtype=np.float32)
        stat_matrix = np.asarray([row["statuses"] for row in rows], dtype=np.int8)
    else:
        feat_matrix = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        stat_matrix = np.empty((0, len(STATUS_NAMES)), dtype=np.int8)

    for idx, name in enumerate(FEATURE_NAMES):
        columns[name] = pa.array(feat_matrix[:, idx], type=pa.float32())
    for idx, name in enumerate(STATUS_NAMES):
        columns[name] = pa.array(stat_matrix[:, idx], type=pa.int8())

    columns["Target"] = pa.array([r["Target"] for r in rows], type=pa.string())
    columns["Split"] = pa.array([r["Split"] for r in rows], type=pa.string())
    columns["shift_kind"] = pa.array([r["shift_kind"] for r in rows], type=pa.string())
    columns["true_params_json"] = pa.array([r["true_params_json"] for r in rows], type=pa.string())
    columns["sample_seed"] = pa.array([r["sample_seed"] for r in rows], type=pa.int64())
    columns["generation_run_id"] = pa.array([r["generation_run_id"] for r in rows], type=pa.int64())
    return pa.table(columns, schema=schema)


def _write_shard_atomic(shard_path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_suffix(".parquet.tmp")
    table = _rows_to_table(rows, schema)
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(shard_path)


def _fetch_db_rows(
    db_path: Path,
    *,
    families: list[str] | None,
    sample_sizes: list[int] | None,
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        runs = [dict(row) for row in conn.execute("SELECT * FROM generation_runs ORDER BY id")]
        main_cells: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        ood_rows: list[dict[str, Any]] = []

        query = """
            SELECT
                s.generation_run_id,
                s.sample_size,
                s.sample_num,
                s.parameters,
                s.sample_seed,
                s.data,
                r.name AS run_name,
                r.distribution AS distribution
            FROM generated_samples s
            JOIN generation_runs r ON r.id = s.generation_run_id
            ORDER BY r.distribution, s.sample_size, s.generation_run_id, s.sample_num
        """
        for row in conn.execute(query):
            dist = str(row["distribution"])
            target = DISTRIBUTION_TO_TARGET.get(dist)
            if target is None:
                continue
            if families is not None and target not in families:
                continue

            is_ood = str(row["run_name"]).endswith("_ood_shift_generation_only")
            size = int(row["sample_size"])
            if not is_ood and sample_sizes is not None and size not in sample_sizes:
                continue

            item = {
                "target": target,
                "sample_size": size,
                "parameters_json": str(row["parameters"]),
                "sample_seed": int(row["sample_seed"]),
                "generation_run_id": int(row["generation_run_id"]),
                "raw_data": row["data"],
            }
            if is_ood:
                ood_rows.append(item)
            else:
                main_cells[(target, size)].append(item)
    finally:
        conn.close()

    return main_cells, ood_rows, runs


def _build_shift_records(
    outer_test_records: list[SampleRecord],
    ood_rows: list[dict[str, Any]],
    shift_seed: int,
) -> list[SampleRecord]:
    rng = np.random.default_rng(shift_seed)
    shift_records: list[SampleRecord] = []

    for item in ood_rows:
        shift_records.append(
            SampleRecord(
                target=item["target"],
                sample_size=item["sample_size"],
                split="shift_test",
                shift_kind="ood_shape_and_n",
                parameters_json=item["parameters_json"],
                sample_seed=item["sample_seed"],
                generation_run_id=item["generation_run_id"],
                raw_data=item["raw_data"],
            )
        )

    by_target: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in outer_test_records:
        by_target[rec.target].append(rec)

    loc_shifts = (2.0, 10.0, 50.0)
    scale_factors = (0.01, 100.0)
    beta_ranges = ((0.0, 100.0), (-2.0, 3.0))

    for target in sorted(by_target):
        pool = by_target[target]
        if target in POSITIVE_FAMILIES:
            chosen = _pick_indices(len(pool), min(len(pool), 12), rng)
            for idx, rec_idx in enumerate(chosen):
                rec = pool[rec_idx]
                c_val = loc_shifts[idx % len(loc_shifts)]
                shift_records.append(_shifted_copy(rec, "positive_loc_shift", "add", arg1=c_val))

        if target == "Beta":
            chosen = _pick_indices(len(pool), min(len(pool), 16), rng)
            for idx, rec_idx in enumerate(chosen):
                rec = pool[rec_idx]
                low, high = beta_ranges[idx % len(beta_ranges)]
                shift_records.append(
                    _shifted_copy(rec, "beta_affine_shift", "affine_unit", arg1=low, arg2=high)
                )

        if target != "Beta":
            chosen = _pick_indices(len(pool), min(len(pool), 10), rng)
            for idx, rec_idx in enumerate(chosen):
                rec = pool[rec_idx]
                factor = scale_factors[idx % len(scale_factors)]
                shift_records.append(_shifted_copy(rec, "scale_shift", "scale", arg1=factor))

    return shift_records


def _pick_indices(total: int, k: int, rng: np.random.Generator) -> list[int]:
    if total <= 0 or k <= 0:
        return []
    return [int(x) for x in rng.choice(total, size=min(total, k), replace=False)]


def _shifted_copy(
    rec: SampleRecord,
    shift_kind: str,
    transform_kind: str,
    *,
    arg1: float = 0.0,
    arg2: float = 1.0,
) -> SampleRecord:
    return SampleRecord(
        target=rec.target,
        sample_size=rec.sample_size,
        split="shift_test",
        shift_kind=shift_kind,
        parameters_json=rec.parameters_json,
        sample_seed=rec.sample_seed,
        generation_run_id=rec.generation_run_id,
        raw_data=rec.raw_data,
        transform_kind=transform_kind,
        transform_arg1=arg1,
        transform_arg2=arg2,
    )


def _featurize_batch(
    records: list[SampleRecord],
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    if not records:
        return []
    if executor is not None:
        chunksize = max(1, min(16, len(records) // (workers * 4)))
        return list(executor.map(_featurize_record, records, chunksize=chunksize))
    if workers <= 1:
        if _WORKER_PIPELINE is None:
            _init_worker()
        return [_featurize_record(rec) for rec in records]
    os.environ.update(dict.fromkeys(_THREAD_ENV_VARS, "1"))
    chunksize = max(1, min(16, len(records) // (workers * 4)))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
    ) as local_executor:
        return list(local_executor.map(_featurize_record, records, chunksize=chunksize))


def _merge_shards(shard_paths: list[Path], output_path: Path, schema: pa.Schema) -> dict[str, Any]:
    tmp_out = output_path.with_suffix(".parquet.tmp")
    split_counts: dict[str, int] = defaultdict(int)
    shift_counts: dict[str, int] = defaultdict(int)
    total_rows = 0

    with pq.ParquetWriter(tmp_out, schema, compression="zstd") as writer:
        for shard_path in shard_paths:
            table = pq.read_table(shard_path, schema=schema)
            writer.write_table(table)
            total_rows += table.num_rows
            for val in table["Split"].to_pylist():
                split_counts[str(val)] += 1
            for val in table["shift_kind"].to_pylist():
                if val:
                    shift_counts[str(val)] += 1

    tmp_out.replace(output_path)
    hasher = hashlib.sha256()
    with output_path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    sha256 = hasher.hexdigest()
    return {
        "total_rows": total_rows,
        "split_counts": dict(split_counts),
        "shift_kind_counts": dict(shift_counts),
        "dataset_sha256": sha256,
    }


def _git_commit_or_none(repo_dir: Path) -> str | None:
    if not repo_dir.exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _derive_cell_seed(base_seed: int, target: str, sample_size: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{target}:{sample_size}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _validate_or_write_shard_state(shards_dir: Path, fingerprint: dict[str, Any]) -> None:
    state_path = shards_dir / "build_state.json"
    existing_shards = list(shards_dir.glob("*.parquet")) if shards_dir.exists() else []
    if state_path.exists():
        stored = json.loads(state_path.read_text(encoding="utf-8"))
        if stored != fingerprint:
            raise ValueError(
                f"Existing shards in {shards_dir} were built with different parameters; "
                "use a clean output directory to avoid mixing incompatible shards"
            )
    elif existing_shards:
        raise ValueError(
            f"Existing shards in {shards_dir} lack build_state.json; "
            "use a clean output directory to avoid mixing incompatible shards"
        )
    else:
        _write_json_atomic(state_path, fingerprint)


def build_feature_dataset(
    *,
    db_path: Path,
    output_dir: Path,
    workers: int = 1,
    families: list[str] | None = None,
    sample_sizes: list[int] | None = None,
    samples_count: int | None = None,
    seed: int = 20260912,
    include_shift_test: bool = False,
    shift_seed: int = 20260913,
) -> Path:
    """Featurize SQLite samples into sharded Parquet files and merge into dataset.parquet."""
    # 1. Validate inputs and load raw samples from SQLite.
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if samples_count is not None and samples_count <= 0:
        raise ValueError("samples_count must be positive")

    main_cells, ood_rows, runs = _fetch_db_rows(
        db_path, families=families, sample_sizes=sample_sizes
    )
    if not main_cells:
        raise ValueError("No matching samples found in SQLite database")

    # 2. Validate shard cache compatibility, assign per-cell splits, and plan pending shards.
    output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = output_dir / "shards"
    fingerprint = {
        "seed": seed,
        "shift_seed": shift_seed if include_shift_test else None,
        "include_shift_test": include_shift_test,
        "samples_count": samples_count,
        "families": sorted(set(families)) if families is not None else None,
        "sample_sizes": sorted(set(sample_sizes)) if sample_sizes is not None else None,
    }
    _validate_or_write_shard_state(shards_dir, fingerprint)
    schema = _parquet_schema()

    shard_paths: list[Path] = []
    pending_shards: list[tuple[Path, list[SampleRecord]]] = []
    outer_test_pool: list[SampleRecord] = []

    for target, size in sorted(main_cells):
        items = main_cells[(target, size)][:samples_count]
        cell_rng = np.random.default_rng(_derive_cell_seed(seed, target, size))
        splits = _assign_cell_splits(len(items), cell_rng)
        cell_records = [
            SampleRecord(
                target=item["target"],
                sample_size=item["sample_size"],
                split=split,
                shift_kind="",
                parameters_json=item["parameters_json"],
                sample_seed=item["sample_seed"],
                generation_run_id=item["generation_run_id"],
                raw_data=item["raw_data"],
            )
            for item, split in zip(items, splits, strict=True)
        ]
        outer_test_pool.extend(rec for rec in cell_records if rec.split == "outer_test")

        shard_path = shards_dir / f"{target}_n{size}.parquet"
        shard_paths.append(shard_path)
        if not shard_path.exists():
            pending_shards.append((shard_path, cell_records))

    if include_shift_test:
        shift_shard = shards_dir / "shift_test.parquet"
        if shift_shard.exists():
            shard_paths.append(shift_shard)
        else:
            shift_records = _build_shift_records(outer_test_pool, ood_rows, shift_seed)
            if shift_records:
                shard_paths.append(shift_shard)
                pending_shards.append((shift_shard, shift_records))

    # 3. Featurize only missing shards using at most one shared spawn pool.
    with ExitStack() as stack:
        executor: ProcessPoolExecutor | None = None
        if pending_shards and workers > 1:
            os.environ.update(dict.fromkeys(_THREAD_ENV_VARS, "1"))
            executor = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_worker,
                )
            )
        for shard_path, records in pending_shards:
            rows = _featurize_batch(records, workers=workers, executor=executor)
            _write_shard_atomic(shard_path, rows, schema)

    # 4. Merge all shards into dataset.parquet and write the manifest.
    dataset_path = output_dir / "dataset.parquet"
    merge_stats = _merge_shards(shard_paths, dataset_path, schema)

    repo_root = Path(__file__).resolve().parents[1]
    manifest = {
        "dataset_path": str(dataset_path),
        "db_path": str(db_path),
        "seed": seed,
        "shift_seed": shift_seed if include_shift_test else None,
        "samples_count_limit": samples_count,
        "feature_count": len(FEATURE_NAMES),
        "status_count": len(STATUS_NAMES),
        "git_commits": {
            "pysatl_expert": _git_commit_or_none(repo_root),
            "pysatl_experiment": _git_commit_or_none(repo_root.parent / "pysatl-experiment"),
        },
        "generation_runs": [
            {
                "id": run["id"],
                "name": run["name"],
                "distribution": run["distribution"],
                "sample_sizes": json.loads(run["sample_sizes"])
                if isinstance(run["sample_sizes"], str)
                else run["sample_sizes"],
                "samples_count": run["samples_count"],
                "parameter_config": json.loads(run["parameter_config"])
                if isinstance(run["parameter_config"], str)
                else run["parameter_config"],
                "seed": run["seed"],
            }
            for run in runs
        ],
        **merge_stats,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    _write_json_atomic(manifest_path, manifest)
    return dataset_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build sharded Parquet feature dataset from pysatl-experiment SQLite DB."
    )
    parser.add_argument("--db-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--families", type=str, nargs="+", default=None)
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--samples-count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--include-shift-test", action="store_true")
    parser.add_argument("--shift-seed", type=int, default=20260913)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = _parse_args(argv)
    dataset_path = build_feature_dataset(
        db_path=args.db_path,
        output_dir=args.output_dir,
        workers=args.workers,
        families=args.families,
        sample_sizes=args.sample_sizes,
        samples_count=args.samples_count,
        seed=args.seed,
        include_shift_test=args.include_shift_test,
        shift_seed=args.shift_seed,
    )
    print(f"Dataset written to {dataset_path}")


if __name__ == "__main__":
    main()
