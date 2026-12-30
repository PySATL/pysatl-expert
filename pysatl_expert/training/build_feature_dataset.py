"""Build sharded Parquet feature dataset from pysatl-experiment generation configs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import chain, islice
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pysatl_experiment.generation import iter_labelled_samples
from pysatl_experiment.types.configuration import GenerationOnlyExperimentConfig

from pysatl_expert._provenance import editable_commit, git_commit
from pysatl_expert.core.pipeline_components import PipelineComponents
from pysatl_expert.criteria.selectors.selector import CriterionSelector
from pysatl_expert.distributions import create_all_distributions
from pysatl_expert.models.feature_extractor import FeatureExtractor
from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.pipeline import DistributionPipeline
from pysatl_expert.training.commands import CONFIG_INDEX, build_dataset_arguments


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
    """One labelled sample detached from the generation reader."""

    target: str
    sample_size: int
    split: str
    shift_kind: str
    parameters_json: str
    sample_seed: int
    generation_run_id: int
    sample_index: int
    values: np.ndarray
    transform_kind: str = "identity"
    transform_arg1: float = 0.0
    transform_arg2: float = 1.0


def _build_pipeline() -> DistributionPipeline:
    components = PipelineComponents(
        distributions=create_all_distributions(),
        criterion_selector=CriterionSelector(feature_names=FEATURE_NAMES),
        method=None,
        feature_extractor=FeatureExtractor(),
    )
    return DistributionPipeline(components)


def _init_worker() -> None:
    global _WORKER_PIPELINE
    os.environ.update(dict.fromkeys(_THREAD_ENV_VARS, "1"))
    _WORKER_PIPELINE = _build_pipeline()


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
    sample = _apply_transform(record.values, record)
    analysis = pipeline.analyze_catalog(sample)
    vec = FeatureVector(analysis.sample_stats, analysis.statistics)
    values = np.asarray(vec.as_flat_list(feature_names=FEATURE_NAMES), dtype=np.float64)
    statuses = FeatureVector.extract_status_codes(analysis, FEATURE_NAMES)
    overflow = np.abs(values) > np.finfo(np.float32).max
    values[overflow] = np.nan
    statuses[overflow] = 2
    return {
        "features": values,
        "statuses": statuses.tolist(),
        "Target": record.target,
        "Split": record.split,
        "shift_kind": record.shift_kind,
        "true_params_json": record.parameters_json,
        "sample_seed": record.sample_seed,
        "generation_run_id": record.generation_run_id,
        "sample_index": record.sample_index,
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
            pa.field("sample_index", pa.int64()),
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
    columns["sample_index"] = pa.array([r["sample_index"] for r in rows], type=pa.int64())
    return pa.table(columns, schema=schema)


@dataclass(frozen=True)
class Source:
    """One configuration selected for this build. IDs are local to the manifest."""

    run_id: int
    path: Path
    config: GenerationOnlyExperimentConfig
    target: str
    ood: bool


def _sources(
    config_dir: Path, families: list[str] | None, sizes: list[int] | None, include_shift_test: bool
) -> list[Source]:
    if not config_dir.is_dir():
        raise FileNotFoundError(f"Config directory not found: {config_dir}")
    index = config_dir / CONFIG_INDEX
    paths = (
        [config_dir / name for name in index.read_text(encoding="utf-8").splitlines()]
        if index.exists()
        else sorted(config_dir.glob("*.json"))
    )
    sources: list[Source] = []
    names: set[str] = set()
    for path in paths:
        if path.parent != config_dir or path.suffix != ".json":
            raise ValueError(f"Invalid generation config path: {path}")
        cfg = GenerationOnlyExperimentConfig.model_validate_json(path.read_text(encoding="utf-8"))
        if cfg.experiment_name in names:
            raise ValueError(f"Duplicate experiment: {cfg.experiment_name}")
        names.add(cfg.experiment_name)
        target = DISTRIBUTION_TO_TARGET.get(cfg.distribution.distribution_type)
        if target is None:
            raise ValueError(f"Unsupported distribution in {path}")
        if families is not None and target not in families:
            continue
        ood = cfg.experiment_name.endswith("_ood_shift_generation_only")
        if ood and not include_shift_test:
            continue
        if not ood and sizes is not None and not set(sizes).intersection(cfg.generate.sample_sizes):
            continue
        sources.append(Source(len(sources) + 1, path, cfg, target, ood))
    return sources


def _records(
    source: Source, size: int, batch_size: int, runs: dict[int, dict[str, Any]]
) -> Iterator[SampleRecord]:
    for row in iter_labelled_samples(source.path, sample_size=size, batch_size=batch_size):
        run = runs[source.run_id]
        if (
            row.distribution_type != run["distribution"]
            or row.key.experiment_name != run["name"]
            or run.setdefault("series_id", row.key.series_id) != row.key.series_id
        ):
            raise ValueError(f"Inconsistent sample identity for {source.path}")
        yield SampleRecord(
            target=source.target,
            sample_size=size,
            split="shift_test" if source.ood else "train",
            shift_kind="ood_shape_and_n" if source.ood else "",
            parameters_json=json.dumps(dict(row.parameters), sort_keys=True),
            sample_seed=row.sample_seed,
            generation_run_id=source.run_id,
            sample_index=row.key.sample_index,
            values=row.sample.values,
        )


def _write_shard_atomic(
    path: Path,
    records: Iterable[SampleRecord],
    schema: pa.Schema,
    batch_size: int,
    workers: int,
    executor: ProcessPoolExecutor | None,
) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    stream = iter(records)
    try:
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            while batch := list(islice(stream, batch_size)):
                rows = _featurize_batch(batch, workers=workers, executor=executor)
                writer.write_table(_rows_to_table(rows, schema))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class _ShiftPool:
    """Reservoir sample held-out rows without retaining all the original observations."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._seen: dict[str, int] = defaultdict(int)
        self.by_target: dict[str, list[SampleRecord]] = defaultdict(list)

    def collect(self, records: Iterable[SampleRecord]) -> Iterator[SampleRecord]:
        for record in records:
            if record.split == "outer_test":
                target = record.target
                self._seen[target] += 1
                pool = self.by_target[target]
                # Each family uses at most 12 location and 10 scale transformations.
                if len(pool) < 22:
                    pool.append(record)
                else:
                    index = self._rng.integers(self._seen[target])
                    if index < len(pool):
                        pool[index] = record
            yield record


def _build_shift_records(
    by_target: dict[str, list[SampleRecord]],
    shift_seed: int,
) -> list[SampleRecord]:
    rng = np.random.default_rng(shift_seed)
    shift_records: list[SampleRecord] = []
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
    return replace(
        rec,
        split="shift_test",
        shift_kind=shift_kind,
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
    if _WORKER_PIPELINE is None:
        _init_worker()
    return [_featurize_record(rec) for rec in records]


def _merge_shards(shard_paths: list[Path], output_path: Path, schema: pa.Schema) -> dict[str, Any]:
    tmp_out = output_path.with_suffix(".parquet.tmp")
    split_counts: dict[str, int] = defaultdict(int)
    shift_counts: dict[str, int] = defaultdict(int)
    total_rows = 0

    with pq.ParquetWriter(tmp_out, schema, compression="zstd") as writer:
        for shard_path in shard_paths:
            with pq.ParquetFile(shard_path) as shard:
                if not shard.schema_arrow.equals(schema):
                    raise ValueError(f"Incompatible feature schema: {shard_path}")
                for batch in shard.iter_batches(batch_size=1024):
                    writer.write_batch(batch)
                    total_rows += batch.num_rows
                    for val in batch["Split"].to_pylist():
                        split_counts[str(val)] += 1
                    for val in batch["shift_kind"].to_pylist():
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


def _plan_sources(
    sources: list[Source],
    families: list[str] | None,
    sample_sizes: list[int] | None,
) -> tuple[dict[tuple[str, int], list[Source]], dict[int, dict[str, Any]]]:
    cells: dict[tuple[str, int], list[Source]] = defaultdict(list)
    runs: dict[int, dict[str, Any]] = {}
    for source in sources:
        config = source.config
        settings = config.generate
        runs[source.run_id] = {
            "id": source.run_id,
            "name": config.experiment_name,
            "distribution": config.distribution.distribution_type,
            "sample_sizes": settings.sample_sizes,
            "samples_count": settings.samples_count,
            "parameter_config": config.distribution.model_dump(mode="json")["distribution_params"],
            "seed": settings.seed,
        }
        if not source.ood:
            for size in settings.sample_sizes:
                if sample_sizes is None or size in sample_sizes:
                    cells[source.target, size].append(source)
    if not cells:
        raise ValueError("No matching generation configurations")
    if families and set(families) - {key[0] for key in cells}:
        raise ValueError("Some requested families have no matching configuration")

    return cells, runs


def build_feature_dataset(
    *,
    config_dir: Path,
    batch_size: int = 128,
    output_dir: Path,
    workers: int = 1,
    families: list[str] | None = None,
    sample_sizes: list[int] | None = None,
    samples_count: int | None = None,
    seed: int = 20260912,
    include_shift_test: bool = False,
    shift_seed: int = 20260913,
) -> Path:
    """Stream labelled samples from generation configs into resumable Parquet shards."""
    if workers <= 0 or batch_size <= 0:
        raise ValueError("workers and batch_size must be positive")
    if samples_count is not None and samples_count <= 0:
        raise ValueError("samples_count must be positive")

    sources = _sources(config_dir, families, sample_sizes, include_shift_test)
    cells, runs = _plan_sources(sources, families, sample_sizes)
    shards_dir = output_dir / "shards"
    packages = {
        name: version(name) for name in ("pysatl-criterion", "pysatl-experiment", "numpy", "scipy")
    }
    fingerprint = {
        "seed": seed,
        "shift_seed": shift_seed if include_shift_test else None,
        "include_shift_test": include_shift_test,
        "samples_count": samples_count,
        "sample_sizes": sorted(set(sample_sizes)) if sample_sizes is not None else None,
        "features": list(FEATURE_NAMES),
        "packages": packages,
        "sources": [
            hashlib.sha256(
                json.dumps(
                    [str(src.path.resolve()), runs[src.run_id], src.config.storage_connection],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            for src in sources
        ],
    }
    _validate_or_write_shard_state(shards_dir, fingerprint)
    schema = _parquet_schema()
    shard_paths: list[Path] = []
    outer_test_pool = _ShiftPool(shift_seed) if include_shift_test else None
    shift_shard = shards_dir / "shift_test.parquet"

    with ExitStack() as stack:
        executor: ProcessPoolExecutor | None = None

        def process(path: Path, records: Iterable[SampleRecord]) -> None:
            nonlocal executor
            logging.getLogger(__name__).info(
                "%s %s", "Reusing" if path.exists() else "Building", path.name
            )
            shard_paths.append(path)
            if path.exists():
                # Still verify completeness and source identities on resume.
                for _ in records:
                    pass
                return
            if workers > 1 and executor is None:
                os.environ.update(dict.fromkeys(_THREAD_ENV_VARS, "1"))
                executor = stack.enter_context(
                    ProcessPoolExecutor(
                        max_workers=workers,
                        mp_context=multiprocessing.get_context("spawn"),
                        initializer=_init_worker,
                    )
                )
            _write_shard_atomic(path, records, schema, batch_size, workers, executor)

        for (target, size), group in sorted(cells.items()):
            count = sum(src.config.generate.samples_count for src in group)
            if samples_count is not None:
                count = min(count, samples_count)
            rng = np.random.default_rng(_derive_cell_seed(seed, target, size))
            splits = _assign_cell_splits(count, rng)
            stream = chain.from_iterable(_records(src, size, batch_size, runs) for src in group)
            records = (
                replace(rec, split=split)
                for rec, split in zip(islice(stream, count), splits, strict=True)
            )
            process(
                shards_dir / f"{target}_n{size}.parquet",
                outer_test_pool.collect(records)
                if outer_test_pool is not None and not shift_shard.exists()
                else records,
            )

        if outer_test_pool is not None:
            ood = [src for src in sources if src.ood]
            shifted = _build_shift_records(outer_test_pool.by_target, shift_seed)
            if ood or shifted or shift_shard.exists():
                extras = chain.from_iterable(
                    _records(src, size, batch_size, runs)
                    for src in ood
                    for size in src.config.generate.sample_sizes
                )
                process(shift_shard, chain(extras, shifted))

    dataset_path = output_dir / "dataset.parquet"
    merge_stats = _merge_shards(shard_paths, dataset_path, schema)

    repo_root = Path(__file__).resolve().parents[2]
    manifest = {
        "dataset_path": str(dataset_path),
        "config_dir": str(config_dir),
        "packages": packages,
        "seed": seed,
        "shift_seed": shift_seed if include_shift_test else None,
        "samples_count_limit": samples_count,
        "feature_count": len(FEATURE_NAMES),
        "status_count": len(STATUS_NAMES),
        "git_commits": {
            "pysatl_expert": git_commit(repo_root),
            "pysatl_experiment": editable_commit("pysatl-experiment"),
        },
        "generation_runs": [run for run in runs.values() if "series_id" in run],
        **merge_stats,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    _write_json_atomic(manifest_path, manifest)
    return dataset_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    build_dataset_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    run(build_parser().parse_args(argv))


def run(args: argparse.Namespace) -> None:
    dataset_path = build_feature_dataset(
        config_dir=args.config_dir,
        batch_size=args.batch_size,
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
