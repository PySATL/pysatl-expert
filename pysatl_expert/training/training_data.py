"""Load frozen Expert datasets without including labels or metadata in the feature schema."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from pysatl_expert.models.feature_vector import FeatureVector


@dataclass
class TrainingData:
    """Projected frames and the original split counts, including unrequested splits."""

    frames: dict[str, pd.DataFrame]
    counts: dict[str, int]
    dataset_sha256: str | None = None


def _parquet_digest(path: Path, expected: str | None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected is not None and expected != actual:
        raise ValueError("Dataset SHA-256 differs from feature selection. Rerun feature selection.")
    manifest_path = path.with_name("dataset_manifest.json")
    if path.name == "dataset.parquet" and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_sha256") != actual:
            raise ValueError("Dataset SHA-256 does not match dataset_manifest.json")
        criterion = manifest.get("packages", {}).get("pysatl-criterion")
        if criterion and criterion != version("pysatl-criterion"):
            raise ValueError("Dataset was built with a different pysatl-criterion version")
    return actual


def _load_parquet(
    path: Path, chunksize: int, train_only: bool, expected_sha256: str | None
) -> TrainingData:
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise ImportError("Install Parquet support with poetry install -E parquet") from exc

    digest = _parquet_digest(path, expected_sha256)
    dataset = ds.dataset(path, format="parquet")
    features = list(FeatureVector.FEATURE_NAMES)
    columns = [*features, "Target"]
    missing = {*columns, "Split"}.difference(dataset.schema.names)
    if missing:
        raise ValueError("Missing Parquet columns: " + ", ".join(sorted(missing)))

    counts: Counter[str] = Counter()
    for batch in dataset.to_batches(columns=["Split"], batch_size=chunksize):
        counts.update(batch.column(0).to_pylist())
    if not {"train", "outer_test"} <= counts.keys() <= {"train", "val", "outer_test", "shift_test"}:
        raise ValueError(
            "Invalid Split column. Expected train and outer_test with optional val and shift_test"
        )

    # Scan feature columns once. Selection never materializes held-out features.
    selected = ["train"] if train_only else list(counts)
    chunks: dict[str, list[pd.DataFrame]] = {name: [] for name in selected}
    batches = dataset.to_batches(
        columns=[*columns, "Split"],
        filter=ds.field("Split") == "train" if train_only else None,
        batch_size=chunksize,
    )
    for batch in batches:
        if batch.num_rows == 0:
            continue
        frame = batch.to_pandas()
        if frame["Target"].isna().any() or (frame["Target"] == "").any():
            raise ValueError(f"Missing Target in {path}")
        for split, part in frame.groupby("Split", sort=False, observed=True):
            features_only = part[features].to_numpy(dtype=np.float32)
            if np.isinf(features_only).any():
                raise ValueError(f"Infinite features in {path} ({split})")
            projected = pd.DataFrame(features_only, columns=features)
            projected["Target"] = part["Target"].to_numpy()
            chunks[split].append(projected)
    frames = {split: pd.concat(parts, ignore_index=True) for split, parts in chunks.items()}
    return TrainingData(frames, dict(counts), digest)


def load_training_data(
    path: Path,
    *,
    train_only: bool = False,
    chunksize: int = 50_000,
    expected_sha256: str | None = None,
) -> TrainingData:
    """Select features in model order, preserving the dataset's existing split assignments."""
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    if path.suffix.lower() == ".parquet":
        return _load_parquet(path, chunksize, train_only, expected_sha256)
    if path.suffix.lower() != ".csv" or expected_sha256 is not None:
        raise ValueError("Expected a frozen CSV or Parquet dataset")

    columns = [*FeatureVector.FEATURE_NAMES, "Target"]
    chunks: dict[str, list[pd.DataFrame]] = {"train": []}
    if not train_only:
        chunks["outer_test"] = []
    counts: Counter[str] = Counter()
    for frame in pd.read_csv(
        path,
        usecols=[*columns, "Split"],
        dtype=dict.fromkeys(FeatureVector.FEATURE_NAMES, np.float32),
        chunksize=chunksize,
    ):
        if np.isinf(frame[list(FeatureVector.FEATURE_NAMES)].to_numpy()).any():
            raise ValueError(f"Infinite features in {path}")
        counts.update(frame["Split"])
        for split, parts in chunks.items():
            parts.append(frame.loc[frame["Split"] == split, columns])
    if set(counts) != {"train", "outer_test"}:
        raise ValueError("Frozen dataset Split column must contain train and outer_test rows")
    return TrainingData(
        {split: pd.concat(parts, ignore_index=True) for split, parts in chunks.items()},
        dict(counts),
    )


def load_frozen_training_dataset(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the training and independent test partitions in the original API."""
    frames = load_training_data(path).frames
    return frames["train"], frames["outer_test"]


def load_frozen_training_partition(
    path: Path, *, chunksize: int = 50_000
) -> tuple[pd.DataFrame, int]:
    """Read training features and count outer-test rows."""
    data = load_training_data(path, train_only=True, chunksize=chunksize)
    return data.frames["train"], data.counts["outer_test"]
