from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
from pathlib import Path
from typing import Any

from pysatl_expert._provenance import editable_commit
from pysatl_expert.models.tabular_model import VALID_FEATURE_REPRESENTATIONS


MANIFEST_FORMAT_VERSION = 1
_MAX_MANIFEST_BYTES = 1_000_000
_HASH_CHUNK_BYTES = 1024 * 1024
_CRITERION_REVISION_ERROR = "Criterion source revision is not validated for this model"
_GIT_REVISION_PATTERN = re.compile(r"^[0-9a-fA-F]{40}$")
_RUNTIME_DISTRIBUTIONS = {
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit_learn": "scikit-learn",
    "joblib": "joblib",
}
_PACKAGE_DISTRIBUTIONS = {
    "pysatl_expert": "pysatl-expert",
    "pysatl_criterion": "pysatl-criterion",
}


class ModelCompatibilityError(ValueError):
    """Raised when a model bundle is damaged, stale, or incompatible."""


def _prototype_constraints() -> dict[str, Any]:
    return {
        "positive_distributions_loc": 0.0,
        "beta_support": [0.0, 1.0],
        "validated_sample_size": {"min": 50, "max": 1000},
        "score_interpretation": "uncalibrated_recommendation",
    }


def manifest_path_for(model_path: str | Path) -> Path:
    """Return the mandatory manifest path adjacent to a joblib model."""
    return Path(model_path).with_suffix(".manifest.json")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _installed_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _runtime_versions(*, include_catboost: bool = False) -> dict[str, str]:
    versions = {"python": platform.python_version()}
    versions.update(
        {
            key: _installed_version(distribution)
            for key, distribution in _RUNTIME_DISTRIBUTIONS.items()
        }
    )
    if include_catboost:
        versions["catboost"] = _installed_version("catboost")
    return versions


def _package_versions() -> dict[str, str]:
    return {
        key: _installed_version(distribution)
        for key, distribution in _PACKAGE_DISTRIBUTIONS.items()
    }


def _criterion_revision_from_direct_url(direct_url_text: str | None) -> str:
    """Read the installed Criterion source commit recorded by pip/Poetry."""
    try:
        if not direct_url_text:
            raise ValueError("direct_url.json is missing")
        direct_url = json.loads(direct_url_text)
        if isinstance(direct_url, dict) and "dir_info" in direct_url:
            revision = editable_commit("pysatl-criterion")
            if revision and _GIT_REVISION_PATTERN.fullmatch(revision):
                return revision.lower()
            raise ValueError("Missing editable Criterion commit")
        if isinstance(direct_url, dict) and str(direct_url.get("url", "")).startswith(
            "https://test-files.pythonhosted.org/"
        ):
            digest = direct_url["archive_info"]["hashes"]["sha256"]
            if re.fullmatch(r"[a-f0-9]{64}", digest):
                return f"testpypi:{digest}"
            raise ValueError("Missing TestPyPI wheel hash")
        vcs_info = direct_url["vcs_info"]
        if vcs_info["vcs"] != "git":
            raise ValueError("installed Criterion source is not Git")
        revision = vcs_info["commit_id"]
        if not isinstance(revision, str) or not _GIT_REVISION_PATTERN.fullmatch(revision):
            raise ValueError("commit_id is not a full Git SHA")
        return revision.lower()
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ModelCompatibilityError(_CRITERION_REVISION_ERROR) from exc


def _installed_criterion_revision() -> str:
    """Identify a registry release by version and a Git installation by commit."""
    try:
        distribution = importlib.metadata.distribution("pysatl-criterion")
        direct_url_text = distribution.read_text("direct_url.json")
        if direct_url_text is None:
            # Index installs have no PEP 610 metadata. Never fall back for malformed URLs.
            version = distribution.version
            if not version or version == "unknown":
                raise ModelCompatibilityError(_CRITERION_REVISION_ERROR)
            return f"release:{version}"
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError) as exc:
        raise ModelCompatibilityError(_CRITERION_REVISION_ERROR) from exc
    return _criterion_revision_from_direct_url(direct_url_text)


def _portable_feature_configuration(selection_document: dict[str, Any]) -> dict[str, Any]:
    """Keep only model-relevant fields; training paths are intentionally excluded."""
    required = ("schema_version", "family_map", "feature_schema", "selector", "selection")
    missing = [key for key in required if key not in selection_document]
    if missing:
        raise ModelCompatibilityError(
            "Feature selection document is missing: " + ", ".join(missing)
        )
    return {key: selection_document[key] for key in required}


def _selected_feature_summary(stage1: list[str], stage2: dict[str, list[str]]) -> dict[str, Any]:
    required = set(stage1)
    for features in stage2.values():
        required.update(features)
    gof = sorted(feature for feature in required if "__" in feature)
    descriptive = sorted(required.difference(gof))
    return {
        "stage1": stage1,
        "stage2": stage2,
        "required_total": len(required),
        "gof_statistics": len(gof),
        "descriptive": descriptive,
    }


def build_model_manifest(
    model_path: str | Path,
    model: object,
    selection_document: dict[str, Any],
) -> dict[str, Any]:
    """Build a portable manifest for an existing trusted model file."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    portable_config = _portable_feature_configuration(selection_document)
    feature_schema = list(portable_config["feature_schema"])
    family_map = portable_config["family_map"]
    selection = portable_config["selection"]
    stage1 = list(selection["stage1_features"])
    stage2 = {family: list(features) for family, features in selection["stage2_features"].items()}
    classes = sorted(member for members in family_map.values() for member in members)

    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "model": {
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "serialization": "joblib",
            "type": f"{type(model).__module__}.{type(model).__qualname__}",
            "architecture": "hierarchical",
            "model_type": str(getattr(model, "model_type", "hierarchical_rf")),
            "supports_incremental_update": bool(
                getattr(model, "supports_incremental_update", False)
            ),
        },
        "feature_representation": str(getattr(model, "feature_representation", "raw")),
        "runtime": _runtime_versions(),
        "packages": _package_versions(),
        "criterion_revision": _installed_criterion_revision(),
        "classes": classes,
        "families": family_map,
        "feature_schema": {
            "size": len(feature_schema),
            "sha256": _canonical_sha256(feature_schema),
            "names": feature_schema,
        },
        "selected_features": _selected_feature_summary(stage1, stage2),
        "feature_configuration": {
            "schema_version": portable_config["schema_version"],
            "sha256": _canonical_sha256(portable_config),
            "selector": portable_config["selector"],
        },
        "constraints": _prototype_constraints(),
    }
    validate_loaded_model(model, manifest)
    return manifest


def build_flat_model_manifest(
    model_path: str | Path,
    model: object,
    *,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a portable manifest for a flat tabular model file."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    raw_features = getattr(model, "feature_names", None)
    if not isinstance(raw_features, list) or not raw_features:
        raise ModelCompatibilityError("Flat model must define non-empty feature_names")
    feature_schema = list(raw_features)
    classes = sorted(str(value) for value in getattr(model, "classes_", []))
    if len(classes) < 2:
        raise ModelCompatibilityError("Flat model must define at least two target classes")

    gof = sorted(feature for feature in feature_schema if "__" in feature)
    descriptive = sorted(set(feature_schema).difference(gof))
    model_type = str(getattr(model, "model_type", "flat"))
    feature_representation = str(getattr(model, "feature_representation", "raw"))
    supports_inc = bool(getattr(model, "supports_incremental_update", False))

    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "model": {
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "serialization": "joblib",
            "type": f"{type(model).__module__}.{type(model).__qualname__}",
            "architecture": "flat",
            "model_type": model_type,
            "supports_incremental_update": supports_inc,
        },
        "feature_representation": feature_representation,
        "runtime": _runtime_versions(include_catboost=(model_type == "catboost")),
        "packages": _package_versions(),
        "criterion_revision": _installed_criterion_revision(),
        "classes": classes,
        "feature_schema": {
            "size": len(feature_schema),
            "sha256": _canonical_sha256(feature_schema),
            "names": feature_schema,
        },
        "selected_features": {
            "required": feature_schema,
            "required_total": len(feature_schema),
            "gof_statistics": len(gof),
            "descriptive": descriptive,
        },
        "constraints": _prototype_constraints() if constraints is None else constraints,
    }
    validate_loaded_model(model, manifest)
    return manifest


def write_model_manifest(
    model_path: str | Path,
    model: object,
    selection_document: dict[str, Any] | None = None,
    *,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write the manifest adjacent to a trusted model file."""
    path = manifest_path_for(model_path)
    if selection_document is None:
        manifest = build_flat_model_manifest(model_path, model, constraints=constraints)
    else:
        manifest = build_model_manifest(model_path, model, selection_document)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_path.open("w", encoding="utf-8") as target:
        json.dump(manifest, target, ensure_ascii=False, indent=2)
        target.write("\n")
    temporary_path.replace(path)
    return manifest


def _require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ModelCompatibilityError(f"Model manifest {label} must be an object")
    return value


def _validate_runtime(manifest: dict[str, Any]) -> None:
    recorded = _require_mapping(manifest.get("runtime"), "runtime")
    model_info = _require_mapping(manifest.get("model"), "model")
    include_catboost = model_info.get("model_type") == "catboost"
    current = _runtime_versions(include_catboost=include_catboost)
    recorded_python = str(recorded.get("python", ""))
    if recorded_python.split(".")[:2] != current["python"].split(".")[:2]:
        raise ModelCompatibilityError(
            "Model Python version is incompatible: "
            f"trained with {recorded_python}, running {current['python']}"
        )
    expected_keys = list(_RUNTIME_DISTRIBUTIONS)
    if include_catboost:
        expected_keys.append("catboost")
    for key in expected_keys:
        if recorded.get(key) != current[key]:
            raise ModelCompatibilityError(
                f"Model runtime dependency {key} is incompatible: "
                f"trained with {recorded.get(key)!r}, running {current[key]!r}"
            )
    recorded_packages = _require_mapping(manifest.get("packages"), "packages")
    current_packages = _package_versions()
    for key in _PACKAGE_DISTRIBUTIONS:
        if recorded_packages.get(key) != current_packages[key]:
            raise ModelCompatibilityError(
                f"Model package {key} is incompatible: "
                f"trained with {recorded_packages.get(key)!r}, "
                f"running {current_packages[key]!r}"
            )


def _validate_selected_features(manifest: dict[str, Any], feature_names: list[str]) -> None:
    selected = _require_mapping(manifest.get("selected_features"), "selected_features")
    stage1 = selected.get("stage1")
    stage2 = selected.get("stage2")
    if (
        not isinstance(stage1, list)
        or not stage1
        or not all(isinstance(feature, str) for feature in stage1)
    ):
        raise ModelCompatibilityError("Model manifest Stage 1 features are invalid")
    expected_stage2 = {name for name, members in manifest["families"].items() if len(members) > 1}
    if not isinstance(stage2, dict) or set(stage2) != expected_stage2:
        raise ModelCompatibilityError("Model manifest Stage 2 features are invalid")
    if any(
        not isinstance(features, list)
        or not features
        or not all(isinstance(feature, str) for feature in features)
        for features in stage2.values()
    ):
        raise ModelCompatibilityError("Model manifest Stage 2 features are invalid")
    if len(stage1) != len(set(stage1)) or any(
        len(features) != len(set(features)) for features in stage2.values()
    ):
        raise ModelCompatibilityError("Model manifest selected features contain duplicates")
    unknown = set(stage1)
    for features in stage2.values():
        unknown.update(features)
    unknown.difference_update(feature_names)
    if unknown:
        raise ModelCompatibilityError(
            "Model manifest selects unknown features: " + ", ".join(sorted(unknown))
        )
    expected = _selected_feature_summary(stage1, stage2)
    if selected != expected:
        raise ModelCompatibilityError("Model manifest selected-feature summary is inconsistent")


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ModelCompatibilityError(
            f"Model manifest is missing: {path}. " "Install or download the complete model bundle."
        )
    if path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise ModelCompatibilityError("Model manifest is unexpectedly large")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelCompatibilityError(f"Model manifest cannot be read: {exc}") from exc
    return _require_mapping(manifest, "root")


def _validate_model_file(path: Path, manifest: dict[str, Any]) -> None:
    model_info = _require_mapping(manifest.get("model"), "model")
    if model_info.get("filename") != path.name:
        raise ModelCompatibilityError("Model manifest filename does not match the model")
    if model_info.get("serialization") != "joblib":
        raise ModelCompatibilityError("Unsupported model serialization format")
    if model_info.get("size_bytes") != path.stat().st_size:
        raise ModelCompatibilityError("Model file size does not match the manifest")
    if model_info.get("sha256") != _sha256_file(path):
        raise ModelCompatibilityError("Model SHA-256 does not match the manifest")


def _validate_feature_schema(manifest: dict[str, Any]) -> list[str]:
    schema = _require_mapping(manifest.get("feature_schema"), "feature_schema")
    feature_names = schema.get("names")
    if (
        not isinstance(feature_names, list)
        or not feature_names
        or not all(isinstance(name, str) and name for name in feature_names)
        or len(feature_names) != len(set(feature_names))
    ):
        raise ModelCompatibilityError("Model feature schema is invalid")
    if schema.get("size") != len(feature_names):
        raise ModelCompatibilityError("Model feature schema size is inconsistent")
    if schema.get("sha256") != _canonical_sha256(feature_names):
        raise ModelCompatibilityError("Model feature schema hash is inconsistent")
    return feature_names


def _validate_feature_configuration(
    manifest: dict[str, Any], expected_feature_schema: list[str]
) -> None:
    families = _require_mapping(manifest.get("families"), "families")
    if not families or any(
        not isinstance(members, list)
        or not members
        or not all(isinstance(member, str) for member in members)
        for members in families.values()
    ):
        raise ModelCompatibilityError("Model manifest must contain at least one valid family")
    classes = manifest.get("classes")
    expected_classes = sorted(member for members in families.values() for member in members)
    if (
        classes != expected_classes
        or len(expected_classes) < 2
        or len(classes) != len(set(classes))
    ):
        raise ModelCompatibilityError("Model manifest classes and families are inconsistent")
    _validate_selected_features(manifest, expected_feature_schema)
    if manifest.get("constraints") != _prototype_constraints():
        raise ModelCompatibilityError("Model prototype constraints are incompatible")

    selected = manifest["selected_features"]
    feature_configuration = _require_mapping(
        manifest.get("feature_configuration"), "feature_configuration"
    )
    portable_configuration = {
        "schema_version": feature_configuration.get("schema_version"),
        "family_map": families,
        "feature_schema": expected_feature_schema,
        "selector": feature_configuration.get("selector"),
        "selection": {
            "stage1_features": selected["stage1"],
            "stage2_features": selected["stage2"],
        },
    }
    if feature_configuration.get("sha256") != _canonical_sha256(portable_configuration):
        raise ModelCompatibilityError("Model feature configuration hash is inconsistent")


def _validate_flat_configuration(
    manifest: dict[str, Any], expected_feature_schema: list[str]
) -> None:
    classes = manifest.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(isinstance(member, str) and member for member in classes)
        or classes != sorted(set(classes))
    ):
        raise ModelCompatibilityError("Model manifest classes are invalid")
    selected = _require_mapping(manifest.get("selected_features"), "selected_features")
    gof = sorted(feature for feature in expected_feature_schema if "__" in feature)
    descriptive = sorted(set(expected_feature_schema).difference(gof))
    expected_selected = {
        "required": expected_feature_schema,
        "required_total": len(expected_feature_schema),
        "gof_statistics": len(gof),
        "descriptive": descriptive,
    }
    if selected != expected_selected:
        raise ModelCompatibilityError("Model manifest selected-feature summary is inconsistent")
    model_info = _require_mapping(manifest.get("model"), "model")
    if not isinstance(model_info.get("supports_incremental_update"), bool):
        raise ModelCompatibilityError("Model manifest supports_incremental_update must be bool")
    if not isinstance(model_info.get("model_type"), str) or not model_info["model_type"]:
        raise ModelCompatibilityError("Model manifest model_type is invalid")


def verify_model_manifest(model_path: str | Path) -> dict[str, Any]:
    """Verify bundle integrity and internal compatibility before deserialization."""
    path = Path(model_path)
    manifest_path = manifest_path_for(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    manifest = _read_manifest(manifest_path)
    recorded_criterion_revision = manifest.get("criterion_revision")
    current_criterion_revision = _installed_criterion_revision()
    if isinstance(recorded_criterion_revision, str) and _GIT_REVISION_PATTERN.fullmatch(
        recorded_criterion_revision
    ):
        recorded_criterion_revision = recorded_criterion_revision.lower()
    if recorded_criterion_revision != current_criterion_revision:
        raise ModelCompatibilityError(_CRITERION_REVISION_ERROR)
    if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise ModelCompatibilityError("Unsupported model manifest format version")
    _validate_model_file(path, manifest)
    feature_representation = manifest.get("feature_representation", "raw")
    if feature_representation not in VALID_FEATURE_REPRESENTATIONS:
        raise ModelCompatibilityError(
            f"Unsupported feature_representation in manifest: {feature_representation!r}"
        )
    feature_schema = _validate_feature_schema(manifest)
    architecture = _require_mapping(manifest.get("model"), "model").get(
        "architecture", "hierarchical"
    )
    if architecture == "hierarchical":
        _validate_feature_configuration(manifest, feature_schema)
    elif architecture == "flat":
        _validate_flat_configuration(manifest, feature_schema)
    else:
        raise ModelCompatibilityError(f"Unsupported model architecture: {architecture!r}")
    _validate_runtime(manifest)
    return manifest


def validate_loaded_model(model: object, manifest: dict[str, Any]) -> None:
    """Validate deserialized model internals against the already verified manifest."""
    expected_type = manifest["model"]["type"]
    actual_type = f"{type(model).__module__}.{type(model).__qualname__}"
    if actual_type != expected_type:
        raise ModelCompatibilityError(
            f"Loaded model type does not match the manifest: {actual_type}"
        )
    if getattr(model, "feature_names", None) != manifest["feature_schema"]["names"]:
        raise ModelCompatibilityError("Loaded model feature schema does not match the manifest")
    classes = sorted(str(value) for value in getattr(model, "classes_", []))
    if classes != manifest["classes"]:
        raise ModelCompatibilityError("Loaded model classes do not match the manifest")

    architecture = manifest["model"].get("architecture", "hierarchical")
    if architecture == "flat":
        if getattr(model, "model_type", None) != manifest["model"].get("model_type"):
            raise ModelCompatibilityError("Loaded model type tag does not match the manifest")
        if getattr(model, "feature_representation", "raw") != manifest.get(
            "feature_representation", "raw"
        ):
            raise ModelCompatibilityError(
                "Loaded model feature representation does not match the manifest"
            )
        supports_inc = getattr(model, "supports_incremental_update", None)
        if not isinstance(supports_inc, bool) or supports_inc != manifest["model"].get(
            "supports_incremental_update"
        ):
            raise ModelCompatibilityError(
                "Loaded model incremental capability does not match the manifest"
            )
        return

    if getattr(model, "family_map", None) != manifest["families"]:
        raise ModelCompatibilityError("Loaded model families do not match the manifest")
    selected = manifest["selected_features"]
    if getattr(model, "stage1_features", None) != selected["stage1"]:
        raise ModelCompatibilityError("Loaded model Stage 1 features do not match the manifest")
    if getattr(model, "stage2_features", None) != selected["stage2"]:
        raise ModelCompatibilityError("Loaded model Stage 2 features do not match the manifest")
