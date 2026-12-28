import inspect
import logging
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from joblib import load as load_model

from pysatl_expert.models.feature_vector import FeatureVector
from pysatl_expert.models.hierarchical_model import HierarchicalExpertModel
from pysatl_expert.models.model_manifest import validate_loaded_model, verify_model_manifest


logger = logging.getLogger(__name__)


class MLStrategy:
    """Classify GoF feature vectors using a pre-trained ML model bundle."""

    required_statistics: Sequence[str] = ()

    def __init__(self, model_path: str | Path):
        """Load a trusted model and validate its feature schema."""
        p_model = Path(model_path)
        manifest = verify_model_manifest(p_model)
        model_info = manifest["model"]
        artifact_identity = {
            "sha256": model_info["sha256"],
            "identifier": model_info["filename"],
            "architecture": model_info.get("architecture", "hierarchical"),
            "model_type": model_info.get("model_type", "hierarchical_rf"),
            "feature_representation": manifest.get("feature_representation", "raw"),
            "supports_incremental_update": bool(
                model_info.get("supports_incremental_update", False)
            ),
            "feature_schema": {
                "sha256": manifest["feature_schema"]["sha256"],
                "names": list(manifest["feature_schema"]["names"]),
            },
        }
        feature_names = list(manifest["feature_schema"]["names"])

        try:
            model = load_model(p_model)
            validate_loaded_model(model, manifest)
            logger.info("Loaded ML model from %s", model_path)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            raise

        self._initialize_state(
            model=model,
            feature_names=feature_names,
            class_names=model.classes_.tolist(),
            artifact_identity=artifact_identity,
        )
        logger.info("Model classes: %s", self._class_names)

    def _initialize_state(
        self,
        model: Any,
        feature_names: Sequence[str],
        class_names: Sequence[str],
        artifact_identity: dict[str, Any],
    ) -> None:
        self.model = model
        self._feature_names = list(feature_names)
        self._class_names = [str(label) for label in class_names]
        self._artifact_identity = deepcopy(artifact_identity)
        predict_proba = getattr(model, "predict_proba", None)
        self._accepts_status_codes = (
            predict_proba is not None
            and "status_codes" in inspect.signature(predict_proba).parameters
        )

    @classmethod
    def from_model(
        cls,
        model: Any,
        feature_names: Sequence[str],
        class_names: Sequence[str] | None = None,
        *,
        artifact_identity: dict[str, Any] | None = None,
    ) -> "MLStrategy":
        """Build an MLStrategy directly from an in-memory model and feature schema."""
        instance = cls.__new__(cls)
        if class_names is None:
            raw_classes = getattr(model, "classes_", ())
            resolved_classes = np.asarray(raw_classes).tolist()
        else:
            resolved_classes = list(class_names)
        instance._initialize_state(
            model=model,
            feature_names=feature_names,
            class_names=resolved_classes,
            artifact_identity=artifact_identity or {},
        )
        return instance

    @property
    def feature_names(self) -> list[str]:
        """Return the exact ordered schema stored with the loaded model."""
        return list(self._feature_names)

    @property
    def required_features(self) -> frozenset[str]:
        """Return the full-schema columns actually consumed by the loaded model."""
        declared = getattr(self.model, "required_features", None)
        if declared is None:
            return frozenset(self.feature_names)

        selected = set(declared)
        unknown = selected.difference(self.feature_names)
        if unknown:
            raise ValueError(
                "Model selects features outside its bundled schema: " + ", ".join(sorted(unknown))
            )
        return frozenset(selected)

    def predict(self, sample: np.ndarray, analysis) -> dict:
        """Return the canonical label and class scores for a catalog analysis."""
        statistics = analysis.statistics
        if not statistics:
            raise ValueError("Catalog analysis has no statistic results for RF input")
        vector = FeatureVector(analysis.sample_stats, statistics)
        row = np.asarray(
            vector.as_flat_list(feature_names=self.feature_names), dtype=np.float64
        ).reshape(1, -1)
        if isinstance(self.model, HierarchicalExpertModel):
            probability_matrix, evidence_rows = self.model._forward_with_evidence(row)
            probabilities = probability_matrix[0]
            evidence = evidence_rows[0] if evidence_rows else {}
        else:
            if self._accepts_status_codes:
                status_codes = FeatureVector.extract_status_codes(
                    analysis, self.feature_names
                ).reshape(1, -1)
                probabilities = self.model.predict_proba(row, status_codes=status_codes)[0]
            else:
                probabilities = self.model.predict_proba(row)[0]
            evidence = {}
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Model returned non-finite class probabilities")
        scores = {
            name: float(probability)
            for name, probability in zip(self._class_names, probabilities, strict=True)
        }
        winner = self._class_names[int(np.argmax(probabilities))]
        return {
            "label": winner,
            "scores": scores,
            "evidence": evidence,
            "artifact": deepcopy(self._artifact_identity),
        }
