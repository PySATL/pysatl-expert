from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import numpy as np


VALID_TABULAR_MODEL_TYPES = frozenset({"flat_rf", "hgb", "catboost", "sgd_logloss", "mlp"})
INCREMENTAL_TABULAR_MODEL_TYPES = frozenset({"hgb", "catboost", "sgd_logloss", "mlp"})
VALID_FEATURE_REPRESENTATIONS = frozenset({"raw", "empirical_cdf", "robust_scaled_mask"})


def _validate_estimator_classes(estimator: Any, classes_: np.ndarray) -> None:
    est_classes = getattr(estimator, "classes_", None)
    if est_classes is None:
        return
    est_array = np.asarray(est_classes)
    if est_array.ndim != 1 or len(est_array) != len(classes_):
        raise ValueError("estimator.classes_ length must match TabularExpertModel classes_")
    if np.issubdtype(est_array.dtype, np.integer):
        if est_array.tolist() != list(range(len(classes_))):
            raise ValueError(
                "Integer estimator.classes_ must equal range(len(classes_)) in exact order"
            )
    else:
        est_labels = [str(label) for label in est_array.tolist()]
        if est_labels != classes_.tolist():
            raise ValueError(
                "TabularExpertModel classes_ order must match estimator.classes_ order"
            )


def apply_temperature_scaling(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to calibrated class probabilities."""
    probs = np.asarray(proba, dtype=np.float64)
    if probs.shape[0] == 0 or temperature == 1.0:
        return probs
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return np.asarray(exp_logits / np.sum(exp_logits, axis=1, keepdims=True), dtype=np.float64)


class TabularExpertModel:
    """Unified flat classifier wrapper for tabular models and incremental updates."""

    def __init__(
        self,
        model_type: str,
        estimator: Any,
        feature_names: Sequence[str],
        classes_: Sequence[str] | np.ndarray,
        *,
        feature_representation: str = "raw",
        preprocessor: Any | None = None,
        temperature: float = 1.0,
        supports_incremental_update: bool | None = None,
    ) -> None:
        if model_type not in VALID_TABULAR_MODEL_TYPES:
            raise ValueError(f"Unsupported tabular model_type: {model_type!r}")
        if feature_representation not in VALID_FEATURE_REPRESENTATIONS:
            raise ValueError(f"Unsupported feature_representation: {feature_representation!r}")
        if temperature <= 0.0 or not np.isfinite(temperature):
            raise ValueError("temperature must be a positive finite scalar")

        self.model_type = model_type
        self.estimator = estimator
        self.feature_names = list(feature_names)
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("TabularExpertModel feature_names must be non-empty and unique")
        self.classes_ = np.asarray([str(label) for label in classes_], dtype=str)
        if self.classes_.ndim != 1 or len(self.classes_) < 2:
            raise ValueError("TabularExpertModel requires at least two target classes")
        if len(set(self.classes_.tolist())) != len(self.classes_):
            raise ValueError("TabularExpertModel classes_ must be unique")
        _validate_estimator_classes(self.estimator, self.classes_)

        self.feature_representation = feature_representation
        self.preprocessor = preprocessor
        self._preprocessor_accepts_status_codes = (
            preprocessor is not None
            and "status_codes" in inspect.signature(preprocessor.transform).parameters
        )
        self.temperature = float(temperature)
        self.supports_incremental_update = (
            model_type in INCREMENTAL_TABULAR_MODEL_TYPES
            if supports_incremental_update is None
            else bool(supports_incremental_update)
        )

    @property
    def required_features(self) -> frozenset[str]:
        """Return the exact set of raw features consumed by the model."""
        return frozenset(self.feature_names)

    def _transform_inputs(
        self,
        X: np.ndarray,
        *,
        status_codes: np.ndarray | None = None,
    ) -> np.ndarray:
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected 2D feature matrix with {len(self.feature_names)} columns, "
                f"got shape {features.shape}"
            )
        if self.preprocessor is not None:
            if self._preprocessor_accepts_status_codes:
                features = self.preprocessor.transform(features, status_codes=status_codes)
            else:
                features = self.preprocessor.transform(features)
            features = np.asarray(features, dtype=np.float64)
        return features

    def predict_proba(
        self,
        X: np.ndarray,
        *,
        status_codes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict calibrated class probabilities for raw feature matrix X."""
        features = self._transform_inputs(X, status_codes=status_codes)
        if features.shape[0] == 0:
            return np.empty((0, len(self.classes_)), dtype=np.float64)
        proba = np.asarray(self.estimator.predict_proba(features), dtype=np.float64)
        if not np.all(np.isfinite(proba)):
            raise ValueError("Estimator returned non-finite class probabilities")
        return apply_temperature_scaling(proba, self.temperature)

    def _encode_targets(self, y: np.ndarray, classes: np.ndarray | None) -> np.ndarray:
        known = set(self.classes_.tolist())
        y_str = np.asarray([str(label) for label in y], dtype=str)
        unknown = set(y_str.tolist()) - known
        if classes is not None:
            unknown.update({str(label) for label in classes} - known)
        if unknown:
            raise ValueError(
                "Class-incremental updates are not supported by fixed-schema tabular models"
            )

        est_classes = getattr(self.estimator, "classes_", None)
        if est_classes is not None and np.issubdtype(np.asarray(est_classes).dtype, np.integer):
            class_to_idx = {label: idx for idx, label in enumerate(self.classes_.tolist())}
            return np.asarray([class_to_idx[label] for label in y_str], dtype=np.int64)
        return y_str

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        classes: np.ndarray | None = None,
        *,
        status_codes: np.ndarray | None = None,
        extra_iters: int = 20,
    ) -> TabularExpertModel:
        """Incrementally update the underlying estimator on known classes."""
        if not self.supports_incremental_update:
            raise NotImplementedError(
                f"Model type {self.model_type!r} does not support incremental updates"
            )
        if extra_iters < 1:
            raise ValueError("extra_iters must be positive")

        y_encoded = self._encode_targets(y, classes)
        X_t = self._transform_inputs(X, status_codes=status_codes)

        if self.model_type in {"sgd_logloss", "mlp"}:
            fit_classes = (
                np.arange(len(self.classes_), dtype=np.int64)
                if np.issubdtype(y_encoded.dtype, np.integer)
                else self.classes_
            )
            self.estimator.partial_fit(X_t, y_encoded, classes=fit_classes)
        elif self.model_type == "hgb":
            if not getattr(self.estimator, "warm_start", False):
                raise ValueError(
                    "HistGradientBoostingClassifier requires warm_start=True "
                    "for incremental updates"
                )
            expected_targets = (
                set(range(len(self.classes_)))
                if np.issubdtype(y_encoded.dtype, np.integer)
                else set(self.classes_.tolist())
            )
            if set(y_encoded.tolist()) != expected_targets:
                raise ValueError(
                    "HistGradientBoostingClassifier incremental updates require all known classes"
                )
            previous_max_iter = self.estimator.max_iter
            self.estimator.max_iter = previous_max_iter + extra_iters
            try:
                self.estimator.fit(X_t, y_encoded)
            except Exception:
                self.estimator.max_iter = previous_max_iter
                raise
        elif self.model_type == "catboost":
            self.estimator.fit(X_t, y_encoded, init_model=self.estimator)
        return self
