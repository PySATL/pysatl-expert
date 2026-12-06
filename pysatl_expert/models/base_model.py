from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ExpertClassifier(Protocol):
    """Common classifier contract for hierarchical and flat tabular expert models."""

    classes_: np.ndarray
    feature_names: list[str] | None
    supports_incremental_update: bool

    @property
    def required_features(self) -> frozenset[str]:
        """Return the subset of input features required by the model."""
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for input feature matrix X."""
        ...

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        classes: np.ndarray | None = None,
    ) -> ExpertClassifier:
        """Incrementally update the model on a new labeled batch."""
        ...
