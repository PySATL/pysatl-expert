"""Feature representation preprocessors for tabular distribution classifiers."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np


def _validate_feature_matrix(
    X: np.ndarray,
    *,
    expected_features: int | None = None,
    require_non_empty_rows: bool = False,
) -> np.ndarray:
    features = np.asarray(X, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty feature matrix, got shape {features.shape}")
    if require_non_empty_rows and features.shape[0] == 0:
        raise ValueError("Cannot fit preprocessor on an empty feature matrix")
    if expected_features is not None and features.shape[1] != expected_features:
        raise ValueError(
            f"Expected feature matrix with {expected_features} columns, got {features.shape[1]}"
        )
    return features


def _validate_status_codes(
    status_codes: np.ndarray | None,
    expected_shape: tuple[int, int],
) -> np.ndarray | None:
    if status_codes is None:
        return None
    codes = np.asarray(status_codes, dtype=np.int8)
    if codes.shape != expected_shape:
        raise ValueError(
            f"status_codes shape {codes.shape} does not match feature matrix shape {expected_shape}"
        )
    return codes


def _valid_observation_mask(features: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
    mask = np.isfinite(features)
    if codes is not None:
        mask &= codes == 0
    return mask


class RawFeaturePreprocessor:
    """Pass raw GoF features through, sanitizing infinities and optionally imputing medians."""

    def __init__(self, *, impute_missing: bool = False) -> None:
        self.impute_missing = bool(impute_missing)
        self.n_features_in_: int | None = None
        self.medians_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        status_codes: np.ndarray | None = None,
    ) -> RawFeaturePreprocessor:
        features = _validate_feature_matrix(X, require_non_empty_rows=True)
        codes = _validate_status_codes(status_codes, features.shape)
        valid = _valid_observation_mask(features, codes)

        n_features = features.shape[1]
        medians = np.zeros(n_features, dtype=np.float64)
        for col_idx in range(n_features):
            col_values = features[valid[:, col_idx], col_idx]
            if col_values.size > 0:
                medians[col_idx] = float(np.median(col_values))

        self.n_features_in_ = n_features
        self.medians_ = medians
        return self

    def transform(
        self,
        X: np.ndarray,
        status_codes: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.n_features_in_ is None or self.medians_ is None:
            raise RuntimeError("RawFeaturePreprocessor must be fitted before transform")
        features = _validate_feature_matrix(X, expected_features=self.n_features_in_)
        codes = _validate_status_codes(status_codes, features.shape)
        valid = _valid_observation_mask(features, codes)

        result = features.copy()
        if self.impute_missing:
            missing = ~valid
            if np.any(missing):
                _, col_indices = np.where(missing)
                result[missing] = self.medians_[col_indices]
        else:
            result[~valid] = np.nan
        return result


class EmpiricalCDFPreprocessor:
    """Map each feature to its train-fitted empirical CDF in [0, 1] via quantile interpolation."""

    def __init__(self, *, n_quantiles: int = 1001, impute_missing: bool = False) -> None:
        if n_quantiles < 2:
            raise ValueError("n_quantiles must be at least 2")
        self.n_quantiles = int(n_quantiles)
        self.impute_missing = bool(impute_missing)
        self.n_features_in_: int | None = None
        self.probs_: np.ndarray | None = None
        self.quantiles_: np.ndarray | None = None
        self.has_values_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        status_codes: np.ndarray | None = None,
    ) -> EmpiricalCDFPreprocessor:
        features = _validate_feature_matrix(X, require_non_empty_rows=True)
        codes = _validate_status_codes(status_codes, features.shape)
        valid = _valid_observation_mask(features, codes)

        n_features = features.shape[1]
        probs = np.linspace(0.0, 1.0, self.n_quantiles, dtype=np.float64)
        quantiles = np.zeros((n_features, self.n_quantiles), dtype=np.float64)
        has_values = np.zeros(n_features, dtype=bool)

        for col_idx in range(n_features):
            col_values = features[valid[:, col_idx], col_idx]
            if col_values.size > 0:
                quantiles[col_idx] = np.quantile(col_values, probs).astype(np.float64)
                has_values[col_idx] = True

        self.n_features_in_ = n_features
        self.probs_ = probs
        self.quantiles_ = quantiles
        self.has_values_ = has_values
        return self

    def transform(
        self,
        X: np.ndarray,
        status_codes: np.ndarray | None = None,
    ) -> np.ndarray:
        if (
            self.n_features_in_ is None
            or self.probs_ is None
            or self.quantiles_ is None
            or self.has_values_ is None
        ):
            raise RuntimeError("EmpiricalCDFPreprocessor must be fitted before transform")
        features = _validate_feature_matrix(X, expected_features=self.n_features_in_)
        codes = _validate_status_codes(status_codes, features.shape)
        valid = _valid_observation_mask(features, codes)

        fill_value = 0.5 if self.impute_missing else np.nan
        result = np.full(features.shape, fill_value, dtype=np.float64)
        probs = self.probs_.astype(np.float64, copy=False)

        for col_idx in range(self.n_features_in_):
            if not self.has_values_[col_idx]:
                continue
            col_valid = valid[:, col_idx]
            if not np.any(col_valid):
                continue
            values = features[col_valid, col_idx]
            q = self.quantiles_[col_idx].astype(np.float64, copy=False)
            upper = np.interp(values, q, probs, left=0.0, right=1.0)
            lower = 1.0 - np.interp(-values, -q[::-1], probs, left=0.0, right=1.0)
            result[col_valid, col_idx] = 0.5 * (lower + upper)
        return result


class RobustScaledMaskPreprocessor:
    """Robustly scale features with train median/IQR (+ arcsinh) and append status masks."""

    _EPS: float = 1e-12

    def __init__(self) -> None:
        self.n_features_in_: int | None = None
        self.medians_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        status_codes: np.ndarray | None = None,
    ) -> RobustScaledMaskPreprocessor:
        features = _validate_feature_matrix(X, require_non_empty_rows=True)
        codes = _validate_status_codes(status_codes, features.shape)
        valid = _valid_observation_mask(features, codes)

        n_features = features.shape[1]
        medians = np.zeros(n_features, dtype=np.float64)
        scales = np.ones(n_features, dtype=np.float64)

        for col_idx in range(n_features):
            col_values = features[valid[:, col_idx], col_idx]
            if col_values.size == 0:
                continue
            medians[col_idx] = float(np.median(col_values))
            q25, q75 = np.percentile(col_values, [25.0, 75.0])
            iqr = float(q75 - q25)
            if iqr > self._EPS:
                scales[col_idx] = iqr
            else:
                std = float(np.std(col_values))
                scales[col_idx] = std if std > self._EPS else 1.0

        self.n_features_in_ = n_features
        self.medians_ = medians
        self.scales_ = scales
        return self

    def transform(
        self,
        X: np.ndarray,
        status_codes: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.n_features_in_ is None or self.medians_ is None or self.scales_ is None:
            raise RuntimeError("RobustScaledMaskPreprocessor must be fitted before transform")
        features = _validate_feature_matrix(X, expected_features=self.n_features_in_)
        codes = _validate_status_codes(status_codes, features.shape)
        valid = _valid_observation_mask(features, codes)

        scaled = np.zeros(features.shape, dtype=np.float64)
        if np.any(valid):
            safe_values = np.where(valid, features, self.medians_)
            with np.errstate(over="ignore", invalid="ignore"):
                transformed = np.arcsinh((safe_values - self.medians_) / self.scales_)
            overflow = valid & ~np.isfinite(transformed)
            if np.any(overflow):
                sign = np.where(safe_values >= self.medians_, 1.0, -1.0)
                abs_half = np.where(overflow, np.abs(0.5 * safe_values - 0.5 * self.medians_), 1.0)
                scales_safe = np.where(overflow, self.scales_, 1.0)
                asymptotic = sign * (np.log(abs_half) - np.log(scales_safe) + np.log(4.0))
                transformed = np.where(overflow, asymptotic, transformed)
            scaled = np.where(valid, transformed, 0.0)

        if codes is not None:
            is_inapplicable = (codes == 1).astype(np.float64)
            is_failed = ((codes == 2) | (~np.isfinite(features) & (codes != 1))).astype(np.float64)
        else:
            is_inapplicable = np.zeros(features.shape, dtype=np.float64)
            is_failed = (~np.isfinite(features)).astype(np.float64)

        return np.concatenate([scaled, is_inapplicable, is_failed], axis=1)


FeaturePreprocessor: TypeAlias = (
    RawFeaturePreprocessor | EmpiricalCDFPreprocessor | RobustScaledMaskPreprocessor
)


def build_feature_preprocessor(
    representation: str,
    *,
    impute_missing: bool = False,
) -> FeaturePreprocessor:
    """Create an unfitted feature preprocessor matching a named representation."""
    if representation == "raw":
        return RawFeaturePreprocessor(impute_missing=impute_missing)
    if representation == "empirical_cdf":
        return EmpiricalCDFPreprocessor(impute_missing=impute_missing)
    if representation == "robust_scaled_mask":
        return RobustScaledMaskPreprocessor()
    raise ValueError(f"Unsupported feature_representation: {representation!r}")
