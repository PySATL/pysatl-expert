from abc import ABC, abstractmethod

import numpy as np


OUTSIDE_SUPPORT_REASON = "sample outside distribution support"


def normalize_distribution_name(name: str) -> str:
    """Normalize expert distribution names to catalog keys."""
    return name.lower().replace("_", "")


def validate_fit_data(
    data: np.ndarray,
    distribution_name: str,
    *,
    strictly_positive: bool = False,
    require_non_constant: bool = True,
) -> np.ndarray:
    """Validate sample observations before MLE parameter estimation."""
    values = np.asarray(data, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"{distribution_name} fitting requires a non-empty finite sample")
    if strictly_positive and np.any(values <= 0.0):
        raise ValueError(f"{distribution_name} fitting requires strictly positive observations")
    if require_non_constant:
        with np.errstate(over="ignore"):
            span = float(np.ptp(values))
        if not np.isfinite(span) or span <= 0.0:
            raise ValueError(f"{distribution_name} fitting requires a non-constant finite sample")
    return values


def validate_fit_params(
    params: dict[str, float],
    distribution_name: str,
    *,
    positive_keys: tuple[str, ...] = (),
) -> dict[str, float]:
    """Validate and normalize fitted parameters to finite Python floats."""
    normalized: dict[str, float] = {}
    for key, raw_value in params.items():
        value = float(raw_value)
        if not np.isfinite(value):
            raise ValueError(
                f"{distribution_name} fitting produced non-finite parameter {key}={value}"
            )
        if key in positive_keys and value <= 0.0:
            raise ValueError(
                f"{distribution_name} fitting produced non-positive parameter {key}={value}"
            )
        normalized[key] = value
    return normalized


class AbstractDistribution(ABC):
    """Base interface for statistical probability distributions within the expert system.

    Standardizes parameter estimation and probability calculations across candidate models.

    Attributes:
        name (str): Unique identifier of the distribution.
        support (tuple[float, float]): Theoretical domain (min, max) used for pre-validation.
        support_inclusive (tuple[bool, bool]): Whether lower and upper bounds are inclusive.
    """

    def __init__(
        self,
        name: str,
        support: tuple[float, float],
        *,
        support_inclusive: tuple[bool, bool] = (True, True),
    ):
        """Initialize the distribution with identity and theoretical domain bounds.

        Args:
            name (str): Unique identifier name of the distribution.
            support (tuple[float, float]): Theoretical domain tuple (min, max).
            support_inclusive (tuple[bool, bool]): Inclusivity flags for (min, max) bounds.
        """
        self._name = name
        self._support = support
        self._support_inclusive = support_inclusive

    @property
    def name(self) -> str:
        """Get the name identifier of the distribution."""
        return self._name

    @property
    def support(self) -> tuple[float, float]:
        """Get the theoretical domain (support) tuple used for pre-validation."""
        return self._support

    @property
    def support_inclusive(self) -> tuple[bool, bool]:
        """Get inclusivity flags for lower and upper support bounds."""
        return self._support_inclusive

    @abstractmethod
    def fit(self, data: np.ndarray) -> dict:
        """Estimate distribution parameters via Maximum Likelihood Estimation (MLE).

        Args:
            data (np.ndarray): 1D array of sample observations.

        Returns:
            dict[str, float]: Map of estimated parameter names to float values.
        """
        pass

    @abstractmethod
    def pdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        """Evaluate the Probability Density Function (PDF) for sample points.

        Args:
            data (np.ndarray): Array of values at which to evaluate the PDF.
            params (dict): Estimated parameter dictionary returned by fit().

        Returns:
            np.ndarray: Computed PDF density values.
        """
        pass

    @abstractmethod
    def cdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        """Evaluate the Cumulative Distribution Function (CDF) for sample points.

        Args:
            data (np.ndarray): Array of values at which to evaluate the CDF.
            params (dict): Estimated parameter dictionary returned by fit().

        Returns:
            np.ndarray: Computed CDF probability values.
        """
        pass

    @abstractmethod
    def prepare_criterion_input(self, data: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
        """Prepare observations and parameters for a criterion engine."""
        pass

    def _standardize_criterion_input(
        self,
        data: np.ndarray,
        loc: float,
        scale: float,
        *,
        positive_support: bool = False,
    ) -> np.ndarray:
        """Transform observations to canonical location-scale coordinates."""
        scale = float(scale)
        distribution_name = normalize_distribution_name(self.name)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"Scale must be finite and positive for {distribution_name}, got {scale}"
            )

        standardized = (np.asarray(data, dtype=float) - float(loc)) / scale
        if not positive_support:
            return standardized

        tolerance = np.finfo(float).eps * max(1.0, float(np.max(np.abs(standardized)))) * 16
        minimum = float(np.min(standardized))
        if minimum < -tolerance:
            raise ValueError(
                f"Estimated loc={float(loc)} exceeds the sample minimum for " f"{distribution_name}"
            )
        return np.maximum(standardized, np.nextafter(0.0, 1.0))
