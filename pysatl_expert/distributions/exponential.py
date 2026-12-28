import numpy as np
import scipy.stats as st

from pysatl_expert.core.distribution import (
    AbstractDistribution,
    validate_fit_data,
    validate_fit_params,
)


class ExponentialDistribution(AbstractDistribution):
    """
    Fixed-origin implementation of the Exponential probability distribution.

    Characterized by rate parameter (λ = 1/scale) with loc fixed at zero.
    Support is (0, inf), matching the experiment generator used for training data.

    Mapping to SciPy: 'scale = 1/lambda', with ``floc=0``.
    """

    def __init__(self):
        """
        Initialize the distribution with fixed-origin support (0, inf).
        """
        super().__init__(
            name="Exponential", support=(0.0, np.inf), support_inclusive=(False, False)
        )

    def fit(self, data: np.ndarray) -> dict:
        """
        Estimate rate parameter (λ) via MLE with location fixed at zero.
        """
        values = validate_fit_data(
            data, self.name, strictly_positive=True, require_non_constant=False
        )
        try:
            _, scale = st.expon.fit(values, floc=0.0)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{self.name} fitting failed: {exc}") from exc
        with np.errstate(over="ignore", divide="ignore"):
            rate = float(np.float64(1.0) / np.float64(scale))
        return validate_fit_params(
            {"loc": 0.0, "scale": scale, "lambda": rate},
            self.name,
            positive_keys=("scale", "lambda"),
        )

    def pdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        """
        Evaluates the probability density function (PDF).
        """
        loc = params["loc"]
        scale = params["scale"]
        return st.expon.pdf(data, loc=loc, scale=scale)

    def cdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        """
        Evaluates the cumulative distribution function (CDF) for GoF assessment.
        """
        loc = params["loc"]
        scale = params["scale"]
        return st.expon.cdf(data, loc=loc, scale=scale)

    def prepare_criterion_input(self, data: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
        """Standardize observations for canonical Exponential criteria."""
        observations = self._standardize_criterion_input(
            data,
            params["loc"],
            params["scale"],
            positive_support=True,
        )
        return observations, {"lam": 1.0}
