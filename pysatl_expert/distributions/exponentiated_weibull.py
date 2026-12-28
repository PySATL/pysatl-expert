import numpy as np
import scipy.stats as st

from pysatl_expert.core.distribution import (
    AbstractDistribution,
    validate_fit_data,
    validate_fit_params,
)


class ExponentiatedWeibullDistribution(AbstractDistribution):
    """Fixed-origin Exponentiated Weibull probability distribution.

    Defined by exponent (a > 0), shape (k > 0), and scale (lambda > 0),
    with loc fixed at zero. Support is (0, inf).
    """

    def __init__(self):
        super().__init__(
            name="ExponentiatedWeibull", support=(0.0, np.inf), support_inclusive=(False, False)
        )

    def fit(self, data: np.ndarray) -> dict:
        values = validate_fit_data(data, self.name, strictly_positive=True)
        reference_scale = float(np.ptp(values))
        standardized = values / reference_scale
        try:
            exponent, shape, _, scale = st.exponweib.fit(standardized, floc=0.0)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{self.name} fitting failed: {exc}") from exc
        return validate_fit_params(
            {
                "exponent": exponent,
                "shape": shape,
                "loc": 0.0,
                "scale": scale * reference_scale,
            },
            self.name,
            positive_keys=("exponent", "shape", "scale"),
        )

    def pdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        return st.exponweib.pdf(
            data,
            a=params["exponent"],
            c=params["shape"],
            loc=params["loc"],
            scale=params["scale"],
        )

    def cdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        return st.exponweib.cdf(
            data,
            a=params["exponent"],
            c=params["shape"],
            loc=params["loc"],
            scale=params["scale"],
        )

    def prepare_criterion_input(self, data: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
        """Standardize observations for canonical Exponentiated Weibull criteria."""
        observations = self._standardize_criterion_input(
            data,
            params["loc"],
            params["scale"],
            positive_support=True,
        )
        return observations, {
            "exponent": float(params["exponent"]),
            "shape": float(params["shape"]),
            "scale": 1.0,
        }
