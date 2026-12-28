import numpy as np
import scipy.stats as st

from pysatl_expert.core.distribution import (
    AbstractDistribution,
    validate_fit_data,
    validate_fit_params,
)


class LogNormalDistribution(AbstractDistribution):
    """
    Fixed-origin implementation of the Log-Normal probability distribution.

    Defined by a shape parameter (s) and scale, with loc fixed at zero.
    Support is (0, inf), matching the experiment generator used for training data.

    Mapping to SciPy: 's' maps to shape and 'scale' is exp(mean), with ``floc=0``.
    """

    def __init__(self):
        super().__init__(name="LogNormal", support=(0.0, np.inf), support_inclusive=(False, False))

    def fit(self, data: np.ndarray) -> dict:
        values = validate_fit_data(data, self.name, strictly_positive=True)
        try:
            shape, _, scale = st.lognorm.fit(values, floc=0.0)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{self.name} fitting failed: {exc}") from exc
        return validate_fit_params(
            {"s": shape, "loc": 0.0, "scale": scale},
            self.name,
            positive_keys=("s", "scale"),
        )

    def pdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        loc = params["loc"]
        return st.lognorm.pdf(data, s=params["s"], loc=loc, scale=params["scale"])

    def cdf(self, data: np.ndarray, params: dict) -> np.ndarray:
        loc = params["loc"]
        return st.lognorm.cdf(data, s=params["s"], loc=loc, scale=params["scale"])

    def prepare_criterion_input(self, data: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
        """Standardize observations for canonical Log-Normal criteria."""
        observations = self._standardize_criterion_input(
            data,
            params["loc"],
            params["scale"],
            positive_support=True,
        )
        return observations, {"s": float(params["s"]), "scale": 1.0}
