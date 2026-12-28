from collections.abc import Sequence
from math import isfinite
from typing import Any

import numpy as np

from pysatl_expert.core.distribution import normalize_distribution_name
from pysatl_expert.criteria.catalog import CRITERIA_SPECS, RAW_CRITERIA_EXCLUSIONS


_NUMERICALLY_UNSTABLE_TRAINING_FEATURES = frozenset(RAW_CRITERIA_EXCLUSIONS)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and isfinite(float(value))
    )


class FeatureVector:
    """Encapsulates statistical evidence for ML classifiers and decision strategies.

    Aggregates continuous sample statistics and GoF test results into a fixed-length vector.

    Attributes:
        STAT_KEYS (tuple[str, ...]): Key names of descriptive sample statistics.
        CRITERIA_SCHEMA (tuple[tuple[str, str], ...]): Ordered (dist_name, test_code) pairs.
        sample_stats (dict[str, float]): Model statistics from the full descriptive snapshot.
        descriptive_stats (dict[str, float]): Full snapshot retained for presentation.
        candidates_scores (dict[str, dict[str, float]]): Map of GoF test scores per distribution.
    """

    STAT_KEYS = (
        "sample_size",
        "skew",
        "kurtosis",
        "relative_iqr",
        "entropy",
    )

    CRITERIA_SCHEMA = tuple((spec.distribution, spec.short_code) for spec in CRITERIA_SPECS)
    FEATURE_NAMES = STAT_KEYS + tuple(spec.feature_name for spec in CRITERIA_SPECS)
    NUMERICALLY_UNSTABLE_TRAINING_FEATURES = _NUMERICALLY_UNSTABLE_TRAINING_FEATURES
    EXCLUDED_TRAINING_FEATURES = _NUMERICALLY_UNSTABLE_TRAINING_FEATURES
    TRAINING_FEATURE_NAMES = FEATURE_NAMES

    def __init__(self, sample_stats: dict, candidates_scores: dict):
        """Initialize the FeatureVector with sample statistics and GoF scores.

        Args:
            sample_stats (dict): Dictionary of calculated descriptive sample statistics.
            candidates_scores (dict): Dictionary of GoF criterion scores per distribution.
        """
        self.sample_stats = {k: v for k, v in sample_stats.items() if k in self.STAT_KEYS}
        self.descriptive_stats = dict(sample_stats)
        self.candidates_scores = {
            normalize_distribution_name(k): {ck.lower(): cv for ck, cv in v.items()}
            for k, v in candidates_scores.items()
        }

    def as_flat_list(
        self,
        missing_value: float = float("nan"),
        *,
        feature_names: Sequence[str] | None = None,
    ) -> list[float]:
        """Convert aggregated values to a requested model feature schema.

        Args:
            missing_value: Fallback for missing or inapplicable values.
            feature_names: Ordered model schema. Defaults to the full FEATURE_NAMES schema.

        Returns:
            Numerical values in the requested schema order.
        """
        schema = self.FEATURE_NAMES if feature_names is None else feature_names
        values = []
        for feature_name in schema:
            if feature_name in self.STAT_KEYS:
                value = self.sample_stats.get(feature_name, missing_value)
            elif "__" in feature_name:
                distribution, criterion = feature_name.split("__", maxsplit=1)
                value = self.candidates_scores.get(
                    normalize_distribution_name(distribution), {}
                ).get(criterion.lower(), missing_value)
            else:
                value = missing_value
            values.append(float(value) if _is_finite_number(value) else float(missing_value))
        return values

    def as_dict(self) -> dict:
        """Convert feature vector data into independent nested dictionaries.

        Returns:
            dict: Map with 'stats' and 'scores' nested dictionaries.
        """
        return {
            "stats": dict(self.sample_stats),
            "scores": {family: dict(scores) for family, scores in self.candidates_scores.items()},
        }

    @classmethod
    def extract_status_codes(
        cls,
        analysis: Any,
        feature_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Encode per-feature status: 0=ok, 1=inapplicable (outside support), 2=failed."""
        schema = cls.FEATURE_NAMES if feature_names is None else feature_names
        sample_stats = getattr(analysis, "sample_stats", {}) or {}
        statistics = getattr(analysis, "statistics", {}) or {}
        failures = getattr(analysis, "failures", {}) or {}

        normalized_scores = {
            normalize_distribution_name(dist): {crit.lower(): val for crit, val in scores.items()}
            for dist, scores in statistics.items()
        }
        outside_support_dists = {
            normalize_distribution_name(key.split(":", maxsplit=1)[1])
            for key, reason in failures.items()
            if key.startswith("fit:") and reason == "sample outside distribution support"
        }

        codes = np.empty(len(schema), dtype=np.int8)
        for idx, feature_name in enumerate(schema):
            if feature_name in cls.STAT_KEYS:
                val = sample_stats.get(feature_name)
                codes[idx] = 0 if _is_finite_number(val) else 2
            elif "__" in feature_name:
                dist_key, crit_key = feature_name.split("__", maxsplit=1)
                norm_dist = normalize_distribution_name(dist_key)
                val = normalized_scores.get(norm_dist, {}).get(crit_key.lower())
                if _is_finite_number(val):
                    codes[idx] = 0
                elif norm_dist in outside_support_dists:
                    codes[idx] = 1
                else:
                    codes[idx] = 2
            else:
                codes[idx] = 2
        return codes
