from collections import Counter

import pytest

from pysatl_expert.criteria.catalog import (
    CRITERIA_SPEC_BY_KEY,
    CRITERIA_SPECS,
    DISTRIBUTIONS,
    UNIVERSAL_COMPLETE_CANONICAL_CODES,
    select_criteria_features,
)


def test_taxonomy_partitions_active_catalog_exhaustively():
    edf = set(select_criteria_features("universal_edf"))
    freq = set(select_criteria_features("universal_frequency"))
    specialized = set(select_criteria_features("specialized"))
    universal = set(select_criteria_features("universal"))
    all_features = set(select_criteria_features("all"))

    assert edf.isdisjoint(freq)
    assert edf.isdisjoint(specialized)
    assert freq.isdisjoint(specialized)
    assert universal == edf | freq
    assert all_features == universal | specialized
    assert len(all_features) == len(CRITERIA_SPECS)


def test_universal_complete_is_symmetric_across_all_14_distributions():
    complete = select_criteria_features("universal_complete")
    expected_codes = {
        "ad",
        "cvm",
        "ks",
        "kuiper",
        "watson",
        "chi2_neyman",
        "cressie_read",
        "freeman_tukey",
        "modified_log_likelihood",
    }
    assert UNIVERSAL_COMPLETE_CANONICAL_CODES == expected_codes

    per_distribution = Counter(name.split("__", maxsplit=1)[0] for name in complete)
    assert set(per_distribution) == set(DISTRIBUTIONS)
    assert all(count == len(expected_codes) for count in per_distribution.values())


def test_aliases_and_family_specific_edf_tests_are_classified_correctly():
    assert CRITERIA_SPEC_BY_KEY[("hyperbolic", "kui")].canonical_code == "kuiper"
    assert CRITERIA_SPEC_BY_KEY[("inversegamma", "kui_invgamma")].canonical_code == "kuiper"
    assert CRITERIA_SPEC_BY_KEY[("exponential", "w")].canonical_code == "watson"
    assert CRITERIA_SPEC_BY_KEY[("laplace", "wat")].canonical_code == "watson"
    assert CRITERIA_SPEC_BY_KEY[("gamma", "ls")].canonical_code == "liao_shimokawa"
    assert CRITERIA_SPEC_BY_KEY[("inversegamma", "zaa")].canonical_code == "zhang_za"

    assert CRITERIA_SPEC_BY_KEY[("beta", "raschke")].category == "specialized"
    assert CRITERIA_SPEC_BY_KEY[("normal", "lillie")].category == "specialized"
    assert CRITERIA_SPEC_BY_KEY[("exponential", "lillie")].category == "specialized"


def test_select_criteria_features_rejects_unknown_subset():
    with pytest.raises(ValueError, match="Unsupported criteria subset"):
        select_criteria_features("nonexistent")
