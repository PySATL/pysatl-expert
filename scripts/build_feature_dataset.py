"""Compatibility imports for pysatl_expert.training.build_feature_dataset."""

from pysatl_expert.training.build_feature_dataset import (
    DISTRIBUTION_TO_TARGET,
    SampleRecord,
    _featurize_record,
    build_feature_dataset,
    main,
)


__all__ = [
    "DISTRIBUTION_TO_TARGET",
    "SampleRecord",
    "_featurize_record",
    "build_feature_dataset",
    "main",
]


if __name__ == "__main__":
    main()
