"""Compatibility imports for pysatl_expert.training.select_features."""

from pysatl_expert.training.select_features import (
    build_missingness_audit,
    build_parser,
    build_selection_document,
    main,
    validate_run_config,
    validate_selection_document,
)


__all__ = [
    "build_parser",
    "build_missingness_audit",
    "build_selection_document",
    "validate_run_config",
    "validate_selection_document",
    "main",
]


if __name__ == "__main__":
    main()
