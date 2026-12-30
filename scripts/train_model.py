"""Compatibility imports for pysatl_expert.training.train_model."""

from pysatl_expert.training.train_model import (
    build_parser,
    evaluate_hierarchical_stages,
    main,
    save_training_artifacts,
)


__all__ = ["build_parser", "evaluate_hierarchical_stages", "save_training_artifacts", "main"]


if __name__ == "__main__":
    main()
