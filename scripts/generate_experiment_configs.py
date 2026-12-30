"""Compatibility imports for pysatl_expert.training.generate_experiment_configs."""

from pysatl_expert.training.commands import (
    CONFIG_INDEX,
    DEFAULT_GRID_PATH,
    DEFAULT_STORAGE_CONNECTION,
)
from pysatl_expert.training.generate_experiment_configs import (
    build_generation_config,
    generate_configs,
    main,
    run_configs,
)


__all__ = [
    "DEFAULT_GRID_PATH",
    "CONFIG_INDEX",
    "DEFAULT_STORAGE_CONNECTION",
    "build_generation_config",
    "generate_configs",
    "run_configs",
    "main",
]


if __name__ == "__main__":
    main()
