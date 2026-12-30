"""Generate generation_only JSON configs for PySATL/pysatl-experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from pysatl_experiment.generation import run_generation
from pysatl_experiment.types.configuration import GenerationOnlyExperimentConfig

from pysatl_expert.training.commands import (
    CONFIG_INDEX,
    DEFAULT_STORAGE_CONNECTION,
    generate_arguments,
)


def _derive_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _validate_family_params(family: str, params: dict[str, dict[str, Any]]) -> None:
    if family == "Uniform":
        a_high = float(params["a"].get("high", params["a"].get("value")))
        b_low = float(params["b"].get("low", params["b"].get("value")))
        if a_high >= b_low:
            raise ValueError(
                f"Uniform bounds must satisfy a < b, got a_high={a_high}, b_low={b_low}"
            )
    if family == "Hyperbolic":
        alpha_low = float(params["alpha"].get("low", params["alpha"].get("value")))
        beta_low = float(params["beta"].get("low", params["beta"].get("value")))
        beta_high = float(params["beta"].get("high", params["beta"].get("value")))
        if max(abs(beta_low), abs(beta_high)) >= alpha_low:
            raise ValueError(
                "Hyperbolic bounds must guarantee |beta| < alpha, "
                f"got |beta|<={max(abs(beta_low), abs(beta_high))}, alpha>={alpha_low}"
            )


def build_generation_config(
    *,
    name: str,
    distribution: str,
    sample_sizes: list[int],
    samples_count: int,
    parameters: dict[str, dict[str, Any]],
    seed: int,
    workers: int,
    run_mode: str,
    storage_connection: str,
) -> dict[str, Any]:
    """Build a single pysatl-experiment generation_only JSON payload."""
    if Path(name).name != name:
        raise ValueError(f"Invalid experiment filename: {name}")
    params = {
        key: rule["value"] if rule["type"] == "fixed" else rule for key, rule in parameters.items()
    }
    config = GenerationOnlyExperimentConfig.model_validate(
        {
            "experiment_name": name,
            "experiment_type": "generation_only",
            "storage_connection": storage_connection,
            "run_mode": run_mode,
            "generate": {
                "sample_sizes": sample_sizes,
                "samples_count": samples_count,
                "seed": seed,
                "parallel_workers": workers,
            },
            "distribution": {
                "distribution_type": distribution,
                "distribution_params": params,
            },
        }
    )
    return config.model_dump(mode="json", exclude_unset=True)


def run_configs(paths: list[Path], *, registry_path: Path) -> None:
    """Run the selected files in order, stopping at the first failed execution."""
    for i, path in enumerate(paths, start=1):
        print(f"[{i}/{len(paths)}] {path.name}", flush=True)
        result = run_generation(path, registry_path=registry_path)
        if result.status != "succeeded":
            raise RuntimeError(f"Generation failed for {path} (execution {result.execution_id})")


def _write_ood_shift_configs(
    *,
    ood_spec: dict[str, Any],
    selected_families: list[str],
    families_filtered: bool,
    effective_count: int,
    ood_samples_count: int | None,
    seed: int,
    workers: int,
    run_mode: str,
    storage_connection: str,
    output_dir: Path,
) -> list[Path]:
    ood_sizes = list(ood_spec["sample_sizes"])
    if not ood_sizes or any(size < 10 for size in ood_sizes):
        raise ValueError("ood_shift_test sample_sizes must be non-empty and all >= 10")
    ood_count = (
        int(ood_samples_count) if ood_samples_count is not None else max(1, effective_count // 5)
    )
    if ood_count <= 0:
        raise ValueError("ood_samples_count must be positive")
    written: list[Path] = []
    for family, spec in ood_spec["families"].items():
        if families_filtered and family not in selected_families:
            continue
        _validate_family_params(family, spec["parameters"])
        distribution = str(spec["distribution"])
        ood_name = f"{distribution}_ood_shift_generation_only"
        ood_payload = build_generation_config(
            name=ood_name,
            distribution=distribution,
            sample_sizes=ood_sizes,
            samples_count=ood_count,
            parameters=spec["parameters"],
            seed=_derive_seed(seed, ood_name),
            workers=workers,
            run_mode=run_mode,
            storage_connection=storage_connection,
        )
        ood_path = output_dir / f"{ood_name}.json"
        ood_path.write_text(json.dumps(ood_payload, indent=2) + "\n", encoding="utf-8")
        written.append(ood_path)
    return written


def generate_configs(
    *,
    grid_path: Path,
    output_dir: Path,
    storage_connection: str = DEFAULT_STORAGE_CONNECTION,
    samples_count: int | None = None,
    sample_sizes: list[int] | None = None,
    workers: int = 1,
    families: list[str] | None = None,
    run_mode: str = "reuse",
    seed: int = 20260912,
    uniform_unit_fraction: float | None = None,
    include_shift_test: bool = False,
    ood_samples_count: int | None = None,
) -> list[Path]:
    """Generate JSON config files for pysatl-experiment and return written paths."""
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    family_specs: dict[str, dict[str, Any]] = grid["families"]

    selected_families = list(family_specs.keys()) if families is None else families
    if not selected_families or len(set(selected_families)) != len(selected_families):
        raise ValueError("Expected a non-empty list of unique families")
    unknown = sorted(set(selected_families) - set(family_specs))
    if unknown:
        raise ValueError(f"Unknown families requested: {', '.join(unknown)}")

    effective_sizes = (
        list(sample_sizes) if sample_sizes is not None else list(grid["default_sample_sizes"])
    )
    effective_count = (
        int(samples_count) if samples_count is not None else int(grid["default_samples_count"])
    )
    unit_fraction = (
        float(uniform_unit_fraction)
        if uniform_unit_fraction is not None
        else float(grid.get("uniform_unit_fraction", 0.2))
    )

    if effective_count <= 0:
        raise ValueError("samples_count must be positive")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if not effective_sizes or any(size < 10 for size in effective_sizes):
        raise ValueError("sample_sizes must be non-empty and all >= 10")
    if not (0.0 <= unit_fraction < 1.0):
        raise ValueError("uniform_unit_fraction must be in [0.0, 1.0)")

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for family in selected_families:
        spec = family_specs[family]
        distribution = str(spec["distribution"])
        params = spec["parameters"]
        _validate_family_params(family, params)

        unit_count = (
            min(effective_count - 1, int(round(effective_count * unit_fraction)))
            if family == "Uniform"
            and "unit_subrun" in spec
            and unit_fraction > 0.0
            and effective_count > 1
            else 0
        )
        main_count = effective_count - unit_count

        main_name = f"{distribution}_generation_only"
        main_payload = build_generation_config(
            name=main_name,
            distribution=distribution,
            sample_sizes=effective_sizes,
            samples_count=main_count,
            parameters=params,
            seed=_derive_seed(seed, main_name),
            workers=workers,
            run_mode=run_mode,
            storage_connection=storage_connection,
        )
        main_path = output_dir / f"{main_name}.json"
        main_path.write_text(json.dumps(main_payload, indent=2) + "\n", encoding="utf-8")
        written.append(main_path)

        if unit_count > 0:
            unit_name = f"{distribution}_unit_generation_only"
            unit_params = spec["unit_subrun"]
            _validate_family_params(family, unit_params)
            unit_payload = build_generation_config(
                name=unit_name,
                distribution=distribution,
                sample_sizes=effective_sizes,
                samples_count=unit_count,
                parameters=unit_params,
                seed=_derive_seed(seed, unit_name),
                workers=workers,
                run_mode=run_mode,
                storage_connection=storage_connection,
            )
            unit_path = output_dir / f"{unit_name}.json"
            unit_path.write_text(json.dumps(unit_payload, indent=2) + "\n", encoding="utf-8")
            written.append(unit_path)

    if include_shift_test and "ood_shift_test" in grid:
        written.extend(
            _write_ood_shift_configs(
                ood_spec=grid["ood_shift_test"],
                selected_families=selected_families,
                families_filtered=families is not None,
                effective_count=effective_count,
                ood_samples_count=ood_samples_count,
                seed=seed,
                workers=workers,
                run_mode=run_mode,
                storage_connection=storage_connection,
                output_dir=output_dir,
            )
        )

    # A smaller rerun may leave older JSON files in this directory.
    index = output_dir / CONFIG_INDEX
    temp = index.with_suffix(".tmp")
    temp.write_text("".join(f"{p.name}\n" for p in written), encoding="utf-8")
    temp.replace(index)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    generate_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    run(build_parser().parse_args(argv))


def run(args: argparse.Namespace) -> None:
    written = generate_configs(
        grid_path=args.grid_config,
        output_dir=args.output_dir,
        storage_connection=args.storage_connection,
        samples_count=args.samples_count,
        sample_sizes=args.sample_sizes,
        workers=args.workers,
        families=args.families,
        run_mode=args.run_mode,
        seed=args.seed,
        uniform_unit_fraction=args.uniform_unit_fraction,
        include_shift_test=args.include_shift_test,
        ood_samples_count=args.ood_samples_count,
    )
    print(f"Generated {len(written)} config files in {args.output_dir}")
    if args.run:
        run_configs(written, registry_path=args.registry or args.output_dir / "registry.sqlite")


if __name__ == "__main__":
    main()
