# PySATL Expert

[Contributor quick start and dependency profiles](CONTRIBUTING.md)

PySATL Expert analyzes one finite numeric sample. Its general API fits explicitly chosen distributions, calculates explicitly chosen raw statistics, and stores results and failures in an `AnalysisResult`. Ready recommendation methods are built on top of that analysis.

## Analyze a sample

This model-free example uses fixed values. It performs no model training, resampling, or Monte Carlo calibration:

```python
from pysatl_expert.app import analyze_sample

result = analyze_sample(
    [0.1, 0.4, 0.8, 1.2, 1.5],
    distributions=["Normal"],
    statistics=["normal__ks"],
)
print(result.sample_stats)
print(result.parameters)
print(result.statistics)  # raw statistic values, not p-values
print(result.failures)
```

The caller chooses distribution names (from `pysatl_expert.distributions.DISTRIBUTION_REGISTRY`, covering 14 continuous families) and statistic IDs. Available IDs depend on the installed Criterion version; inspect `pysatl_expert.criteria.catalog.CRITERIA_SPECS`. A fitted parameter estimate and a raw statistic do not provide calibrated evidence or establish a scientific decision.

## Ready methods and procedures

A ready method declares its `required_statistics` (and optional `procedure_requests`) and implements `predict(sample, analysis)`. The pipeline validates declarations before computation and executes registered `StatisticProcedure` or `ProcedureAdapter` objects.

P-values and critical values require a matching procedure adapter and explicit permission (`allow_calibration=True`). Results retain the procedure identity and calibration method where available. In particular, fitted-parameter raw statistics cannot use the Criterion adapter's simple-hypothesis calibrator; required calibration remains unavailable and blocks a dependent method.

The Criterion adapter targets `pysatl-criterion` 2.0.0. It reads parameter values, supported hypotheses, alternatives, and versioned statistic configuration. `parameter_mode` distinguishes a family hypothesis, explicitly known parameters, and parameters fitted from this sample. Catalog values remain raw statistics and retain their full procedure identity in `AnalysisResult.procedure_results`; `statistics` provides a detached numeric view. A failed fit still permits supported family statistics.

See [method contracts](docs/reference/core.md), [statistics and procedures](docs/reference/criteria.md), and [results and reporting](docs/reference/models.md).

## RF and command line

The `pysatl-expert` CSV command and `recommend_ml` are an RF-backed path. They require a trusted model bundle consisting of a model file and adjacent manifest, compatible with the installed dependencies, Criterion revision, and feature schema. No trained bundle is included with the package.

```console
poetry install
poetry run pysatl-expert --help
```

The locked Criterion release is 2.0.0. Model bundles check the installed Criterion
identity (index version, Git commit or TestPyPI wheel digest) when loading.

## Train from generated samples

The `training` extra includes PyArrow and pysatl-experiment. Poetry resolves
only Experiment from TestPyPI with `poetry install -E training`. The locked
TestPyPI build `0.1.0.dev358` lacks `pysatl_experiment.generation`. PyPI has
no Experiment release yet, and pip does not read Poetry source settings.

For the full pipeline use a compatible local Experiment checkout.
Set its actual location in `.pysatl.local.toml` using the
[contributor quick start](CONTRIBUTING.md#generate-samples-and-train-a-model)
or set `PYSATL_EXPERIMENT_PATH`.

```console
poetry install --with dev -E parquet
poetry run python scripts/setup_environment.py --local
poetry run python scripts/setup_environment.py --status
```

Run all four stages with one command. This small example generates 3 samples
of length 30 for each of 14 distributions, computes the features, selects
them, trains an HRF and verifies the model manifest.

```console
poetry run pysatl-expert train-pipeline --samples-count 3 --sample-sizes 30 --workers 2 --output-dir artifacts/demo
```

Without overrides, `train-pipeline` uses the bundled grid of 1,400 samples,
one worker and the output root `artifacts/`. Allow time for feature computation.
Use `--families Normal Laplace Uniform` to train on a subset. The pipeline
automatically restricts the family map and second-stage feature budgets.

| Under the output root | Contents |
|---|---|
| `generation/` | Configs, registry and samples |
| `dataset/` | Parquet data, manifest and reusable shards |
| `hrf/model/` | Selected features, RF model, model manifest and metrics |

Repeat a run with `--overwrite` to replace feature selection and model files.
Generation uses Experiment's reuse mode. Compatible Parquet shards are reused.
Choose a fresh output directory for a different grid or split seed.

For repeatable settings, save a YAML or JSON file and run
`poetry run pysatl-expert train-pipeline --config training.yaml`.

```yaml
output_dir: artifacts/demo
samples_count: 3
sample_sizes: [30]
workers: 2
batch_size: 32
estimators: 200
seed: 20260912
include_shift_test: false
```

CLI options override config values. File paths in a config are relative to that
file. Paths on the command line are relative to the working directory.
Use `--grid-config`, `--family-map` and `--selection-config` for custom input
files. Run `poetry run pysatl-expert train-pipeline --help` for all options.

To analyze one numeric column or predict with the demo bundle, run

```console
poetry run pysatl-expert analyze --input sample.csv --distributions Normal --statistics normal__ks
poetry run pysatl-expert predict --input sample.csv --model artifacts/demo/hrf/model/rf_expert_model.joblib --output output/report.pdf
```

The original form `pysatl-expert --model ...` still runs prediction.

### Local generation API

Follow the generation setup above. Experiment is optional for training from
existing Parquet data.

Use a dedicated generation configuration and registry for development.
The configuration controls the storage path and reuse or overwrite behavior.

```python
from pysatl_experiment.generation import iter_labelled_samples, run_generation
from pysatl_expert.app import analyze_sample

path = "training.yaml"
result = run_generation(path, registry_path="artifacts/registry.sqlite")
if result.status == "succeeded":
    for row in iter_labelled_samples(path, batch_size=32):
        analysis = analyze_sample(
            row.sample.values, distributions=["Normal"], statistics=["normal__ks"]
        )
        print(row.key, row.distribution_type, analysis.statistics)
```

### Build a labelled Parquet dataset

Install the local Experiment checkout above and the optional dependencies.
Run the following small example from the Expert repository root.

```bash
poetry run pysatl-expert generate --output-dir artifacts/generation --samples-count 5 --sample-sizes 30
poetry run pysatl-expert build-dataset --config-dir artifacts/generation --output-dir artifacts/dataset --workers 2 --batch-size 32
```

The first command after installation writes the JSON files for the 14 families
in `pysatl_expert/config/generation_grid.json` and runs the public Experiment API.
Pass `--configs-only` to just write the configs. The legacy script
`python -m scripts.generate_experiment_configs` still requires `--run` to execute. The default database and registry are
`training_samples.sqlite` and `registry.sqlite` in the config directory.
Relative SQLite paths resolve against the JSON file. Use `--registry` to
share a registry with the Experiment CLI. Repeating generation uses `reuse`
by default. Use a separate directory per independent grid.

The builder reads the files listed in `generation_files.txt`. In a directory
without this index it reads every JSON file as a generation config. Pass
`--include-shift-test` to both scripts to add out-of-distribution samples
and transformations of held-out samples. Use `--families Normal Beta` to
limit the families. Repeating the build rechecks the source series and
reuses completed shards. Choose a new output directory after changing
the grid, feature schema or split settings.

The example produces 70 rows across train, val and outer_test in
`artifacts/dataset/dataset.parquet`. Each row carries a zero-based
`sample_index` within its series and size. Its `generation_run_id` references
the local entry in `dataset_manifest.json` with the experiment name and series
ID. Failed or out-of-range features have a missing value and status 2.
The Parquet loader in `scripts.train_tabular_experiment` excludes these
identifiers from model inputs.

### Train the hierarchical Random Forest

From the repository root, use the dataset built above and the default
family map covering all 14 distributions.

```console
poetry run pysatl-expert select-features
poetry run pysatl-expert train
```

For another Parquet file, pass `--dataset path/to/data.parquet` to
`pysatl-expert select-features`. Training reads the path, SHA-256 and split counts
from `artifacts/hrf/model/selected_features.json`. Rerun selection after
rebuilding the dataset. Both commands require `--overwrite` to replace
existing outputs. For a subset of classes, supply the same `--families`
file to both scripts and a matching selection `--config` for the first.

Only `train` rows enter feature selection and fitting. The
`hierarchical_random_forest` section of `model_metrics.json` reports
`outer_test` performance. The optional `val` and `shift_test` sections report
separate scores. The example grid is for checking the pipeline. Use more
samples per class before drawing conclusions about model accuracy.

The trained bundle consists of `artifacts/hrf/model/rf_expert_model.joblib`
and its adjacent `rf_expert_model.manifest.json`. Use the joblib path with
`recommend_ml`. Training from an existing Parquet file requires the
`parquet` extra (`poetry install -E parquet`) and works without Experiment installed.
Existing `frozen_csv` configs with `outer_seed` and `outer_test_size` remain
supported via `scripts.select_features --config` using the original
`train` and `outer_test` labels.

For the RF path, consult [the ML adapter](docs/reference/strategy.md) and [public entry points](docs/reference/main.md) before supplying a compatible bundle. A hash check detects accidental artifact mismatch; it does not authenticate who supplied a bundle. Load only artifacts from a trusted source.

## Results and reports

Analysis and recommendation results retain their own evidence and failure information. Render an existing result without repeating analysis or prediction:

```python
from pysatl_expert.reporting.result_report import (
    ReportOptions,
    render_result_report,
    write_result_pdf,
)

print(render_result_report(result))
write_result_pdf(result, "output/result.pdf", ReportOptions(detail="summary"))
```

See [results and reporting](docs/reference/models.md) for result types and report options.

## Tests

Run the non-research tests, including small real sklearn/RF integration cases:

```console
poetry run pytest -m "not research" --ignore=tests/benchmarks
```

Run the Random Forest selection-batching equivalence check separately:

```console
poetry run pytest -m research tests/models/test_hierarchical_model.py
```

The `research` marker does not change the default selection: plain `pytest`
still includes the research check.
