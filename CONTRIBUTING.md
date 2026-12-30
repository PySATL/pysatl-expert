# Contributing to PySATL Expert

Open pull requests against `main`. Include tests and documentation for new behavior.
Use Python 3.10–3.12 and Poetry 2.4.1. Run the commands below from the Expert checkout.
The paths of the three repositories are independent.

## Quick start

For analysis, prediction, and training from an existing Parquet dataset, only
the Expert checkout is needed.

```console
poetry env use 3.11
poetry install --with dev -E parquet
poetry run pysatl-expert --help
poetry run python scripts/setup_environment.py --status
```

Choose any installed supported Python in the first command. The `parquet` extra
provides PyArrow. The optional `--with experiments` group also installs CatBoost
for research scripts. On Python 3.10, the initial Poetry install supplies `tomli`.

### Generate samples and train a model

The `training` extra declares both PyArrow and pysatl-experiment. To inspect the
published packages in a separate environment, run `poetry install -E training`.
Poetry uses an explicit TestPyPI source for Experiment only. Its current locked
wheel does not include the generation API. A Poetry install with that extra can
replace an editable checkout with the published wheel of the same version.
Use `-E parquet` for initial setup and let `--local` install Expert with
`[training]` together with the compatible checkout. Pip needs that checkout
because Poetry sources are absent from wheel metadata.

Use a checkout of pysatl-experiment that exports `pysatl_experiment.generation`.
The PyPI release of Criterion selected in Expert's lock file works with this setup.
Copy [.pysatl.local.toml.example](.pysatl.local.toml.example) to
`.pysatl.local.toml`, edit the Experiment path, then run the local installer.

```console
poetry run python -c "import shutil; shutil.copyfile('.pysatl.local.toml.example', '.pysatl.local.toml')"
```

Run the copy once for a new checkout. Keep personal settings out of Git. For example,
the following file uses the locked Criterion and an editable Experiment checkout.

```toml
[dependencies.pysatl-experiment]
source = "local"
path = "/home/alex/Work Projects/experiment"
```

```console
poetry run python scripts/setup_environment.py --local
poetry run python scripts/setup_environment.py --status
poetry run pytest -q tests/test_experiment_generation.py tests/scripts/test_training_cli.py
poetry run pysatl-expert train-pipeline --samples-count 4 --sample-sizes 30 --families Normal Uniform --workers 2 --estimators 5 --output-dir artifacts/quickstart
```

Look for `Generation API: ready`, passing integration tests and a model under
`artifacts/quickstart/hrf/model/`. Use a new output directory for a second run.
This small run checks connectivity. For a larger run see the [README](README.md#train-from-generated-samples).

## Switch dependency sources

Run the initial Poetry install before switching. The helper uses pip inside the current
virtual environment. It installs Expert editable, resolves the requested packages together,
runs `pip check`, and leaves both Poetry files unchanged.

| Command after `poetry run python scripts/setup_environment.py` | Effect |
| --- | --- |
| `--release` | Install the locked Criterion version from PyPI |
| `--dev` | Select the latest dev wheel of Criterion on TestPyPI |
| `--local` | Apply per-package configuration and environment overrides |
| `--status` | Print interpreter, versions, installation locations and generation API availability |
| `--release --with-experiment` | Request both packages from PyPI |
| `--dev --with-experiment` | Request both packages from TestPyPI |

Without `--with-experiment`, the two index modes leave any existing Experiment
installation in place. To return to a clean locked environment, use
`poetry sync --with dev -E parquet`. This removes packages outside the lock.
Reapply local overrides after syncing. Use separate virtual environments for
incompatible combinations.

At the time of testing, PyPI had no Experiment distribution and the TestPyPI
wheel `0.1.0.dev358` lacked the public generation module and required Criterion
exactly 2.0.0. Use the local Experiment setup above until compatible packages are
published. The two `--with-experiment` commands require compatible publications.
TestPyPI is queried separately for each selected PySATL wheel. Its SHA-256 is
passed to pip and ordinary dependencies come from PyPI.

### Develop both libraries locally

Each table accepts `source = "release"`, `"dev"` or `"local"`. Relative paths
start at the directory of the local TOML file. Absolute paths, spaces and `~`
are supported. Use forward slashes or TOML literal strings on Windows.

```toml
[dependencies.pysatl-criterion]
source = "local"
path = "D:/Statistics/criterion"

[dependencies.pysatl-experiment]
source = "local"
path = "../my-experiment"
```

Use a Criterion checkout with version 2.x and Git tags available. The build backend
derives the version from Git. Check `git describe --tags` inside Criterion if pip
reports an unexpected 1.x version. A checkout of `v2.0.0` works. Use a full clone
with tags for development. Commit changes before sharing model bundles because
editable Criterion provenance records Git HEAD and cannot identify uncommitted edits.

### Pin a TestPyPI build and use local Experiment

```toml
[dependencies.pysatl-criterion]
source = "dev"
version = "2.1.0.dev2"

[dependencies.pysatl-experiment]
source = "local"
path = "~/code/pysatl-experiment"
```

For an index source omit `version` to use the default selection. Explicit
versions use `X.Y.Z` for PyPI and `X.Y.Z.devN` for TestPyPI. Pip checks the
versions against both projects' requirements. A dependency conflict must be
resolved by choosing compatible versions.

### Override paths without a file

Environment variables take precedence over individual TOML entries in local mode.
Set just one to override only that package. The checkout must be a trusted project.

```bash
PYSATL_EXPERIMENT_PATH="$HOME/research/experiment" poetry run python scripts/setup_environment.py --local
```

```powershell
$env:PYSATL_CRITERION_PATH = 'D:\Projects\criterion'
$env:PYSATL_EXPERIMENT_PATH = 'C:\Work\experiment'
poetry run python scripts/setup_environment.py --local
```

## Before sending a pull request

Keep `poetry.lock` in version control and update it when project dependencies change.
Use Ruff's 100-character line limit. Check the same tools as CI.

```console
poetry check --lock
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy pysatl_expert tests scripts
poetry run pytest --random-order --ignore=tests/benchmarks
git diff --check
```

For changes to sample generation, also run the quick start integration tests
with a compatible Experiment installed. Those tests can skip in a base environment.

## CI and package versions

The three PySATL packages use Poetry 2.4.1 and Git-based PEP 440 versions.
Build from a clone with full history and tags. Leave the fallback version in
`pyproject.toml` unchanged. Poetry installs the declared project plugin on the first install or sync.
The `dev` group includes `lint`, `test` and `docs`. The Python matrix uses
`poetry sync --only main,lint,test` in disposable environments. The documentation
job installs `docs` and runs `mkdocs build --strict`. Local hooks use the same
locked tools. Run them with `poetry run pre-commit run --all-files`.

```console
poetry install --with dev -E parquet
poetry version -s
poetry build
```

| Git state | Example package version |
| --- | --- |
| 73 commits before the first package tag | `0.1.0.dev73` |
| Release tag `v2.3.4` | `2.3.4` |
| One commit after that release | `2.4.0.dev1` |

Use the [CI workflow](.github/workflows/ci.yaml) for pull requests or a manual
verification run. Both run checks without publishing. On a push to `main`, only
development versions go to TestPyPI. Publishing a stable GitHub release with a
matching `vX.Y.Z` tag sends the tested distribution to PyPI. GitHub prereleases
do not publish. Both publishing jobs reuse the build artifact. CI reads the version from
the built wheel and checks the source archive metadata and both filenames.
The PEP 517 backend computes the version even on a clean builder that has
not loaded the Poetry CLI plugin.

### Integration check

Expert CI installs its wheel with the training extra and builds Experiment from
the `PySATL/pysatl-experiment` checkout. The mandatory job runs on Python 3.12.
It checks dependency consistency, the public generation API, a full CLI run,
the Parquet split, model verification and prediction on a generated sample.
The wheel test runs outside the Expert checkout. Its file name is deliberately
outside the default pytest discovery pattern for the base environment.

By default CI checks Experiment's `main`. For coordinated changes, first push
the Experiment API to a branch in that repository. Set the **Expert repository
variable** `PYSATL_EXPERIMENT_REF` to the compatible Git SHA or branch.
Use a full commit SHA for reproducible release checks. Clear the override when
the API reaches `main`. The integration job logs the actual Experiment commit.
A missing generation API fails the job and prevents both publications.

To reproduce the wheel test on Linux or macOS, build into an empty `dist/`
directory and run the following from the Expert root. Use an absolute path to
a compatible Experiment checkout. On Ubuntu install `libcairo2-dev` and
`pkg-config` for Experiment.

```bash
expert="$PWD"
experiment="/path/to/pysatl-experiment"
workspace="$(mktemp -d)"
python3.12 -m venv "$workspace/venv"
source "$workspace/venv/bin/activate"
wheel="$(find "$expert/dist" -name '*.whl' -print -quit)"
cd "$workspace"
python -m pip install "${wheel}[training]" "$experiment" pytest
python -m pip check
python -m pytest -q "$expert/tests/test_experiment_generation.py" "$expert/tests/integration/wheel_training.py"
```

### Maintainer setup

Configure the GitHub environments `testpypi` and `pypi`. Register the matching
trusted publisher separately on each index for project `pysatl-expert`, owner
`PySATL`, repository `pysatl-expert`, workflow file `ci.yaml`, and the exact
environment name. Use a pending publisher for a project that does not yet exist.
Only publishing jobs request an OIDC token. Never put upload tokens in this repository.
