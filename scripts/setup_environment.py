"""Select PySATL sources in a project virtualenv without editing Poetry metadata."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile


if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".pysatl.local.toml"
CRITERION = "pysatl-criterion"
EXPERIMENT = "pysatl-experiment"
PYPI = "https://pypi.org/simple/"
TEST = "https://test.pypi.org/simple/"


def local_sources(path: Path) -> dict[str, dict[str, str]]:
    config = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sources = config.get("dependencies", {})
    if set(config) - {"dependencies"} or not isinstance(sources, dict):
        raise ValueError("Expected [dependencies.pysatl-...] tables")
    if set(sources) - {CRITERION, EXPERIMENT}:
        raise ValueError("Unknown PySATL dependency")
    for name in (CRITERION, EXPERIMENT):
        override = os.getenv(name.upper().replace("-", "_") + "_PATH")
        if override:
            sources[name] = {"source": "local", "path": override}
    if not sources:
        raise ValueError(f"Configure {path} or set PYSATL_EXPERIMENT_PATH")
    sources.setdefault(CRITERION, {"source": "release"})
    return sources


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "--isolated", *args], check=True, cwd=ROOT)


def wheel_requirement(name: str, version: str | None, *, dev: bool) -> str:
    # Resolve only this wheel on the selected index. Resolve its dependencies on PyPI below.
    requirement = name + ("==" + version if version else "")
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "wheel.json"
        pip(
            "install",
            "--dry-run",
            "--ignore-installed",
            "--report",
            str(report),
            "--index-url",
            TEST if dev else PYPI,
            "--no-deps",
            "--only-binary=:all:",
            *(["--pre"] if dev else []),
            requirement,
        )
        (item,) = json.loads(report.read_text(encoding="utf-8"))["install"]
    info = item["download_info"]
    url = info["url"]
    expected_host = "test-files.pythonhosted.org" if dev else "files.pythonhosted.org"
    if urlsplit(url).hostname != expected_host or urlsplit(url).scheme != "https":
        raise ValueError(f"Unexpected download location for {name}")
    if dev and ".dev" not in item["metadata"]["version"]:
        raise ValueError(f"Expected a TestPyPI dev wheel for {name}. Pin a .dev version.")
    pinned = f"{name} @ {url}#sha256={info['archive_info']['hashes']['sha256']}"
    if name == EXPERIMENT:
        check_experiment_wheel(pinned, item["metadata"]["version"])
    return pinned if dev else f"{name}=={item['metadata']['version']}"


def check_experiment_wheel(pinned: str, version: str) -> None:
    with TemporaryDirectory() as folder:
        pip("download", "--no-index", "--no-deps", "--dest", folder, pinned)
        with ZipFile(next(Path(folder).glob("*.whl"))) as wheel:
            if not set(wheel.namelist()).intersection(
                {"pysatl_experiment/generation.py", "pysatl_experiment/generation/__init__.py"}
            ):
                raise ValueError(
                    f"{EXPERIMENT} {version} lacks pysatl_experiment.generation. "
                    "Use PYSATL_EXPERIMENT_PATH with --local."
                )


def requirement(name: str, spec: dict[str, str], directory: Path) -> list[str]:
    if not isinstance(spec, dict) or not all(isinstance(v, str) for v in spec.values()):
        raise ValueError(f"Expected string settings for {name}")
    source = spec.get("source")
    if source == "local" and set(spec) == {"source", "path"} and spec["path"]:
        root = (directory / Path(spec["path"]).expanduser()).resolve()
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        actual = project.get("project", {}).get("name") or project["tool"]["poetry"].get("name")
        if actual != name:
            raise ValueError(f"Expected {name} at {root}, found {actual}")
        return ["-e", str(root)]
    if source not in ("release", "dev") or set(spec) - {"source", "version"}:
        raise ValueError(f"Invalid settings for {name}. See .pysatl.local.toml.example")
    version = spec.get("version")
    if version is not None and not re.fullmatch(r"\d+\.\d+\.\d+(?:\.dev\d+)?", version):
        raise ValueError(f"Invalid version for {name}")
    if source == "release" and version and ".dev" in version:
        raise ValueError("Use source = 'dev' for dev versions")
    if source == "dev" or name == EXPERIMENT:
        return [wheel_requirement(name, version, dev=source == "dev")]
    if not version:
        packages = tomllib.loads((ROOT / "poetry.lock").read_text(encoding="utf-8"))["package"]
        version = next(p["version"] for p in packages if p["name"] == name)
    return [name + ("==" + version if version else "")]


def restore_index_install(name: str) -> None:
    # pip can consider an editable checkout with the same version already satisfied.
    dist = metadata.distribution(name)
    if dist.read_text("direct_url.json"):
        pip(
            "install",
            "--index-url",
            PYPI,
            "--force-reinstall",
            "--no-deps",
            f"{name}=={dist.version}",
        )


def status() -> None:
    print("Python", sys.executable)
    for name in ("pysatl-expert", CRITERION, EXPERIMENT):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            print(name, "not installed")
            continue
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        print(name, dist.version, direct.get("url", "index"))
    if EXPERIMENT not in {dist.name for dist in metadata.distributions()}:
        print("Generation API: optional, use --local with Experiment to enable")
        return
    # A fresh interpreter sees .pth files added by editable installs.
    check = "from pysatl_experiment.generation import iter_labelled_samples, run_generation"
    result = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    print(
        "Generation API:",
        "ready" if not result.returncode else result.stderr.strip().splitlines()[-1],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--release", action="store_true", help="Use locked Criterion from PyPI")
    group.add_argument("--dev", action="store_true", help="Use Criterion from TestPyPI")
    group.add_argument(
        "--local", action="store_true", help="Read .pysatl.local.toml and path variables"
    )
    parser.add_argument(
        "--with-experiment",
        action="store_true",
        help="Also resolve Experiment from the selected index",
    )
    group.add_argument("--status", action="store_true", help="Inspect the current environment")
    args = parser.parse_args()
    if args.with_experiment and not (args.release or args.dev):
        parser.error("--with-experiment requires --release or --dev")
    if args.status:
        status()
        return
    if sys.prefix == sys.base_prefix:
        parser.error("Activate a virtual environment or use poetry run python")
    try:
        sources = (
            local_sources(CONFIG)
            if args.local
            else {CRITERION: {"source": "dev" if args.dev else "release"}}
        )
        if args.with_experiment:
            sources[EXPERIMENT] = sources[CRITERION].copy()
        packages = []
        for name, spec in sources.items():
            packages.extend(requirement(name, spec, CONFIG.parent))
        extra = "training" if EXPERIMENT in sources else "parquet"
        pip("install", "--index-url", PYPI, "-e", f".[{extra}]", *packages)
        for name, spec in sources.items():
            if spec["source"] == "release":
                restore_index_install(name)
        pip("check")
        status()
        if EXPERIMENT in sources:
            subprocess.run(
                [sys.executable, "-c", "import pysatl_expert.training.pipeline"], check=True
            )
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(f"{error}\nSee CONTRIBUTING.md for compatible versions and checkouts.")


if __name__ == "__main__":
    main()
