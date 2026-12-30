"""Source selection is independent of the developer's checkout layout."""

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from pysatl_expert import _provenance
from pysatl_expert.models.model_manifest import _criterion_revision_from_direct_url
from scripts import setup_environment as setup


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in ("PYSATL_CRITERION_PATH", "PYSATL_EXPERIMENT_PATH"):
        monkeypatch.delenv(key, raising=False)


def test_mixed_sources_and_override(tmp_path, monkeypatch):
    config = tmp_path / "local.toml"
    config.write_text(
        '[dependencies.pysatl-criterion]\nsource="dev"\nversion="2.1.0.dev2"\n'
        '[dependencies.pysatl-experiment]\nsource="local"\npath="my packages/experiment"\n'
    )
    checkout = tmp_path / "my packages/experiment"
    checkout.mkdir(parents=True)
    (checkout / "pyproject.toml").write_text('[project]\nname="pysatl-experiment"')
    sources = setup.local_sources(config)
    assert sources[setup.CRITERION]["version"] == "2.1.0.dev2"
    assert setup.requirement(setup.EXPERIMENT, sources[setup.EXPERIMENT], tmp_path) == [
        "-e",
        str(checkout.resolve()),
    ]
    monkeypatch.setenv("PYSATL_CRITERION_PATH", str(checkout))
    spec = setup.local_sources(config)[setup.CRITERION]
    with pytest.raises(ValueError, match="Expected pysatl-criterion"):
        setup.requirement(setup.CRITERION, spec, tmp_path)


def test_default_and_invalid_sources(tmp_path, monkeypatch):
    path = tmp_path / "missing"
    with pytest.raises(ValueError, match="Configure"):
        setup.local_sources(path)
    monkeypatch.setenv("PYSATL_EXPERIMENT_PATH", "repo")
    sources = setup.local_sources(path)
    assert setup.requirement(setup.CRITERION, sources[setup.CRITERION], tmp_path) == [
        "pysatl-criterion==2.0.0"
    ]
    for spec in [{"source": "typo"}, {"source": "local"}, {"source": "dev", "version": "*"}]:
        with pytest.raises(ValueError):
            setup.requirement(setup.CRITERION, spec, tmp_path)


def test_testpypi_is_isolated_and_missing_api_is_rejected(monkeypatch):
    url = "https://test-files.pythonhosted.org/packages/package.whl"
    digest = "a" * 64

    def fake_pip(*args):
        assert "--no-deps" in args
        if args[0] == "download":
            with ZipFile(Path(args[args.index("--dest") + 1]) / "package.whl", "w"):
                pass
            return
        assert args[args.index("--index-url") + 1] == "https://test.pypi.org/simple/"
        item = {
            "metadata": {"version": "2.1.0.dev2"},
            "download_info": {"url": url, "archive_info": {"hashes": {"sha256": digest}}},
        }
        Path(args[args.index("--report") + 1]).write_text(json.dumps({"install": [item]}))
        assert _criterion_revision_from_direct_url(json.dumps(item["download_info"])) == (
            "testpypi:" + digest
        )

    monkeypatch.setattr(setup, "pip", fake_pip)
    assert (
        setup.wheel_requirement(setup.CRITERION, None, dev=True)
        == f"pysatl-criterion @ {url}#sha256={digest}"
    )
    with pytest.raises(ValueError, match="lacks"):
        setup.wheel_requirement(setup.EXPERIMENT, None, dev=True)


def test_editable_provenance(tmp_path, monkeypatch):
    repo = tmp_path / "custom dir"
    info = json.dumps({"dir_info": {"editable": True}, "url": repo.as_uri()})
    dist = SimpleNamespace(read_text=lambda name: info)
    monkeypatch.setattr(_provenance, "distribution", lambda name: dist)
    monkeypatch.setattr(_provenance, "git_commit", lambda p: "c" * 40 if p == repo else None)
    assert _criterion_revision_from_direct_url(info) == "c" * 40
    assert _provenance.editable_commit(setup.EXPERIMENT) == "c" * 40


@pytest.mark.parametrize(
    ("options", "extra"),
    [(["--release"], "parquet"), (["--release", "--with-experiment"], "training")],
)
def test_install_extra_follows_experiment_selection(monkeypatch, options, extra):
    calls = []
    monkeypatch.setattr(setup.sys, "argv", ["setup_environment.py", *options])
    monkeypatch.setattr(setup.sys, "prefix", "isolated")
    monkeypatch.setattr(setup, "pip", lambda *args: calls.append(args))
    monkeypatch.setattr(setup, "requirement", lambda name, spec, directory: [name])
    monkeypatch.setattr(setup, "restore_index_install", lambda name: None)
    monkeypatch.setattr(setup, "status", lambda: None)
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: None)
    setup.main()
    assert f".[{extra}]" in calls[0]
    assert (setup.EXPERIMENT in calls[0]) == (extra == "training")
    assert calls[-1] == ("check",)
