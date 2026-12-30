"""Find the source revision of an installed editable checkout (PEP 610)."""

import json
import subprocess
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname


def git_commit(repo: Path) -> str | None:
    if not (repo / ".git").exists():
        return None
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def editable_commit(name: str) -> str | None:
    try:
        direct = json.loads(distribution(name).read_text("direct_url.json") or "{}")
        url = urlsplit(direct["url"])
        if url.scheme == "file" and not url.netloc and direct["dir_info"]["editable"] is True:
            return git_commit(Path(url2pathname(url.path)))
    except (PackageNotFoundError, KeyError, TypeError, ValueError, OSError):
        return None
    return None
