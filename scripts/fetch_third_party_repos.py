#!/usr/bin/env python3
"""Check out the pinned third-party reference repositories.

The manifest at references/third_party_repos.toml is the source of truth for
which repositories informed the stage_cascade implementation and which commit
of each repository was inspected.
"""

from __future__ import annotations

import argparse
import subprocess
import tomllib
from pathlib import Path
from typing import Final

_REPO_ROOT: Final = Path(__file__).resolve().parents[1]
_MANIFEST: Final = _REPO_ROOT / "references" / "third_party_repos.toml"


def _run(args: list[str], cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)


def _ensure_checkout(target: Path, url: str, commit: str) -> None:
    if not (target / ".git").exists():
        target.mkdir(parents=True, exist_ok=True)
        _run(["git", "init", "-q", str(target)])
    remotes = subprocess.run(
        ["git", "-C", str(target), "remote"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    if "origin" in remotes:
        _run(["git", "-C", str(target), "remote", "set-url", "origin", url])
    else:
        _run(["git", "-C", str(target), "remote", "add", "origin", url])

    has_commit = subprocess.run(
        ["git", "-C", str(target), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
    ).returncode == 0
    if not has_commit:
        _run(["git", "-C", str(target), "fetch", "--depth", "1", "origin", commit])
    _run(["git", "-C", str(target), "checkout", "--quiet", "--detach", commit])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        type=Path,
        default=_REPO_ROOT.parent / "thirdparty",
        help="Directory that holds one checkout per repository.",
    )
    args = parser.parse_args()

    manifest = tomllib.loads(_MANIFEST.read_text(encoding="utf-8"))
    for repository in manifest["repository"]:
        name = repository["name"]
        target = args.target / name
        _ensure_checkout(target, repository["url"], repository["commit"])
        print(f"{name} @ {repository['commit'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
