"""
Single source of truth for the mri_suite version.

The version is never written by hand.  It is derived from git tags
(``vX.Y.Z``) by hatch-vcs when the package is built or installed, and read
back here from the installed package metadata:

* on a tagged commit            -> ``2.1.0``
* N commits after a tag         -> ``2.1.1.devN+g<hash>``
* uncommitted local changes     -> ``...+g<hash>.d<date>``

To cut a release: update CHANGELOG.md, then ``git tag -a vX.Y.Z`` and
re-install (``uv sync``) so the metadata picks up the new tag.
"""

from __future__ import annotations

import functools
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__: str = version("mri-suite")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"


def _git(*args: str) -> str | None:
    """Run git in the package's source checkout; None if this isn't one."""
    here = Path(__file__).resolve()
    try:
        top = subprocess.run(
            ["git", "-C", str(here.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        # Only trust git if this very file lives in that checkout (an installed
        # copy inside some other repository must not report that repo's state).
        if not top or (Path(top) / "src" / "mri_suite" / "_version.py").resolve() != here:
            return None
        return subprocess.run(
            ["git", "-C", top, *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


@functools.lru_cache(maxsize=1)
def get_git_commit() -> str | None:
    """
    Return the git commit the running code came from, or ``None``.

    Prefers a live ``git rev-parse`` in the source checkout (accurate for
    editable installs, where the code can move on after install), then falls
    back to the ``+g<hash>`` suffix hatch-vcs embeds in non-release versions.
    """
    out = _git("rev-parse", "HEAD")
    if out and out.strip():
        return out.strip()
    match = re.search(r"\+g([0-9a-f]{7,40})", __version__)
    return match.group(1) if match else None


@functools.lru_cache(maxsize=1)
def is_dirty() -> bool | None:
    """True if the source checkout has uncommitted changes; None if unknown."""
    out = _git("status", "--porcelain", "--untracked-files=no")
    return None if out is None else bool(out.strip())
