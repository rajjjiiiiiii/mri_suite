"""Repository hygiene: no stray files, and local artefacts stay out of git."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

needs_git = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="needs a git checkout",
)


def test_no_stray_dotdot_nii():
    assert not (ROOT / "..nii").exists()


@needs_git
@pytest.mark.parametrize("path", [".coverage", "site/", ".claude/"])
def test_local_artefacts_are_gitignored(path):
    result = subprocess.run(
        ["git", "check-ignore", "-q", path],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0, f"{path} is not matched by .gitignore"
