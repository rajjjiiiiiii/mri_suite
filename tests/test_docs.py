"""The docs site stays complete as the code changes (the build itself runs in CI)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import mri_suite

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SRC = Path(mri_suite.__file__).parent

pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="docs/ not in this checkout")


def _public_modules() -> set[str]:
    mods = set()
    for f in SRC.rglob("*.py"):
        if f.name in ("__init__.py", "__main__.py") or f.stem.startswith("_"):
            continue
        mods.add("mri_suite." + ".".join(f.relative_to(SRC).with_suffix("").parts))
    return mods


def test_every_module_is_in_the_api_reference():
    documented = set()
    for page in (DOCS / "api").glob("*.md"):
        documented |= set(re.findall(r"^::: (\S+)", page.read_text(), re.M))
    missing = _public_modules() - documented
    assert not missing, f"add these to a page in docs/api/: {sorted(missing)}"
    stale = documented - _public_modules()
    assert not stale, f"docs/api/ lists modules that no longer exist: {sorted(stale)}"


def test_readme_sections_used_by_docs_exist():
    readme = (ROOT / "README.md").read_text()
    for page in DOCS.rglob("*.md"):
        for name in re.findall(r'--8<-- "README\.md:(\w+)"', page.read_text()):
            assert f"[start:{name}]" in readme and f"[end:{name}]" in readme, (
                f"{page.relative_to(ROOT)} includes README section {name!r}, which has no markers"
            )


def test_migration_table_points_at_real_modules():
    """Every 2.0 path in the upgrade table is gone; every new path exists."""
    import importlib.util

    text = (DOCS / "guide" / "migration.md").read_text()
    rows = re.findall(r"^\| `(mri_suite\.[\w.]+)` \| `(mri_suite\.[\w.]+)` \|$", text, re.M)
    assert len(rows) == 13
    for old, new in rows:
        assert importlib.util.find_spec(old) is None, f"{old} should no longer import"
        assert importlib.util.find_spec(new) is not None, f"{new} does not exist"
