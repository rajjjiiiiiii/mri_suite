"""Modules moved in 3.1 still import from their old paths (with a DeprecationWarning)."""

from __future__ import annotations

import importlib
import importlib.util
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import mri_suite
from mri_suite._moved import MOVED_MODULES, REMOVED_PACKAGES

SRC = Path(mri_suite.__file__).parent


@pytest.mark.parametrize("old,new", sorted(MOVED_MODULES.items()))
def test_old_path_is_new_module(old, new):
    # fresh interpreter, so the warning fires whatever was imported before
    code = (
        "import importlib, warnings\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        f"    old = importlib.import_module({old!r})\n"
        f"new = importlib.import_module({new!r})\n"
        "assert old is new, (old, new)\n"
        f"assert any(issubclass(x.category, DeprecationWarning) and {new!r} in str(x.message)"
        " for x in w), [str(x.message) for x in w]\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_from_import_and_patch_through_old_path(monkeypatch):
    with pytest.warns(DeprecationWarning):
        from mri_suite.processing.radiomics import RoiRadiomics  # noqa: F401
    with pytest.warns(DeprecationWarning):
        from mri_suite.processing import phantom_qc  # noqa: F401
    new = importlib.import_module("mri_suite.analysis.radiomics")
    monkeypatch.setattr("mri_suite.processing.radiomics.RoiRadiomics", "patched")
    assert new.RoiRadiomics == "patched"


def test_pickled_objects_from_old_path_load():
    from mri_suite.mapping.thermometry.mri_thermometry import ThermometryResult

    obj = ThermometryResult.__new__(ThermometryResult)
    blob = pickle.dumps(obj, protocol=0).replace(
        b"mri_suite.mapping.thermometry.mri_thermometry", b"mri_suite.methods.mri_thermometry"
    )
    with pytest.warns(DeprecationWarning):
        assert type(pickle.loads(blob)) is ThermometryResult


def test_no_files_at_old_paths():
    for old, new in MOVED_MODULES.items():
        rel = Path(*old.split(".")[1:]).with_suffix(".py")
        assert not (SRC / rel).exists(), f"{rel} should be gone"
        assert importlib.util.find_spec(new).origin.startswith(str(SRC))
    for pkg in REMOVED_PACKAGES:
        assert not (SRC / pkg.split(".", 1)[1]).exists()


def test_unknown_names_under_old_packages_still_fail():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mri_suite.processing.does_not_exist")


def test_package_code_does_not_use_old_paths():
    import re

    old = "|".join(re.escape(o) for o in sorted({*MOVED_MODULES, *REMOVED_PACKAGES}))
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if p.name != "_moved.py" and re.search(rf"\b({old})\b", p.read_text())
    ]
    assert offenders == []
