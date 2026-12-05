"""Old module paths keep working (with a DeprecationWarning) after the 2.1 moves."""

from __future__ import annotations

import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import mri_suite
from mri_suite._compat import MOVED_MODULES

SRC = Path(mri_suite.__file__).parent


@pytest.mark.parametrize("old,new", sorted(MOVED_MODULES.items()))
def test_old_path_is_new_module(old, new):
    # fresh interpreter so the warning fires regardless of import order
    code = (
        "import warnings, importlib\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        f"    old = importlib.import_module({old!r})\n"
        f"new = importlib.import_module({new!r})\n"
        "assert old is new, (old, new)\n"
        f"assert any(issubclass(x.category, DeprecationWarning) and {new!r} in str(x.message) for x in w), [str(x.message) for x in w]\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_from_import_and_patch_through_old_path(monkeypatch):
    with pytest.warns(DeprecationWarning):
        from mri_suite.mapping.t1_t2_mapping import calculate_t1  # noqa: F401
    new = importlib.import_module("mri_suite.mapping.relaxometry.t1_t2_mapping")
    monkeypatch.setattr("mri_suite.mapping.t1_t2_mapping.calculate_t1", "patched")
    assert new.calculate_t1 == "patched"


def test_pickled_objects_from_old_path_load():
    import numpy as np

    from mri_suite.mapping.body.pdff_mapping import PDFFResult
    obj = PDFFResult(*(np.zeros(1),) * 5)
    blob = pickle.dumps(obj, protocol=0).replace(
        b"mri_suite.mapping.body.pdff_mapping", b"mri_suite.mapping.pdff_mapping")
    with pytest.warns(DeprecationWarning):
        assert type(pickle.loads(blob)) is PDFFResult


def test_alias_files_exist_for_every_move():
    for old, new in MOVED_MODULES.items():
        rel = old.split(".", 1)[1].replace(".", "/") + ".py"
        assert "alias_module(__name__)" in (SRC / rel).read_text()
        assert importlib.util.find_spec(new) is not None


def test_package_code_does_not_use_old_paths():
    old_names = "|".join(MOVED_MODULES)
    import re
    offenders = [
        str(p.relative_to(SRC)) for p in SRC.rglob("*.py")
        if p.name != "_compat.py" and "alias_module(__name__)" not in p.read_text()
        and re.search(rf"\b({old_names})\b", p.read_text())
    ]
    assert offenders == []
