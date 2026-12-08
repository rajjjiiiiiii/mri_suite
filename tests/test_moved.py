"""The 3.0 paths of modules moved in 3.1 were removed in 4.0."""

from __future__ import annotations

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

import mri_suite

SRC = Path(mri_suite.__file__).parent

# 3.0 path -> 3.1 path (also the table in docs/guide/migration.md)
MOVED_MODULES: dict[str, str] = {
    "mri_suite.fieldmaps.b0_mapping": "mri_suite.mapping.fieldmaps.b0_mapping",
    "mri_suite.fieldmaps.b1_mapping": "mri_suite.mapping.fieldmaps.b1_mapping",
    "mri_suite.methods.hyperpolarized_mri": "mri_suite.mapping.hyperpolarized.hyperpolarized_mri",
    "mri_suite.methods.mri_thermometry": "mri_suite.mapping.thermometry.mri_thermometry",
    "mri_suite.methods.tractography": "mri_suite.analysis.tractography",
    "mri_suite.methods.uncertainty": "mri_suite.analysis.uncertainty",
    "mri_suite.processing.corrections_mri": "mri_suite.preprocessing.corrections_mri",
    "mri_suite.processing.phantom_qc": "mri_suite.qc.phantom_qc",
    "mri_suite.processing.radiomics": "mri_suite.analysis.radiomics",
    "mri_suite.processing.segmentation_ml": "mri_suite.segmentation.segmentation_ml",
    "mri_suite.processing.species_params": "mri_suite.core.species_params",
    "mri_suite.processing.synthetic_mri": "mri_suite.simulation.synthetic_mri",
    "mri_suite.io.registration": "mri_suite.registration.registration",
    "mri_suite.io.atlas_registration": "mri_suite.registration.atlas_registration",
}
REMOVED_PACKAGES = ("mri_suite.fieldmaps", "mri_suite.methods", "mri_suite.processing")


@pytest.mark.parametrize("old,new", sorted(MOVED_MODULES.items()))
def test_old_path_is_gone_new_path_imports(old, new):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old)
    assert importlib.util.find_spec(new).origin.startswith(str(SRC))


@pytest.mark.parametrize("pkg", REMOVED_PACKAGES)
def test_removed_packages_do_not_import(pkg):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(pkg)


def test_no_import_hook_left():
    import sys

    assert not any(type(f).__module__ == "mri_suite._moved" for f in sys.meta_path)
    assert importlib.util.find_spec("mri_suite._moved") is None


def test_package_code_does_not_use_old_paths():
    old = "|".join(re.escape(o) for o in sorted({*MOVED_MODULES, *REMOVED_PACKAGES}))
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if re.search(rf"\b({old})\b", p.read_text())
    ]
    assert offenders == []
