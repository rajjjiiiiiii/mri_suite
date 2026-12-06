"""
Old import paths for modules that moved in 3.1, kept working until 4.0.

There are no files at the old paths.  An import hook (installed by
``mri_suite/__init__.py``) answers for them: importing an old path warns once
and returns the module from its new home, so ``from old.path import x``,
``mock.patch("old.path.x")`` and unpickling objects saved under an old path
keep working.  The old *packages* (``mri_suite.processing`` etc.) import as
empty placeholders whose submodules redirect the same way.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import warnings

REMOVAL_VERSION = "4.0"

# Old module path -> new module path.  Single source of truth (used by the
# import hook, tests/test_moved.py and docs/guide/migration.md).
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

# Packages that no longer exist at all.
REMOVED_PACKAGES = frozenset({"mri_suite.fieldmaps", "mri_suite.methods", "mri_suite.processing"})


def _warn(old: str, new: str, *, split: bool = False) -> None:
    what = f"was split up; its modules are now {new}" if split else f"has moved to {new}"
    warnings.warn(
        f"{old} {what}.  The old path will be removed in "
        f"mri-suite {REMOVAL_VERSION}; update the import.",
        DeprecationWarning,
        stacklevel=4,
    )


class _Redirect(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in MOVED_MODULES or fullname in REMOVED_PACKAGES:
            return importlib.machinery.ModuleSpec(
                fullname, self, is_package=fullname in REMOVED_PACKAGES
            )
        return None

    def create_module(self, spec):
        return None  # a plain placeholder; exec_module decides what the name points to

    def exec_module(self, module):
        name = module.__name__
        if name in REMOVED_PACKAGES:
            # An empty package (its spec gives it __path__ = []), so its
            # submodules come back through this hook.
            moved = sorted(o for o in MOVED_MODULES if o.startswith(name + "."))
            _warn(name, ", ".join(MOVED_MODULES[o] for o in moved), split=True)
            module.__doc__ = f"Removed; see {__name__}.MOVED_MODULES."
            return
        _warn(name, MOVED_MODULES[name])
        # Point the old name at the real module.  The import system returns
        # whatever sys.modules holds after exec_module, and the real module's
        # own __spec__ / __loader__ stay untouched.
        sys.modules[name] = importlib.import_module(MOVED_MODULES[name])


def install() -> None:
    """Add the hook to ``sys.meta_path`` (idempotent)."""
    if not any(isinstance(f, _Redirect) for f in sys.meta_path):
        sys.meta_path.append(_Redirect())
