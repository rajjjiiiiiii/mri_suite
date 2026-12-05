"""
Backward-compatibility helpers for modules that have moved.

An old module path is kept as a tiny file that calls :func:`alias_module`.
Importing it warns once and then *is* the new module (same object in
``sys.modules``), so ``from old.path import x``, ``mock.patch("old.path.x")``
and unpickling objects saved under the old path all keep working.
"""

from __future__ import annotations

import importlib
import sys
import warnings

# Old module path -> new module path.  Single source of truth for the moves
# (used by the alias files and by tests/test_compat.py).
MOVED_MODULES: dict[str, str] = {
    "mri_suite.mapping.t1_t2_mapping": "mri_suite.mapping.relaxometry.t1_t2_mapping",
    "mri_suite.mapping.dwi_mapping": "mri_suite.mapping.diffusion.dwi_mapping",
    "mri_suite.mapping.noddi_mapping": "mri_suite.mapping.diffusion.noddi_mapping",
    "mri_suite.mapping.asl_mapping": "mri_suite.mapping.perfusion.asl_mapping",
    "mri_suite.mapping.dsc_mapping": "mri_suite.mapping.perfusion.dsc_mapping",
    "mri_suite.mapping.mt_mapping": "mri_suite.mapping.exchange.mt_mapping",
    "mri_suite.mapping.cest_mapping": "mri_suite.mapping.exchange.cest_mapping",
    "mri_suite.mapping.mrs_mapping": "mri_suite.mapping.spectroscopy.mrs_mapping",
    "mri_suite.mapping.mrsi_mapping": "mri_suite.mapping.spectroscopy.mrsi_mapping",
    "mri_suite.mapping.liver_mapping": "mri_suite.mapping.body.liver_mapping",
    "mri_suite.mapping.pdff_mapping": "mri_suite.mapping.body.pdff_mapping",
    "mri_suite.mapping.cardiac_mapping": "mri_suite.mapping.body.cardiac_mapping",
    "mri_suite.mapping.qsm_mapping": "mri_suite.mapping.susceptibility.qsm_mapping",
}

REMOVAL_VERSION = "3.0"


def alias_module(old_name: str) -> None:
    """Replace the module ``old_name`` with its new location, with a warning."""
    new_name = MOVED_MODULES[old_name]
    warnings.warn(
        f"{old_name} has moved to {new_name}; the old path will be removed in "
        f"mri-suite {REMOVAL_VERSION}.  Update the import.",
        DeprecationWarning,
        stacklevel=3,
    )
    sys.modules[old_name] = importlib.import_module(new_name)
