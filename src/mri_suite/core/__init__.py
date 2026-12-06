"""
mri_suite.core — shared infrastructure used by every other subpackage.

core.io          — load/save NIfTI images and JSON sidecars (with provenance)
core.provenance  — version, git commit, inputs and parameters behind each output
core.fitting     — shared vectorised fits (log-linear R2*, Dixon helpers)
core.parallel    — map_voxels: per-voxel fits on all cores
core.species_params — per-species constants (relaxation, ASL, NODDI, templates)
"""

from __future__ import annotations

from mri_suite._version import __version__, get_git_commit
from mri_suite.core.io import (
    ImageGeometry,
    PlacedOrigin,
    image_geometry,
    load_ants,
    load_image,
    load_sidecar,
    save_nifti,
    sidecar_path,
    to_ants,
)
from mri_suite.core.provenance import (
    bids_generated_by,
    build_provenance,
    sha256_file,
    write_provenance_json,
)

__all__ = [
    "__version__",
    "get_git_commit",
    "ImageGeometry",
    "image_geometry",
    "PlacedOrigin",
    "load_ants",
    "load_image",
    "load_sidecar",
    "to_ants",
    "save_nifti",
    "sidecar_path",
    "bids_generated_by",
    "build_provenance",
    "sha256_file",
    "write_provenance_json",
]
