"""
mri_suite.mapping — Quantitative parameter mapping, grouped by technique.

relaxometry     — t1_t2_mapping (T1 / T2 / T1rho / T2rho)
diffusion       — dwi_mapping (ADC, IVIM, DTI, DKI, FWE-DTI), noddi_mapping
perfusion       — asl_mapping, dsc_mapping   (DCE-MRI: mri_suite.dce)
exchange        — mt_mapping (MTR, ihMTR, qMT), cest_mapping
spectroscopy    — mrs_mapping, mrsi_mapping
body            — liver_mapping, pdff_mapping, cardiac_mapping
susceptibility  — qsm_mapping

The old flat paths (e.g. ``mapping.t1_t2_mapping``) still import,
with a DeprecationWarning, until mri-suite 3.0.
"""

from __future__ import annotations

__all__ = [
    "relaxometry",
    "diffusion",
    "perfusion",
    "exchange",
    "spectroscopy",
    "body",
    "susceptibility",
]
