"""
pydce — DCE-MRI pharmacokinetic analysis toolkit.

Public API
----------
    from mri_suite.dce import DCE, DCEResult, DCEImage, VFAImage, NIfTIMask
    from mri_suite.dce import init_params, get_relaxivity
    from mri_suite.dce import StudySummary, fit_aif
    from mri_suite.dce.models import MODEL_TOFTS, MODEL_TOFTS_EXTENDED, MODEL_PATLAK, MODEL_2CXM
    from mri_suite.dce.qc import (check_t1_map, recirculation_index,
                           annotate_exchange_regime, erode_roi_mask)
"""

from mri_suite.dce.aif_fitting import fit_aif
from mri_suite.dce.classes import DCE, DCEImage, DCEResult, NIfTIMask, VFAImage
from mri_suite.dce.params import get_relaxivity, init_params
from mri_suite.dce.qc import (
    annotate_exchange_regime,
    check_frame_duration,
    check_t1_map,
    erode_roi_mask,
    recirculation_index,
)
from mri_suite.dce.summary import StudySummary

__all__ = [
    # Core pipeline
    "DCE",
    "DCEResult",
    "DCEImage",
    "VFAImage",
    "NIfTIMask",
    # Parameters
    "init_params",
    "get_relaxivity",
    # Study-level
    "StudySummary",
    # AIF fitting
    "fit_aif",
    # QC
    "check_frame_duration",
    "check_t1_map",
    "recirculation_index",
    "annotate_exchange_regime",
    "erode_roi_mask",
]
