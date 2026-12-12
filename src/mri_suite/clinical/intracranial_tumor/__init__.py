"""
intracranial_tumor.py — Intracranial Tumour MRI Analysis
=========================================================
Quantitative MRI analysis for intracranial tumours, covering the
complete pipeline from multi-parametric map extraction through
response assessment and longitudinal volumetric modelling.

Intended population
-------------------
Primary and secondary brain tumours analysed under current clinical imaging
guidelines: glioblastoma (GBM), lower-grade glioma (LGG), brain metastases,
meningioma, and CNS lymphoma.  The framework is protocol-agnostic — it
consumes parameter maps produced by other suite modules (DCE, DSC, DWI, ASL,
T1/T2 mapping) and synthesises them into a tumour-centric report.

Module overview
---------------

**Sub-region masks** (``TumorMasks``)
    Derive or import the three BraTS sub-regions: enhancing tumour (ET),
    tumour core (TC = ET + necrosis), whole tumour (WT = TC + oedema).
    Also builds a peritumoral oedema-only mask (PTOE = WT − TC) and an
    infiltrative margin mask (IM) from DWI/FLAIR overlap.

**Volumetric response** (``RANOAssessor``)
    RANO (2010) and RANO-BM (2012) 2-D bi-dimensional and 3-D volumetric
    response criteria for primary glioma and brain metastases respectively.
    Produces CR / PR / SD / PD calls at each timepoint.

**Multi-parametric histogram analysis** (``TumorHistogram``)
    Per-sub-region histogram metrics (p10, p25, p50, p75, p90, mean, std,
    skewness, kurtosis) for any continuous parameter map (Ktrans, rCBV,
    ADC, T1, rCBF, etc.).  Supports whole-lesion and hot-spot (top-10%)
    summaries.

**Pseudoprogression classification** (``classify_pseudoprogression``)
    ADC-based and DSC-rCBV-based rules to flag pseudoprogression (PsP)
    versus true tumour progression (TP) after chemo-radiation, based on
    published thresholds (Young et al. 2011, Mangla et al. 2010).

**Tumour growth kinetics** (``TumorGrowthKinetics``)
    Longitudinal volumetric modelling: tumour growth rate constant (TGKR),
    volumetric doubling time (VDT), treatment-induced volume change rate,
    and survival surrogate metrics (early volume change at 6–8 weeks).

**Treatment response summary** (``TumorResponseSummary``)
    Aggregates multi-parametric, multi-timepoint data into a per-subject
    response table.  Bridges to ``study_summary.QuantSummary``.

Physics background
------------------
* **Enhancing tumour** reflects breakdown of the blood-brain barrier (BBB)
  and is quantified by Ktrans (DCE) and rCBV (DSC).  Higher Ktrans/rCBV
  correlates with higher grade and poorer prognosis.
* **ADC** in the enhancing core distinguishes necrosis (high ADC) from
  cellular tumour (low ADC).  ADC < 1.0 × 10⁻³ mm²/s in the WT region
  suggests highly cellular (infiltrative) tissue.
* **Pseudoprogression** after temozolomide + RT produces T1ce enlargement
  within 12 weeks of treatment completion without true tumour growth.
  rCBV < 1.47 (relative to contralateral NAWM) and ADC > 1.24 × 10⁻³
  are published thresholds for PsP.
* **RANO 2010 criteria** use the product of two perpendicular diameters
  of the T1ce lesion plus non-enhancing FLAIR lesion (for LGG) to define
  CR/PR/SD/PD.  Three-dimensional volumetric criteria have higher
  inter-rater reproducibility.

References
----------
Wen PY et al. (2010) "Updated Response Assessment Criteria for High-Grade
    Gliomas: RANO Working Group." J Clin Oncol 28:1963–1972.
Lin NU et al. (2015) "Responses and Relapses in Patients with HER2-Positive
    Breast Cancer Brain Metastases." RANO-BM criteria.  J Clin Oncol.
Young RJ et al. (2011) "Potential Utility of Conventional MRI Signs in
    Diagnosing Pseudoprogression."  J Neurooncol 105:539–545.
Mangla R et al. (2010) "Changes in Relative Cerebral Blood Volume 1 Month
    after Radiation-Temozolomide Therapy Can Help Predict Overall Survival."
    AJNR 31:1534–1541.
Ellingson BM et al. (2017) "Pseudoprogression, Radionecrosis, Inflammation or
    True Tumor Progression?"  CNS Oncol 6:157–170.

Quick start
-----------
::

    from mri_suite.clinical.intracranial_tumor import TumorMasks, RANOAssessor, TumorHistogram

    # 1. Build sub-region masks from a BraTS-style segmentation
    masks = TumorMasks.from_brats_seg("sub01_seg.nii.gz")
    print(f"ET volume: {masks.volume_mm3('ET'):.0f} mm³")
    print(f"WT volume: {masks.volume_mm3('WT'):.0f} mm³")

    # 2. Histogram analysis of DCE Ktrans in each sub-region
    hist = TumorHistogram(
        param_map    = "sub01_Kt.nii.gz",
        masks        = masks,
        param_name   = "Kt",
        param_units  = "min-1",
    )
    df = hist.compute()

    # 3. RANO response assessment
    rano = RANOAssessor(subject_id="sub01", criteria="RANO2010")
    rano.add_timepoint("BL", et_volume_mm3=8500, nonenhancing_mm3=12000)
    rano.add_timepoint("W8", et_volume_mm3=6200, nonenhancing_mm3=9500)
    responses = rano.assess()
    print(responses)    # → [{'timepoint': 'W8', 'response': 'PR', ...}]
"""

from __future__ import annotations

import logging

from .constants import PSEUDOPROG_THRESHOLDS as PSEUDOPROG_THRESHOLDS
from .constants import RANO_MEASURABLE_MIN_MM as RANO_MEASURABLE_MIN_MM
from .constants import RANO_THRESHOLDS as RANO_THRESHOLDS
from .constants import TUMOR_SUBREGION_LABELS as TUMOR_SUBREGION_LABELS
from .masks import TumorHistogram as TumorHistogram
from .masks import TumorMasks as TumorMasks
from .measures import _feret_diameters as _feret_diameters
from .measures import compute_rcbv_ratio as compute_rcbv_ratio
from .measures import diameter_from_mask as diameter_from_mask
from .measures import hotspot_mask as hotspot_mask
from .measures import nawm_reference as nawm_reference
from .measures import volume_from_mask as volume_from_mask
from .response import RANOAssessor as RANOAssessor
from .response import TumorGrowthKinetics as TumorGrowthKinetics
from .response import TumorResponseSummary as TumorResponseSummary
from .response import classify_pseudoprogression as classify_pseudoprogression

logger = logging.getLogger(__name__)

__all__ = [
    # Core classes
    "TumorMasks",
    "RANOAssessor",
    "TumorHistogram",
    "TumorGrowthKinetics",
    "TumorResponseSummary",
    # Stateless helpers
    "classify_pseudoprogression",
    "hotspot_mask",
    "nawm_reference",
    "compute_rcbv_ratio",
    "volume_from_mask",
    "diameter_from_mask",
    # Constants
    "RANO_THRESHOLDS",
    "PSEUDOPROG_THRESHOLDS",
    "TUMOR_SUBREGION_LABELS",
]
