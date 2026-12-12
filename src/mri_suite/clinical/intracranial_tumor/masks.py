"""Tumour sub-region masks and the perfusion histogram built from them."""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy import stats as scipy_stats

from ._common import _load, _save
from .measures import (
    _feret_diameters,
    diameter_from_mask,
    hotspot_mask,
    nawm_reference,
    volume_from_mask,
)

logger = logging.getLogger(__name__)


class TumorMasks:
    """
    Container for BraTS-compatible tumour sub-region masks.

    Sub-regions
    -----------
    ET  : Enhancing tumour (label 1 in BraTS convention)
    TC  : Tumour core = ET + necrosis (label 2; superset of ET)
    WT  : Whole tumour = TC + oedema (label 3; superset of TC)
    PTOE: Peritumoral oedema = WT − TC (derived)
    NEC : Necrosis = TC − ET (derived)

    All masks are stored as boolean arrays with the same spatial
    dimensions.

    Parameters
    ----------
    et, tc, wt : np.ndarray (x,y,z) bool
    spacing : tuple  Voxel spacing in mm (3-element).
    origin  : tuple  Image origin in mm (3-element).
    """

    def __init__(
        self,
        et:      np.ndarray,
        tc:      np.ndarray,
        wt:      np.ndarray,
        spacing: tuple = (1.0, 1.0, 1.0),
        origin:  tuple = (0.0, 0.0, 0.0),
    ) -> None:
        self.ET  = et.astype(bool)
        self.TC  = tc.astype(bool)
        self.WT  = wt.astype(bool)
        self.spacing = tuple(spacing[:3])
        self.origin  = tuple(origin[:3])

    # ── derived sub-regions ────────────────────────────────────────────────

    @property
    def PTOE(self) -> np.ndarray:
        """Peritumoral oedema: WT minus TC."""
        return self.WT & ~self.TC

    @property
    def NEC(self) -> np.ndarray:
        """Necrosis: TC minus ET."""
        return self.TC & ~self.ET

    def get(self, region: str) -> np.ndarray:
        """
        Return the boolean mask for a named region.

        Parameters
        ----------
        region : str  One of 'ET', 'TC', 'WT', 'PTOE', 'NEC'.
        """
        mapping = {
            "ET":   self.ET,
            "TC":   self.TC,
            "WT":   self.WT,
            "PTOE": self.PTOE,
            "NEC":  self.NEC,
        }
        if region not in mapping:
            raise KeyError(
                f"Unknown region '{region}'. Choose from: {list(mapping)}"
            )
        return mapping[region]

    # ── volume / geometry ──────────────────────────────────────────────────

    def volume_mm3(self, region: str = "ET") -> float:
        """Volume of a sub-region in mm³."""
        return volume_from_mask(self.get(region), self.spacing)

    def max_diameter_mm(self, region: str = "ET") -> float:
        """Maximum bounding-box diameter in mm."""
        return diameter_from_mask(self.get(region), self.spacing)

    def bidim_diameters_mm(
        self, region: str = "ET", slice_axis: int = 2,
    ) -> tuple[float, float]:
        """
        RANO in-plane diameters ``(longest, perpendicular)`` in mm.

        For every slice along ``slice_axis`` (axial by default), the
        longest in-plane (Feret) diameter is found and the lesion width
        perpendicular to it is measured.  The slice with the largest
        product is reported, matching the RANO convention of measuring
        on the axial image with the largest cross-section.
        """
        mask = self.get(region)
        best = (0.0, 0.0)
        if not np.any(mask):
            return best
        in_plane = [i for i in range(3) if i != slice_axis]
        sp2 = np.array([float(self.spacing[i]) for i in in_plane])
        for k in np.unique(np.argwhere(mask)[:, slice_axis]):
            sl = np.take(mask, k, axis=slice_axis)
            ld, pd = _feret_diameters(np.argwhere(sl), sp2)
            if ld * pd > best[0] * best[1]:
                best = (ld, pd)
        return best

    def bidim_product_mm2(self, region: str = "ET", slice_axis: int = 2) -> float:
        """
        Bi-dimensional product (longest × perpendicular in-plane
        diameter, mm²) per RANO; see :meth:`bidim_diameters_mm`.
        """
        ld, pd = self.bidim_diameters_mm(region, slice_axis)
        return ld * pd

    def longest_diameter_mm(self, region: str = "ET", slice_axis: int = 2) -> float:
        """Longest in-plane diameter (mm), as used by RANO-BM."""
        mask = self.get(region)
        if not np.any(mask):
            return 0.0
        in_plane = [i for i in range(3) if i != slice_axis]
        sp2 = np.array([float(self.spacing[i]) for i in in_plane])
        return max(
            _feret_diameters(np.argwhere(np.take(mask, k, axis=slice_axis)), sp2)[0]
            for k in np.unique(np.argwhere(mask)[:, slice_axis])
        )

    def summary(self) -> dict[str, float]:
        """Return a dict of volumes and diameters for all sub-regions."""
        result = {}
        for region in ["ET", "TC", "WT", "PTOE", "NEC"]:
            result[f"vol_mm3_{region}"]        = self.volume_mm3(region)
            result[f"max_diam_mm_{region}"]    = self.max_diameter_mm(region)
        ld, pd = self.bidim_diameters_mm("ET")
        result["longest_diam_mm_ET"]   = ld
        result["perp_diam_mm_ET"]      = pd
        result["bidim_product_mm2_ET"] = ld * pd
        result["bidim_product_mm2_WT"] = self.bidim_product_mm2("WT")
        return result

    # ── constructors ──────────────────────────────────────────────────────

    @classmethod
    def from_brats_seg(
        cls, seg_path: str, convention: str = "auto",
    ) -> TumorMasks:
        """
        Build TumorMasks from a BraTS integer segmentation NIfTI.

        Label conventions
        -----------------
        ``'brats2021'`` (BraTS 2017–2021): 1 = NCR/NET, 2 = ED, 4 = ET
        ``'brats2023'`` (BraTS 2023+):     1 = NCR,     2 = ED, 3 = ET

        In both, TC = NCR ∪ ET and WT = NCR ∪ ED ∪ ET.

        ``convention='auto'`` picks ``'brats2021'`` when label 4 is present
        and ``'brats2023'`` when label 3 is present.  With only labels 1/2
        both conventions agree (no ET).  Pass the convention explicitly
        when it is known.

        Parameters
        ----------
        seg_path   : str  Path to integer-label NIfTI.
        convention : str  'auto', 'brats2021' or 'brats2023'.
        """
        _, seg, sp, or_ = _load(seg_path)
        seg = np.rint(seg).astype(int)
        labels = set(np.unique(seg).tolist()) - {0}

        if convention == "auto":
            if 4 in labels and 3 in labels:
                raise ValueError(
                    "Segmentation contains both labels 3 and 4; "
                    "pass convention='brats2021' or 'brats2023'."
                )
            convention = "brats2021" if 4 in labels else "brats2023"
        if convention not in ("brats2021", "brats2023"):
            raise ValueError(
                f"Unknown convention '{convention}'; "
                "use 'auto', 'brats2021' or 'brats2023'."
            )
        et_label = 4 if convention == "brats2021" else 3
        unexpected = labels - {1, 2, et_label}
        if unexpected:
            raise ValueError(
                f"Labels {sorted(unexpected)} are not part of the "
                f"{convention} convention (1, 2, {et_label})."
            )

        et = seg == et_label
        ncr = seg == 1
        tc = ncr | et
        wt = tc | (seg == 2)
        return cls(et=et, tc=tc, wt=wt, spacing=sp, origin=or_)

    @classmethod
    def from_arrays(
        cls,
        et:      np.ndarray,
        tc:      np.ndarray | None = None,
        wt:      np.ndarray | None = None,
        spacing: tuple = (1.0, 1.0, 1.0),
        origin:  tuple = (0.0, 0.0, 0.0),
    ) -> TumorMasks:
        """
        Build TumorMasks from boolean arrays.

        If only ``et`` is provided, ``tc`` and ``wt`` default to ``et``.
        Useful when you have only an enhancing tumour mask from a manual
        segmentation.
        """
        if tc is None:
            tc = et.copy()
        if wt is None:
            wt = et.copy()
        return cls(et=et, tc=tc, wt=wt, spacing=spacing, origin=origin)

    @classmethod
    def from_threshold(
        cls,
        t1ce_image:  str,
        flair_image: str | None = None,
        brain_mask:  str | None = None,
        et_sigma:    float = 2.5,
        wt_sigma:    float = 2.0,
        spacing:     tuple | None = None,
    ) -> TumorMasks:
        """
        Threshold-based tumour mask without deep-learning segmentation.

        Used when antspynet is unavailable or for quick QC.

        Algorithm
        ---------
        1. ET mask: T1ce voxels > (NAWM mean + et_sigma × NAWM std).
           NAWM is estimated as the central 50th percentile of brain voxels
           (excluding the top and bottom 25%).
        2. WT mask (if FLAIR provided): FLAIR voxels > (NAWM + wt_sigma × std).
        3. TC mask: dilation of ET by 2 mm to include necrotic core.

        Parameters
        ----------
        t1ce_image  : str   T1 post-contrast image (required).
        flair_image : str or None   FLAIR image for oedema segmentation.
        brain_mask  : str or None   Binary brain mask (improves thresholding).
        et_sigma    : float         Threshold multiplier for ET.
        wt_sigma    : float         Threshold multiplier for WT.
        spacing     : tuple or None If None, read from t1ce_image.
        """
        _, t1ce, sp, or_ = _load(t1ce_image)
        if spacing is not None:
            sp = tuple(spacing[:3])

        # Brain mask
        if brain_mask is not None:
            _, bm, _, _ = _load(brain_mask)
            brain = bm.astype(bool)
        else:
            brain = t1ce > np.percentile(t1ce[t1ce > 0], 5)

        # NAWM reference: voxels between 25th and 75th percentile of brain signal
        brain_vals = t1ce[brain]
        brain_vals = brain_vals[brain_vals > 0]  # exclude background zeros
        if len(brain_vals) < 10:
            raise ValueError(
                "from_threshold: brain mask contains too few non-zero voxels. "
                "Supply a brain_mask or check that t1ce_image is skull-stripped."
            )
        q25, q75   = np.percentile(brain_vals, [25, 75])
        nawm_vals  = brain_vals[(brain_vals >= q25) & (brain_vals <= q75)]
        nawm_vals  = nawm_vals[nawm_vals > 0]
        if len(nawm_vals) == 0:
            nawm_vals = brain_vals
        nawm_mean  = float(nawm_vals.mean())
        nawm_std   = float(nawm_vals.std()) + 1e-6

        # ET: hyper-intense on T1ce
        et_thresh = nawm_mean + et_sigma * nawm_std
        et = brain & (t1ce >= et_thresh)
        # Remove very small clusters (< 5 voxels)
        labeled, n_labels = ndimage.label(et)
        for lbl in range(1, n_labels + 1):
            if (labeled == lbl).sum() < 5:
                et[labeled == lbl] = False

        # TC: dilate ET by ~2 mm to include surrounding necrosis
        vox_mm = float(np.mean(sp[:3]))
        dil_vox = max(1, round(2.0 / vox_mm))
        struct  = ndimage.generate_binary_structure(3, 1)
        tc = ndimage.binary_dilation(et, structure=struct, iterations=dil_vox)
        tc &= brain

        # WT: FLAIR-based or TC dilation
        if flair_image is not None:
            _, flair, _, _ = _load(flair_image)
            flair_vals = flair[brain]
            fq25, fq75 = np.percentile(flair_vals, [25, 75])
            fnawm_vals = flair_vals[(flair_vals >= fq25) & (flair_vals <= fq75)]
            fnawm_mean = float(fnawm_vals.mean())
            fnawm_std  = float(fnawm_vals.std()) + 1e-6
            wt_thresh  = fnawm_mean + wt_sigma * fnawm_std
            wt = brain & (flair >= wt_thresh)
            wt = wt | tc   # whole tumour is superset of TC
        else:
            # Fall back: dilate TC by additional 5 mm
            dil2 = max(1, round(5.0 / vox_mm))
            wt   = ndimage.binary_dilation(tc, structure=struct, iterations=dil2)
            wt  &= brain

        return cls(et=et, tc=tc, wt=wt, spacing=sp, origin=or_)

    def save(self, outdir: str, prefix: str = "tumor") -> dict[str, str]:
        """
        Save all sub-region masks as NIfTI files.

        Returns
        -------
        dict {region: path}
        """
        os.makedirs(outdir, exist_ok=True)
        paths = {}
        for region in ["ET", "TC", "WT", "PTOE", "NEC"]:
            arr  = self.get(region).astype(np.float32)
            path = str(Path(outdir) / f"{prefix}_{region}.nii.gz")
            _save(arr, self.spacing, self.origin, path,
                  meta={"region": region, "volume_mm3": self.volume_mm3(region)})
            paths[region] = path
        logger.info(f"[TumorMasks] Saved to {outdir}")
        return paths

    def __repr__(self) -> str:
        vols = {r: f"{self.volume_mm3(r):.0f}" for r in ["ET", "TC", "WT"]}
        return (
            f"TumorMasks("
            f"ET={vols['ET']} mm³, TC={vols['TC']} mm³, WT={vols['WT']} mm³)"
        )

# ============================================================================
# TumorHistogram
# ============================================================================

class TumorHistogram:
    """
    Per-sub-region histogram analysis of a continuous parameter map.

    Computes percentile-based, shape, and hotspot statistics for each
    tumour sub-region (ET, TC, WT, PTOE, NEC) and optionally for a
    user-defined reference region (e.g. contralateral NAWM).

    Parameters
    ----------
    param_map  : str or np.ndarray  Parameter map (NIfTI path or array).
    masks      : TumorMasks          Sub-region masks.
    param_name : str                 Parameter label (used in output CSV).
    param_units: str                 Units string (used in output CSV).
    nawm_mask  : np.ndarray or None  NAWM mask for ratio computation.
    """

    REGIONS = ["ET", "TC", "WT", "PTOE", "NEC"]

    def __init__(
        self,
        param_map:   str | np.ndarray,
        masks:       TumorMasks,
        param_name:  str = "param",
        param_units: str = "",
        nawm_mask:   np.ndarray | None = None,
    ) -> None:
        if isinstance(param_map, str):
            _, arr, _, _ = _load(param_map)
            self.param_arr = arr.astype(np.float32)
        else:
            self.param_arr = np.asarray(param_map, dtype=np.float32)

        self.masks       = masks
        self.param_name  = param_name
        self.param_units = param_units
        self.nawm_mask   = nawm_mask

    def _region_stats(self, region: str) -> dict[str, float]:
        """Compute histogram statistics for one sub-region."""
        mask = self.masks.get(region)
        vals = self.param_arr[mask]
        vals = vals[np.isfinite(vals)]

        if len(vals) < 5:
            nan = float("nan")
            return {
                "n_voxels": len(vals), "mean": nan, "median": nan,
                "std": nan, "p10": nan, "p25": nan, "p75": nan,
                "p90": nan, "skewness": nan, "kurtosis": nan,
                "hotspot_mean": nan, "hotspot_p90": nan,
                "volume_mm3": self.masks.volume_mm3(region),
            }

        hs_mask  = hotspot_mask(self.param_arr, mask, percentile=90.0)
        hs_vals  = self.param_arr[hs_mask]
        hs_vals  = hs_vals[np.isfinite(hs_vals)]

        return {
            "n_voxels":    len(vals),
            "volume_mm3":  self.masks.volume_mm3(region),
            "mean":        float(np.mean(vals)),
            "median":      float(np.median(vals)),
            "std":         float(np.std(vals)),
            "p10":         float(np.percentile(vals, 10)),
            "p25":         float(np.percentile(vals, 25)),
            "p75":         float(np.percentile(vals, 75)),
            "p90":         float(np.percentile(vals, 90)),
            "skewness":    float(scipy_stats.skew(vals)),
            "kurtosis":    float(scipy_stats.kurtosis(vals)),
            "hotspot_mean": float(np.mean(hs_vals)) if len(hs_vals) else float("nan"),
            "hotspot_p90":  float(np.percentile(hs_vals, 90)) if len(hs_vals) else float("nan"),
        }

    def compute(
        self,
        regions:    list[str] | None = None,
        normalise:  bool = False,
    ) -> list[dict]:
        """
        Compute histogram statistics for all (or selected) sub-regions.

        Parameters
        ----------
        regions : list of str or None
            Sub-regions to process.  Default: all five (ET, TC, WT, PTOE, NEC).
        normalise : bool
            If True and ``nawm_mask`` was provided, also compute
            ratio-to-NAWM for mean and hotspot_mean.

        Returns
        -------
        list of dicts — one per sub-region, containing all histogram metrics.
        """
        if regions is None:
            regions = self.REGIONS

        nawm_ref = None
        if normalise and self.nawm_mask is not None:
            nawm_ref = nawm_reference(self.param_arr, self.nawm_mask)

        rows = []
        for region in regions:
            row: dict[str, Any] = {"param": self.param_name, "units": self.param_units,
                                   "region": region}
            row.update(self._region_stats(region))
            if nawm_ref is not None and np.isfinite(nawm_ref) and nawm_ref != 0:
                row["mean_ratio_nawm"]     = row["mean"] / nawm_ref
                row["hotspot_mean_ratio"]  = row["hotspot_mean"] / nawm_ref
            rows.append(row)

        logger.info(
            f"[TumorHistogram] {self.param_name}: "
            f"{len(rows)} sub-regions processed"
        )
        return rows

    def save_csv(self, outfile: str, regions: list[str] | None = None) -> str:
        """Write histogram table to CSV and return the path."""
        rows = self.compute(regions=regions)
        if not rows:
            return outfile
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        with open(outfile, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"[TumorHistogram] CSV → {outfile}")
        return outfile
