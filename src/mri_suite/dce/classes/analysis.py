"""The DCE analysis driver: loading, conversion to concentration, fitting and output."""

import logging
from os.path import exists

import numpy as np

from mri_suite.dce import aif as aif
from mri_suite.dce.corrections import (
    load_b1_map,
)
from mri_suite.dce.dce import (
    calculate_iaugcbn,
    calculate_iaugcbn_bins,
)
from mri_suite.dce.fitting import (
    calculate_chisq,
    calculate_kt_ve_correlation,
    calculate_r2,
    estimate_noise_sigma,
    fit,
    select_model_aic,
)
from mri_suite.dce.models import MODEL_2CXM, MODEL_PATLAK, MODEL_TOFTS, MODEL_TOFTS_EXTENDED
from mri_suite.dce.params import init_params
from mri_suite.dce.qc import (
    annotate_exchange_regime,
    check_frame_duration,
    check_t1_map,
    erode_roi_mask,
    recirculation_index,
)
from mri_suite.dce.util import (
    determine_contrast_timepoint,
    dictmerge,
)

from ._common import _PROPAGATE_TAGS, _generate_uid, _t1_seconds
from .images import DCEImage, NIfTIMask, VFAImage
from .result import DCEResult

logger = logging.getLogger(__name__)


class DCE:
    """
    Top-level orchestrator for a DCE-MRI analysis run.

    Responsibilities
    ----------------
    1. Load and validate DCE and VFA image series.
    2. Load optional ROI and IDIF masks.
    3. Coordinate motion correction, T1 mapping, and signal-to-
       concentration conversion.
    4. Build the AIF (population model or image-derived).
    5. Call the per-voxel pharmacokinetic fitting loop.
    6. Assemble output maps and return a DCEResult.

    Parameters
    ----------
    dce : str or DCEImage
        Path to the 4-D DCE series (DICOM directory or NIfTI), or a
        pre-constructed DCEImage object.
    vfa : str, list, VFAImage, or None
        Path(s) to the VFA series for T1 mapping, or a pre-constructed
        VFAImage.  Required unless ``params["FixedT1"]["enabled"]`` is True.
    params : dict
        Analysis parameters.  Start from init_params() and override as
        needed.  All keys and their defaults are defined in params.py.
    """

    def __init__(self, dce, vfa=None, params=None, **kwargs):
        self.params = dictmerge(init_params(), params or {})
        # Handle DCE input
        if isinstance(dce, str) or isinstance(dce, list):
            self.DCE = self.__read_dce(dce)
        elif isinstance(dce, DCEImage):
            self.DCE = dce
        else:
            raise TypeError(
                "`dce` input is of unrecognized type. Input must be either a path (str) or a DCEImage instance"
            )

        # Override FrameDuration (if provided)
        if self.params["FrameDuration"] is not None:
            self.DCE.FrameDuration = self.params["FrameDuration"]

        # Check for Fixed T1
        if vfa is not None:
            if type(vfa) is str or isinstance(vfa, list):
                self.VFA = self.__read_vfa(vfa)
            elif isinstance(vfa, VFAImage):
                self.VFA = vfa
            else:
                raise TypeError(
                    "`vfa` input is of unrecognized type. Input must be either a path (str) or a VFAImage instance"
                )
        else:
            if not self.params["FixedT1"]["enabled"]:
                raise ValueError("FixedT1 is disabled, but no VFA series provided!")
            self.VFA = None
        # Read ROIs (if provided)
        self.ROI = self.__read_rois() if self.params["ROI"]["enabled"] else None
        # Read IDIF (if provided)
        self.IDIF = self.__read_idif() if self.params["IDIF"]["enabled"] else None
        return

    def generate_fixedt1_map(self):
        """
        Generate a T10 map, given Fixed T1 values

        Returns
        -------
        t10 : np.array
            Fixed T1 map in seconds (FixedT1 values > 20 are read as ms)
        """
        t10 = np.ones(self.DCE.array.shape[:-1]) * _t1_seconds(self.params["FixedT1"]["Tissue"])
        if self.params["IDIF"]["enabled"]:
            mask = self.IDIF.get_mask()
            t10[mask] = _t1_seconds(self.params["FixedT1"]["IDIF"])
        return t10

    def __read_vfa(self, vfafile):
        """
        Read in variable flip angle series, optionally registering
        flip-angle volumes to correct inter-scan motion.
        """
        reg_cfg = self.params.get("VFARegistration", {})
        return VFAImage.from_file(
            vfafile,
            register=reg_cfg.get("enabled", False),
            type_of_transform=reg_cfg.get("type_of_transform", "Rigid"),
        )

    def __read_dce(self, dcefile):
        """
        Read in DCE series

        Parameters
        ----------
        dcefile : str
            Path to DCE image file(s)
        """
        return DCEImage.from_file(dcefile)

    def __read_rois(self):
        """
        Read in ROI mask from a NIfTI file.
        """
        if not exists(self.params["ROI"]["file"]):
            raise FileNotFoundError("ROI file not found: {}".format(self.params["ROI"]["file"]))
        label = self.params["ROI"].get("label", None)
        roi = NIfTIMask.from_file(self.params["ROI"]["file"], label=label)
        # Check shape matches DCE spatial dims
        rsz = roi.array.shape
        dsz = self.DCE.array.shape[:-1]
        if rsz != dsz:
            raise RuntimeError(f"ROI dimensions {rsz} do not match DCE image dimensions {dsz}")
        return roi

    def __read_idif(self):
        """
        Read in IDIF mask from a NIfTI file.
        """
        if not exists(self.params["IDIF"]["file"]):
            raise FileNotFoundError("IDIF file not found: {}".format(self.params["IDIF"]["file"]))
        label = self.params["IDIF"].get("label", None)
        roi = NIfTIMask.from_file(self.params["IDIF"]["file"], label=label)
        # Check shape matches DCE spatial dims
        rsz = roi.array.shape
        dsz = self.DCE.array.shape[:-1]
        if rsz != dsz:
            raise RuntimeError(f"IDIF dimensions {rsz} do not match DCE image dimensions {dsz}")
        return roi

    def __get_model(self):
        """
        Return the lmfit Model object for the selected kinetic model.

        Supported values of params['Model']
        ------------------------------------
        'Standard'  — Two-parameter Tofts: Ktrans, ve
        'Extended'  — Three-parameter extended Tofts: Ktrans, ve, vp
        'Patlak'    — Two-parameter Patlak (flow-limited / irreversible uptake): Ki, Vp
        '2CXM'      — Four-parameter Two-Compartment Exchange: F, PS, ve, vp
        """
        m = self.params["Model"]
        if m == "Standard":
            return MODEL_TOFTS
        elif m == "Extended":
            return MODEL_TOFTS_EXTENDED
        elif m == "Patlak":
            return MODEL_PATLAK
        elif m == "2CXM":
            return MODEL_2CXM
        else:
            raise ValueError(
                f"Model '{m}' not recognized. "
                "Choose from: 'Standard', 'Extended', 'Patlak', '2CXM'."
            )

    def calculate_modelled_aif(self, t):
        """
        Calculate a modelled arterial/vascular input function
        """
        if isinstance(self.params["AIF"], np.ndarray):
            # Validate that the AIF length matches the time vector
            aif_arr = self.params["AIF"]
            if hasattr(self.inputs, "t") and self.inputs.t is not None:
                if len(aif_arr) != len(self.inputs.t):
                    raise ValueError(
                        f"AIF length ({len(aif_arr)}) does not match "
                        f"the time vector length ({len(self.inputs.t)}). "
                        "Supply an AIF with one value per DCE timepoint."
                    )
            return aif_arr
        elif isinstance(self.params["AIF"], str):
            name = self.params["AIF"]
            cidx = self.params["PreContrastIndex"]
            if name == "Parker":
                # Parker's t = 0 is bolus arrival: anchor it at the last
                # pre-contrast frame.  The curve is already ~0.06 mM at its
                # t = 0, so keep it zero up to and including that frame or
                # contrast leaks into the baseline.
                t0 = t[cidx] if cidx is not None else t[0]
                cb = aif.population_aif(np.clip(t - t0, 0.0, None) / 60.0)
                cb = np.where(t > t0, cb, 0.0)
                return cb / (1 - self.params["Hematocrit"])
            # NOTE: Checkley, Yankeelov, and Beaumont models are *plasma* models (not blood)
            # so we don't need to do the Hematocrit correction that we do for the Parker model
            elif name == "Checkley":
                return aif.checkley(t / 60, cidx)
            elif name == "Yankeelov":
                return aif.yankeelov(t / 60, cidx)
            # Bi-exponential fitted AIF — pass AIFParams dict from fit_aif()
            elif name == "BiExp":
                ap = self.params.get("AIFParams", {})
                from mri_suite.dce.models import aif as _biexp

                return _biexp(
                    t, t0=ap["t0"], d=ap["d"], a1=ap["a1"], m1=ap["m1"], a2=ap["a2"], m2=ap["m2"]
                )
            else:
                raise ValueError(f"AIF model name '{name}' is not recognized")
        else:
            raise TypeError("AIF parameter is not the correct type (must be str or np.array)")

    def convert(self, contrast_tp=None):
        """
        Convert DCE image from signal intensity to [Gd]

        Parameters
        ----------
        contrast_tp : int
            Index of the last pre-contrast timepoint
        """
        if self.params["FixedT1"]["enabled"]:
            R10 = 1 / self.generate_fixedt1_map()
        else:
            # Load B1 map if configured
            b1_cfg = self.params.get("B1Correction", {})
            b1_map = None
            if b1_cfg.get("enabled", False):
                if b1_cfg.get("file", ""):
                    b1_map = load_b1_map(b1_cfg["file"])
                else:
                    b1_map = float(b1_cfg.get("scale", 1.0))

            # RF spoiling correction
            rf_cfg = self.params.get("RFSpoilingCorrection", {})
            phi0 = float(rf_cfg.get("phi0_deg", 117.0)) if rf_cfg.get("enabled", False) else None

            vfa_result = self.VFA.convert(
                b1_map=b1_map,
                rf_spoiling_phi0_deg=phi0,
            )
            R10 = vfa_result.R1

            # ── T1 map QC ────────────────────────────────────────────────
            t1_qc_cfg = self.params.get("T1QC", {})
            if t1_qc_cfg.get("enabled", True):
                # R10 is in s⁻¹; convert to ms for the physiological check
                with np.errstate(divide="ignore", invalid="ignore"):
                    t1_ms = np.where(R10 > 0, 1000.0 / R10, 0.0)
                check_t1_map(
                    t1_ms,
                    t1_min_ms=t1_qc_cfg.get("t1_min_ms", 100.0),
                    t1_max_ms=t1_qc_cfg.get("t1_max_ms", 5000.0),
                )

        dce = self.DCE.convert(
            1 / R10,
            contrast_tp=contrast_tp,
            roi_mask=self.ROI.get_mask() if self.params["ROI"]["enabled"] else None,
            idif_mask=self.IDIF.get_mask() if self.params["IDIF"]["enabled"] else None,
            hct=self.params["Hematocrit"],
            r=self.params["Relaxivity"],
        )
        return R10, dce

    def run(self, contrast_tp=None, iaugcbn_bins=None, **kwargs):
        """
        Run DCE analysis and return a DCEResult.

        Parameters
        ----------
        contrast_tp : int or None
            Index of the last pre-contrast timepoint.  Auto-detected
            from the DCE signal curve if not provided.
        iaugcbn_bins : list of (float, float) or None
            Optional list of (ti, tf) time windows in seconds for binned
            IAUGCbn computation.  E.g. [(0, 30), (30, 60), (60, 90)].
        **kwargs
            Additional keyword arguments forwarded to pydce.fitting.fit().

        Returns
        -------
        result : DCEResult
            Object containing parameter maps, CI maps, inputs, and header.
            Maps always include: Kt (min⁻¹), ve, kep (min⁻¹), ChiSq,
            R2, IAUGCBN, KtveCondMask.  Extended Tofts adds vp.
            Delay fitting adds tau (s). Binned IAUGCBN adds one map per bin.
        """
        # Allocate outputs
        maps = {}
        ci_maps = {}
        # If a pre-contrast timepoint index is not provided, use the value from the parameters
        if contrast_tp is None:
            if self.params["PreContrastIndex"] is None:
                contrast_tp, _, _ = determine_contrast_timepoint(self.DCE.array, plot=False)
                self.params["PreContrastIndex"] = contrast_tp
                logger.info(f"Pre-contrast index: {contrast_tp}")
            else:
                contrast_tp = self.params["PreContrastIndex"]
        contrast_tp = int(contrast_tp)
        if not 0 <= contrast_tp < self.DCE.array.shape[-1] - 1:
            raise ValueError(
                f"Pre-contrast index {contrast_tp} is out of range: it must "
                "point at the last baseline frame (0 ≤ index < n_frames − 1)."
            )
        # Model AIFs (Parker, Checkley, Yankeelov) read the index from params
        self.params["PreContrastIndex"] = contrast_tp
        if self.DCE.FrameDuration is None:
            raise ValueError('FrameDuration is unknown: set params["FrameDuration"] (s).')

        # Motion correct (if not performed)
        if self.params["MotionCorrection"]["enabled"] and not self.DCE.motion_corrected:
            self.DCE.motion_correct(**self.params["MotionCorrection"]["kwargs"])

        # Generate time vector: cumsum of constant frame duration, zero-based
        t = (
            np.cumsum(np.tile(self.DCE.FrameDuration, (self.DCE.array.shape[-1],)))
            - self.DCE.FrameDuration
        )

        # ── Temporal resolution QC ───────────────────────────────────────
        check_frame_duration(
            self.DCE.FrameDuration,
            idif_enabled=self.params["IDIF"]["enabled"],
        )

        R10, dce = self.convert(contrast_tp=contrast_tp)

        # ── Mask indexing setup ───────────────────────────────────────────
        # DCEImage.convert returns Conc as a 1-D voxel array indexed over
        # the *union* of the ROI and IDIF masks (full_mask).  We need to
        # recover the tissue voxels (roi_mask) and IDIF voxels (idif_mask)
        # as boolean indices *into that already-masked array*, which requires
        # the two-stage indexing: arr[mask_A[full_mask]] selects from the
        # already-compacted array only those entries where mask_A is True.
        mask_size = (np.prod(self.DCE.array.shape[:-1]),)  # (N_voxels,)
        full_mask = np.zeros(mask_size, dtype=bool)

        # Tissue ROI: voxels that will be fitted
        if self.params["ROI"]["enabled"]:
            roi_mask = self.ROI.get_mask().reshape(mask_size)
        else:
            roi_mask = np.ones(mask_size, dtype=bool)  # fit everything
        full_mask = full_mask | roi_mask

        # ── Build AIF ────────────────────────────────────────────────────
        if self.params["IDIF"]["enabled"]:
            # IDIF voxels are also included in the conversion (full_mask)
            # so their concentrations are available in dce.Conc
            idif_mask = self.IDIF.get_mask().reshape(mask_size)
            full_mask = full_mask | idif_mask
            # Average concentration across all IDIF voxels to form Cp(t)
            Cp = np.nanmean(dce.Conc[idif_mask[full_mask], :], axis=0)
        else:
            # Use a population or bi-exponential model AIF
            Cp = self.calculate_modelled_aif(t)

        # ── AIF recirculation check ──────────────────────────────────────
        _recirc = recirculation_index(Cp, t, contrast_tp)

        # Tissue concentration matrix: one row per ROI voxel
        Ct = dce.Conc[roi_mask[full_mask], :]

        # ── Optional ROI erosion (partial volume mitigation) ────────────
        ero_cfg = self.params.get("ROIErosion", {})
        if ero_cfg.get("enabled", False):
            # Erode the 3-D mask and rebuild the 1-D roi_mask and Ct
            roi_3d_eroded = erode_roi_mask(
                self.ROI.get_mask()
                if self.params["ROI"]["enabled"]
                else np.ones(self.DCE.array.shape[:-1], dtype=bool),
                erosion_voxels=ero_cfg.get("erosion_voxels", 1),
            )
            roi_mask_eroded = roi_3d_eroded.reshape(mask_size)
            # Re-extract Ct from the eroded mask
            Ct = dce.Conc[roi_mask_eroded[full_mask], :]
            roi_mask = roi_mask_eroded  # use eroded mask for map building

        # Get model
        model = self.__get_model()
        # ── Noise sigma for chi-squared normalisation ────────────────────
        # Estimated from the baseline concentration (same units as Ct);
        # frames 0..contrast_tp inclusive are pre-contrast.
        noise_sigma_roi = estimate_noise_sigma(Ct, contrast_tp + 1)
        # Patlak integrates the AIF from the last baseline frame
        model_kwargs = {"contrast_index": contrast_tp} if self.params["Model"] == "Patlak" else {}

        # ── Fitting options from params ───────────────────────────────────
        si_cfg = self.params.get("SpatialInit", {})
        bd_cfg = self.params.get("BolusDelay", {})
        ret_cfg = self.params.get("FitRetry", {})

        # Convert time to minutes for Tofts model (models.py convention)
        t_min = t / 60.0

        # Where the rows of Ct are in the volume (the fitted ROI voxels)
        fit_mask = (roi_mask & full_mask).reshape(self.DCE.array.shape[:3])

        # Let's fit!
        res, res_ci = fit(
            model,
            t_min,
            Cp,
            Ct,
            spatial_shape=self.DCE.array.shape[:3],
            spatial_init=si_cfg.get("enabled", False),
            spatial_init_smooth=si_cfg.get("smooth_fwhm_vox", 2.0),
            voxel_mask=fit_mask,
            fit_delay=bd_cfg.get("enabled", False),
            delay_max_s=bd_cfg.get("tau_max_s", 30.0),
            fit_retry=ret_cfg.get("enabled", True),
            retry_bound_scale=ret_cfg.get("bound_scale", 5.0),
            **model_kwargs,
            **kwargs,
        )

        # Calculate the chi-squared metric (noise-normalised)
        chisq = calculate_chisq(
            model, t_min, Cp, Ct, noise_sigma=noise_sigma_roi, model_kwargs=model_kwargs, **res
        )

        # ── AIC-based model selection (optional) ─────────────────────────
        _aic_result = None
        ms_cfg = self.params.get("ModelSelection", {})
        if ms_cfg.get("enabled", False) and self.params["Model"] == "Standard":
            # Fit the Extended Tofts model as well, then compare AIC per voxel
            res_ext, res_ci_ext = fit(
                MODEL_TOFTS_EXTENDED,
                t_min,
                Cp,
                Ct,
                spatial_shape=self.DCE.array.shape[:3],
                spatial_init=si_cfg.get("enabled", False),
                spatial_init_smooth=si_cfg.get("smooth_fwhm_vox", 2.0),
                voxel_mask=fit_mask,
                fit_delay=bd_cfg.get("enabled", False),
                delay_max_s=bd_cfg.get("tau_max_s", 30.0),
                fit_retry=ret_cfg.get("enabled", True),
                retry_bound_scale=ret_cfg.get("bound_scale", 5.0),
            )
            _aic_result = select_model_aic(
                t_min,
                Cp,
                Ct,
                res_standard=res,
                res_extended=res_ext,
                model_standard=MODEL_TOFTS,
                model_extended=MODEL_TOFTS_EXTENDED,
            )
            # Replace res/res_ci with the per-voxel selected parameters
            res = _aic_result["selected_params"]
            res_ci = {
                k: np.where(
                    _aic_result["selected"].astype(bool),
                    res_ci_ext.get(k, np.zeros(Ct.shape[0])),
                    res_ci.get(k, np.zeros(Ct.shape[0])),
                )
                for k in set(list(res_ci.keys()) + list(res_ci_ext.keys()))
            }

        # Calculate IAUGCBN (single window, always computed)
        iaugcbn = calculate_iaugcbn(t, Cp, Ct, contrast_index=contrast_tp)

        # Calculate binned IAUGCBN (optional)
        if iaugcbn_bins is not None:
            _bin_values, _bin_labels = calculate_iaugcbn_bins(
                t,
                Cp,
                Ct,
                bins=iaugcbn_bins,
                contrast_index=contrast_tp,
            )
        else:
            _bin_values, _bin_labels = None, []

        # ── Scatter fitted values back into full spatial volume ───────────
        # fit() returns 1-D arrays of length N_roi_voxels.  We embed each
        # into a zero-initialised full-volume array and reshape to (x,y,z).
        # Non-ROI voxels remain zero, which is visually distinct from a
        # failed fit (NaN) when loading in a viewer.
        omap_size = self.DCE.array.shape[:-1]  # (x, y, z)
        for param, vals in res.items():
            maps[param] = np.zeros(mask_size, dtype=vals.dtype)
            maps[param][roi_mask] = vals
            maps[param] = maps[param].reshape(omap_size)
        for param, vals in res_ci.items():
            ci_maps[param] = np.zeros(mask_size, dtype=vals.dtype)
            ci_maps[param][roi_mask] = res_ci[param]
            ci_maps[param] = ci_maps[param].reshape(omap_size)

        # Kt is already in min^-1 (fit() received t in minutes)

        # Add chi-squared
        maps["ChiSq"] = np.zeros(mask_size, dtype=chisq.dtype)
        maps["ChiSq"][roi_mask] = chisq
        maps["ChiSq"] = maps["ChiSq"].reshape(omap_size)

        # Add IAUGCBN
        maps["IAUGCBN"] = np.zeros(mask_size, dtype=iaugcbn.dtype)
        maps["IAUGCBN"][roi_mask] = iaugcbn
        maps["IAUGCBN"] = maps["IAUGCBN"].reshape(omap_size)

        # Add binned IAUGCBN maps (one entry per bin, named by label)
        if _bin_values is not None:
            for b, label in enumerate(_bin_labels):
                bmap = np.zeros(mask_size, dtype=np.float64)
                bmap[roi_mask] = _bin_values[:, b]
                maps[label] = bmap.reshape(omap_size)

        # Add kep (Tofts-family models only)
        if "Kt" in maps and "ve" in maps:
            with np.errstate(divide="ignore", invalid="ignore"):
                maps["kep"] = np.where(maps["ve"] > 0, maps["Kt"] / maps["ve"], 0.0)

        # Add R² map
        r2 = calculate_r2(model, t_min, Cp, Ct, model_kwargs=model_kwargs, **res)
        maps["R2"] = np.zeros(mask_size, dtype=r2.dtype)
        maps["R2"][roi_mask] = r2
        maps["R2"] = maps["R2"].reshape(omap_size)

        # Add Ktrans-ve correlation / conditioning mask
        if "Kt" in maps and "ve" in maps:
            _ci_roi = {k: ci_maps[k].reshape(mask_size)[roi_mask] for k in ("Kt", "ve")}
            _map_roi = {k: maps[k].reshape(mask_size)[roi_mask] for k in ("Kt", "ve")}
            corr_mask = calculate_kt_ve_correlation(_ci_roi, _map_roi)
            maps["KtveCondMask"] = np.zeros(mask_size, dtype=np.float32)
            maps["KtveCondMask"][roi_mask] = corr_mask
            maps["KtveCondMask"] = maps["KtveCondMask"].reshape(omap_size)

        # ── AIC model selection maps (if enabled) ───────────────────────
        if _aic_result is not None:
            for key, arr in [
                ("AIC_Standard", _aic_result["aic_standard"]),
                ("AIC_Extended", _aic_result["aic_extended"]),
                ("DeltaAIC", _aic_result["delta_aic"]),
                ("ModelSelected", _aic_result["selected"].astype(np.float32)),
            ]:
                _m = np.zeros(mask_size, dtype=np.float32)
                _m[roi_mask] = arr
                maps[key] = _m.reshape(omap_size)

        # ── Exchange regime annotation (optional) ─────────────────────────
        _exch_result = None
        exch_cfg = self.params.get("ExchangeAnnotation", {})
        if exch_cfg.get("enabled", False) and "Kt" in maps and "ve" in maps:
            _exch_result = annotate_exchange_regime(
                maps["Kt"],
                maps["ve"],
                flow_rate_ml_min=exch_cfg.get("flow_rate_ml_min"),
            )
            for key, arr in [
                ("ExchangeRegime", _exch_result["regime_map"].astype(np.float32)),
                ("PS", _exch_result["ps_map"].astype(np.float32)),
                ("ExtractionFraction", _exch_result["E_map"].astype(np.float32)),
            ]:
                maps[key] = np.where(np.isfinite(arr), arr, 0.0)

        # Build DCEResult object
        output_header = {
            "Spacing": self.DCE.Spacing,
            "Origin": self.DCE.Origin,
            "Direction": self.DCE.Direction,
        }
        for tag in _PROPAGATE_TAGS:
            if tag in self.DCE.header:
                output_header[tag] = self.DCE.header.get(tag)
        if "StudyInstanceUID" not in output_header:
            output_header["StudyInstanceUID"] = _generate_uid()["StudyInstanceUID"]

        # Embed QC and annotation metadata into the result header so it
        # flows through to every NIfTI JSON sidecar written by write_maps()
        output_header["AIF_RecirculationDetected"] = _recirc["detected"]
        output_header["AIF_RecirculationFraction"] = _recirc.get("recirculation_fraction", None)
        if _exch_result is not None:
            output_header.update(
                {
                    "PctFlowLimited": _exch_result["metadata"]["pct_flow_limited"],
                    "PctPermLimited": _exch_result["metadata"]["pct_perm_limited"],
                    "ExchangeInterpretation": _exch_result["metadata"]["interpretation"],
                }
            )
        out = DCEResult(
            t,
            Cp,
            Ct,
            maps=maps,
            ci_maps=ci_maps,
            header=output_header,
            iaugcbn_bin_labels=_bin_labels,
        )
        return out
