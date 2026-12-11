
__all__ = [
    "DCE",
    "DCEResult",
    "DCEImage",
    "VFAImage",
    "NIfTIMask",
    "ArrayContainer",
]

import logging
import os
import pickle
import re
from datetime import time
from os.path import exists, join

import ants
import numpy as np
import pydicom.uid as _dcm_uid
from tqdm import tqdm

from mri_suite.dce import aif as aif
from mri_suite.dce.corrections import (
    load_b1_map,
)
from mri_suite.dce.dce import (
    calculate_iaugcbn,
    calculate_iaugcbn_bins,
    convert_r1_to_conc,
    convert_signal_to_r1,
)
from mri_suite.dce.fitting import (
    calculate_chisq,
    calculate_kt_ve_correlation,
    calculate_r2,
    estimate_noise_sigma,
    fit,
    select_model_aic,
)
from mri_suite.dce.io import nifti_write, read_image
from mri_suite.dce.models import MODEL_2CXM, MODEL_PATLAK, MODEL_TOFTS, MODEL_TOFTS_EXTENDED
from mri_suite.dce.params import init_params
from mri_suite.dce.qc import (
    annotate_exchange_regime,
    check_frame_duration,
    check_t1_map,
    erode_roi_mask,
    recirculation_index,
)
from mri_suite.dce.semiquant import add_semiquant_to_result
from mri_suite.dce.t1 import calculate_t1_from_vfa, register_vfa_series
from mri_suite.dce.util import (
    determine_contrast_timepoint,
    dictmerge,
    trim_direction_matrix,
)

logger = logging.getLogger(__name__)

# Standard DICOM header tags propagated into output NIfTI JSON sidecars
_PROPAGATE_TAGS = [
    'PatientName',
    'PatientID',
    'StudyDescription',
    'StudyInstanceUID',
    'SeriesDate',
    'InstitutionName',
]


def _generate_uid() -> dict:
    '''
    Generate a fresh set of DICOM UIDs using pydicom.uid.generate_uid.

    Returns
    -------
    dict with keys:
        StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID
    '''
    # StudyInstanceUID  — shared across all series from one patient visit
    # SeriesInstanceUID — unique per parameter map (Kt, ve, kep, …)
    # SOPInstanceUID    — unique per individual image instance
    # In practice, write_maps() preserves the StudyInstanceUID from the
    # input header and only uses the Series/SOP UIDs from this dict.
    return {
        'StudyInstanceUID':  str(_dcm_uid.generate_uid()),
        'SeriesInstanceUID': str(_dcm_uid.generate_uid()),
        'SOPInstanceUID':    str(_dcm_uid.generate_uid()),
    }

class NIfTIMask:
    '''
    Lightweight wrapper around a binary NIfTI mask file.

    Replaces the invi_imaging ROI class.  The mask is any NIfTI whose
    non-zero voxels define the region of interest.  Multi-label files are
    supported: pass ``label`` to select a specific integer label.

    Parameters
    ----------
    filepath : str
        Path to a NIfTI mask file (.nii or .nii.gz).
    label : int or None
        If the mask contains multiple integer labels, select this label.
        If None (default) all non-zero voxels are included.
    '''

    def __init__(self, filepath: str, label: int | None = None):
        self.filepath = filepath
        self.label    = label
        img = ants.image_read(filepath)
        arr = img.numpy()
        if label is not None:
            self.array = (arr == label).astype(np.uint8)
        else:
            self.array = (arr != 0).astype(np.uint8)

    @classmethod
    def from_file(cls, filepath: str, label: int | None = None) -> 'NIfTIMask':
        '''Load a NIfTI mask.  Alias for __init__ for API compatibility.'''
        return cls(filepath, label=label)

    def get_mask(self) -> np.ndarray:
        '''
        Return a boolean array of shape (x, y, z).

        True for voxels that belong to this ROI (non-zero, or equal to
        ``label`` for multi-label masks).  Used directly as a NumPy
        boolean index into flattened image arrays.
        '''
        return self.array.astype(bool)


class DCE:
    '''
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
    '''
    def __init__(self, dce, vfa=None, params=None, **kwargs):
        self.params = dictmerge(init_params(), params or {})
        # Handle DCE input
        if isinstance(dce, str) or isinstance(dce, list):
            self.DCE = self.__read_dce(dce)
        elif isinstance(dce, DCEImage):
            self.DCE = dce
        else:
            raise TypeError('`dce` input is of unrecognized type. Input must be either a path (str) or a DCEImage instance')

        # Override FrameDuration (if provided)
        if self.params['FrameDuration'] is not None:
            self.DCE.FrameDuration = self.params['FrameDuration']

        # Check for Fixed T1
        if vfa is not None:
            if type(vfa) is str or isinstance(vfa, list):
                self.VFA = self.__read_vfa(vfa)
            elif isinstance(vfa, VFAImage):
                self.VFA = vfa
            else:
                raise TypeError('`vfa` input is of unrecognized type. Input must be either a path (str) or a VFAImage instance')
        else:
            if not self.params['FixedT1']['enabled']:
                raise ValueError('FixedT1 is disabled, but no VFA series provided!')
            self.VFA = None
        # Read ROIs (if provided)
        self.ROI = self.__read_rois() if self.params['ROI']['enabled'] else None
        # Read IDIF (if provided)
        self.IDIF = self.__read_idif() if self.params['IDIF']['enabled'] else None
        return

    def generate_fixedt1_map(self):
        '''
        Generate a T10 map, given Fixed T1 values

        Returns
        -------
        t10 : np.array
            Fixed T1 map in seconds (FixedT1 values > 20 are read as ms)
        '''
        t10 = np.ones(self.DCE.array.shape[:-1]) * _t1_seconds(self.params['FixedT1']['Tissue'])
        if self.params['IDIF']['enabled']:
            mask = self.IDIF.get_mask()
            t10[mask] = _t1_seconds(self.params['FixedT1']['IDIF'])
        return t10

    def __read_vfa(self, vfafile):
        '''
        Read in variable flip angle series, optionally registering
        flip-angle volumes to correct inter-scan motion.
        '''
        reg_cfg = self.params.get('VFARegistration', {})
        return VFAImage.from_file(
            vfafile,
            register          = reg_cfg.get('enabled', False),
            type_of_transform = reg_cfg.get('type_of_transform', 'Rigid'),
        )

    def __read_dce(self, dcefile):
        '''
        Read in DCE series

        Parameters
        ----------
        dcefile : str
            Path to DCE image file(s)
        '''
        return DCEImage.from_file(dcefile)

    def __read_rois(self):
        '''
        Read in ROI mask from a NIfTI file.
        '''
        if not exists(self.params['ROI']['file']):
            raise FileNotFoundError('ROI file not found: {}'.format(self.params['ROI']['file']))
        label = self.params['ROI'].get('label', None)
        roi = NIfTIMask.from_file(self.params['ROI']['file'], label=label)
        # Check shape matches DCE spatial dims
        rsz = roi.array.shape
        dsz = self.DCE.array.shape[:-1]
        if rsz != dsz:
            raise RuntimeError(
                f'ROI dimensions {rsz} do not match DCE image dimensions {dsz}'
            )
        return roi

    def __read_idif(self):
        '''
        Read in IDIF mask from a NIfTI file.
        '''
        if not exists(self.params['IDIF']['file']):
            raise FileNotFoundError('IDIF file not found: {}'.format(self.params['IDIF']['file']))
        label = self.params['IDIF'].get('label', None)
        roi = NIfTIMask.from_file(self.params['IDIF']['file'], label=label)
        # Check shape matches DCE spatial dims
        rsz = roi.array.shape
        dsz = self.DCE.array.shape[:-1]
        if rsz != dsz:
            raise RuntimeError(
                f'IDIF dimensions {rsz} do not match DCE image dimensions {dsz}'
            )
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
        m = self.params['Model']
        if m == 'Standard':
            return MODEL_TOFTS
        elif m == 'Extended':
            return MODEL_TOFTS_EXTENDED
        elif m == 'Patlak':
            return MODEL_PATLAK
        elif m == '2CXM':
            return MODEL_2CXM
        else:
            raise ValueError(
                f"Model '{m}' not recognized. "
                "Choose from: 'Standard', 'Extended', 'Patlak', '2CXM'."
            )

    def calculate_modelled_aif(self, t):
        '''
        Calculate a modelled arterial/vascular input function
        '''
        if isinstance(self.params['AIF'], np.ndarray):
            # Validate that the AIF length matches the time vector
            aif_arr = self.params['AIF']
            if hasattr(self.inputs, 't') and self.inputs.t is not None:
                if len(aif_arr) != len(self.inputs.t):
                    raise ValueError(
                        f"AIF length ({len(aif_arr)}) does not match "
                        f"the time vector length ({len(self.inputs.t)}). "
                        "Supply an AIF with one value per DCE timepoint."
                    )
            return aif_arr
        elif isinstance(self.params['AIF'], str):
            name = self.params['AIF']
            cidx = self.params['PreContrastIndex']
            if name == 'Parker':
                # Parker's t = 0 is bolus arrival: anchor it at the last
                # pre-contrast frame.  The curve is already ~0.06 mM at its
                # t = 0, so keep it zero up to and including that frame or
                # contrast leaks into the baseline.
                t0 = t[cidx] if cidx is not None else t[0]
                cb = aif.population_aif(np.clip(t - t0, 0.0, None) / 60.0)
                cb = np.where(t > t0, cb, 0.0)
                return cb/(1 - self.params['Hematocrit'])
            # NOTE: Checkley, Yankeelov, and Beaumont models are *plasma* models (not blood)
            # so we don't need to do the Hematocrit correction that we do for the Parker model
            elif name == 'Checkley':
                return aif.checkley(t/60, cidx)
            elif name == 'Yankeelov':
                return aif.yankeelov(t/60, cidx)
            # Bi-exponential fitted AIF — pass AIFParams dict from fit_aif()
            elif name == 'BiExp':
                ap = self.params.get('AIFParams', {})
                from mri_suite.dce.models import aif as _biexp
                return _biexp(t, t0=ap['t0'], d=ap['d'], a1=ap['a1'],
                              m1=ap['m1'], a2=ap['a2'], m2=ap['m2'])
            else:
                raise ValueError(f'AIF model name \'{name}\' is not recognized')
        else:
            raise TypeError('AIF parameter is not the correct type (must be str or np.array)')

    def convert(self, contrast_tp=None):
        '''
        Convert DCE image from signal intensity to [Gd]

        Parameters
        ----------
        contrast_tp : int
            Index of the last pre-contrast timepoint
        '''
        if self.params['FixedT1']['enabled']:
            R10 = 1/self.generate_fixedt1_map()
        else:
            # Load B1 map if configured
            b1_cfg = self.params.get('B1Correction', {})
            b1_map = None
            if b1_cfg.get('enabled', False):
                if b1_cfg.get('file', ''):
                    b1_map = load_b1_map(b1_cfg['file'])
                else:
                    b1_map = float(b1_cfg.get('scale', 1.0))

            # RF spoiling correction
            rf_cfg = self.params.get('RFSpoilingCorrection', {})
            phi0 = (
                float(rf_cfg.get('phi0_deg', 117.0))
                if rf_cfg.get('enabled', False) else None
            )

            vfa_result = self.VFA.convert(
                b1_map=b1_map, rf_spoiling_phi0_deg=phi0,
            )
            R10 = vfa_result.R1

            # ── T1 map QC ────────────────────────────────────────────────
            t1_qc_cfg = self.params.get('T1QC', {})
            if t1_qc_cfg.get('enabled', True):
                # R10 is in s⁻¹; convert to ms for the physiological check
                with np.errstate(divide='ignore', invalid='ignore'):
                    t1_ms = np.where(R10 > 0, 1000.0 / R10, 0.0)
                check_t1_map(
                    t1_ms,
                    t1_min_ms=t1_qc_cfg.get('t1_min_ms', 100.0),
                    t1_max_ms=t1_qc_cfg.get('t1_max_ms', 5000.0),
                )

        dce = self.DCE.convert(
            1/R10,
            contrast_tp=contrast_tp,
            roi_mask=self.ROI.get_mask() if self.params['ROI']['enabled'] else None,
            idif_mask=self.IDIF.get_mask() if self.params['IDIF']['enabled'] else None,
            hct=self.params['Hematocrit'],
            r=self.params['Relaxivity']
        )
        return R10, dce

    def run(self, contrast_tp=None, iaugcbn_bins=None, **kwargs):
        '''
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
        '''
        # Allocate outputs
        maps = {}
        ci_maps = {}
        # If a pre-contrast timepoint index is not provided, use the value from the parameters
        if contrast_tp is None:
            if self.params['PreContrastIndex'] is None:
                contrast_tp, _, _ = determine_contrast_timepoint(self.DCE.array, plot=False)
                self.params['PreContrastIndex'] = contrast_tp
                logger.info(f'Pre-contrast index: {contrast_tp}')
            else:
                contrast_tp = self.params['PreContrastIndex']
        contrast_tp = int(contrast_tp)
        if not 0 <= contrast_tp < self.DCE.array.shape[-1] - 1:
            raise ValueError(
                f'Pre-contrast index {contrast_tp} is out of range: it must '
                'point at the last baseline frame (0 ≤ index < n_frames − 1).'
            )
        # Model AIFs (Parker, Checkley, Yankeelov) read the index from params
        self.params['PreContrastIndex'] = contrast_tp
        if self.DCE.FrameDuration is None:
            raise ValueError('FrameDuration is unknown: set params["FrameDuration"] (s).')

        # Motion correct (if not performed)
        if self.params['MotionCorrection']['enabled'] and not self.DCE.motion_corrected:
            self.DCE.motion_correct(**self.params['MotionCorrection']['kwargs'])

        # Generate time vector: cumsum of constant frame duration, zero-based
        t = np.cumsum(np.tile(self.DCE.FrameDuration, (self.DCE.array.shape[-1],))) - self.DCE.FrameDuration

        # ── Temporal resolution QC ───────────────────────────────────────
        check_frame_duration(
            self.DCE.FrameDuration,
            idif_enabled=self.params['IDIF']['enabled'],
        )

        R10, dce = self.convert(contrast_tp=contrast_tp)

        # ── Mask indexing setup ───────────────────────────────────────────
        # DCEImage.convert returns Conc as a 1-D voxel array indexed over
        # the *union* of the ROI and IDIF masks (full_mask).  We need to
        # recover the tissue voxels (roi_mask) and IDIF voxels (idif_mask)
        # as boolean indices *into that already-masked array*, which requires
        # the two-stage indexing: arr[mask_A[full_mask]] selects from the
        # already-compacted array only those entries where mask_A is True.
        mask_size = (np.prod(self.DCE.array.shape[:-1]), )   # (N_voxels,)
        full_mask = np.zeros(mask_size, dtype=bool)

        # Tissue ROI: voxels that will be fitted
        if self.params['ROI']['enabled']:
            roi_mask = self.ROI.get_mask().reshape(mask_size)
        else:
            roi_mask = np.ones(mask_size, dtype=bool)   # fit everything
        full_mask = full_mask | roi_mask

        # ── Build AIF ────────────────────────────────────────────────────
        if self.params['IDIF']['enabled']:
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
        ero_cfg = self.params.get('ROIErosion', {})
        if ero_cfg.get('enabled', False):
            # Erode the 3-D mask and rebuild the 1-D roi_mask and Ct
            roi_3d_eroded = erode_roi_mask(
                self.ROI.get_mask() if self.params['ROI']['enabled']
                else np.ones(self.DCE.array.shape[:-1], dtype=bool),
                erosion_voxels=ero_cfg.get('erosion_voxels', 1),
            )
            roi_mask_eroded = roi_3d_eroded.reshape(mask_size)
            # Re-extract Ct from the eroded mask
            Ct       = dce.Conc[roi_mask_eroded[full_mask], :]
            roi_mask = roi_mask_eroded   # use eroded mask for map building

        # Get model
        model = self.__get_model()
        # ── Noise sigma for chi-squared normalisation ────────────────────
        # Estimated from the baseline concentration (same units as Ct);
        # frames 0..contrast_tp inclusive are pre-contrast.
        noise_sigma_roi = estimate_noise_sigma(Ct, contrast_tp + 1)
        # Patlak integrates the AIF from the last baseline frame
        model_kwargs = ({'contrast_index': contrast_tp}
                        if self.params['Model'] == 'Patlak' else {})

        # ── Fitting options from params ───────────────────────────────────
        si_cfg  = self.params.get('SpatialInit',  {})
        bd_cfg  = self.params.get('BolusDelay',   {})
        ret_cfg = self.params.get('FitRetry',     {})

        # Convert time to minutes for Tofts model (models.py convention)
        t_min = t / 60.0

        # Let's fit!
        res, res_ci = fit(
            model,
            t_min,
            Cp,
            Ct,
            spatial_shape       = self.DCE.array.shape[:3],
            spatial_init        = si_cfg.get('enabled', False),
            spatial_init_smooth = si_cfg.get('smooth_fwhm_vox', 2.0),
            fit_delay           = bd_cfg.get('enabled', False),
            delay_max_s         = bd_cfg.get('tau_max_s', 30.0),
            fit_retry           = ret_cfg.get('enabled', True),
            retry_bound_scale   = ret_cfg.get('bound_scale', 5.0),
            **model_kwargs,
            **kwargs,
        )

        # Calculate the chi-squared metric (noise-normalised)
        chisq = calculate_chisq(model, t_min, Cp, Ct,
                                noise_sigma=noise_sigma_roi,
                                model_kwargs=model_kwargs, **res)

        # ── AIC-based model selection (optional) ─────────────────────────
        _aic_result = None
        ms_cfg = self.params.get('ModelSelection', {})
        if ms_cfg.get('enabled', False) and self.params['Model'] == 'Standard':
            # Fit the Extended Tofts model as well, then compare AIC per voxel
            res_ext, res_ci_ext = fit(
                MODEL_TOFTS_EXTENDED, t_min, Cp, Ct,
                spatial_shape       = self.DCE.array.shape[:3],
                spatial_init        = si_cfg.get('enabled', False),
                spatial_init_smooth = si_cfg.get('smooth_fwhm_vox', 2.0),
                fit_delay           = bd_cfg.get('enabled', False),
                delay_max_s         = bd_cfg.get('tau_max_s', 30.0),
                fit_retry           = ret_cfg.get('enabled', True),
                retry_bound_scale   = ret_cfg.get('bound_scale', 5.0),
            )
            _aic_result = select_model_aic(
                t_min, Cp, Ct,
                res_standard  = res,
                res_extended  = res_ext,
                model_standard = MODEL_TOFTS,
                model_extended = MODEL_TOFTS_EXTENDED,
            )
            # Replace res/res_ci with the per-voxel selected parameters
            res    = _aic_result['selected_params']
            res_ci = {
                k: np.where(_aic_result['selected'].astype(bool),
                            res_ci_ext.get(k, np.zeros(Ct.shape[0])),
                            res_ci.get(k,     np.zeros(Ct.shape[0])))
                for k in set(list(res_ci.keys()) + list(res_ci_ext.keys()))
            }

        # Calculate IAUGCBN (single window, always computed)
        iaugcbn = calculate_iaugcbn(t, Cp, Ct, contrast_index=contrast_tp)

        # Calculate binned IAUGCBN (optional)
        if iaugcbn_bins is not None:
            _bin_values, _bin_labels = calculate_iaugcbn_bins(
                t, Cp, Ct,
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
        omap_size = self.DCE.array.shape[:-1]   # (x, y, z)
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
        maps['ChiSq'] = np.zeros(mask_size, dtype=chisq.dtype)
        maps['ChiSq'][roi_mask] = chisq
        maps['ChiSq'] = maps['ChiSq'].reshape(omap_size)

        # Add IAUGCBN
        maps['IAUGCBN'] = np.zeros(mask_size, dtype=iaugcbn.dtype)
        maps['IAUGCBN'][roi_mask] = iaugcbn
        maps['IAUGCBN'] = maps['IAUGCBN'].reshape(omap_size)

        # Add binned IAUGCBN maps (one entry per bin, named by label)
        if _bin_values is not None:
            for b, label in enumerate(_bin_labels):
                bmap = np.zeros(mask_size, dtype=np.float64)
                bmap[roi_mask] = _bin_values[:, b]
                maps[label] = bmap.reshape(omap_size)

        # Add kep (Tofts-family models only)
        if 'Kt' in maps and 've' in maps:
            with np.errstate(divide='ignore', invalid='ignore'):
                maps['kep'] = np.where(maps['ve'] > 0, maps['Kt'] / maps['ve'], 0.0)

        # Add R² map
        r2 = calculate_r2(model, t_min, Cp, Ct, model_kwargs=model_kwargs, **res)
        maps['R2'] = np.zeros(mask_size, dtype=r2.dtype)
        maps['R2'][roi_mask] = r2
        maps['R2'] = maps['R2'].reshape(omap_size)

        # Add Ktrans-ve correlation / conditioning mask
        if 'Kt' in maps and 've' in maps:
            _ci_roi  = {k: ci_maps[k].reshape(mask_size)[roi_mask] for k in ('Kt', 've')}
            _map_roi = {k: maps[k].reshape(mask_size)[roi_mask] for k in ('Kt', 've')}
            corr_mask = calculate_kt_ve_correlation(_ci_roi, _map_roi)
            maps['KtveCondMask'] = np.zeros(mask_size, dtype=np.float32)
            maps['KtveCondMask'][roi_mask] = corr_mask
            maps['KtveCondMask'] = maps['KtveCondMask'].reshape(omap_size)

        # ── AIC model selection maps (if enabled) ───────────────────────
        if _aic_result is not None:
            for key, arr in [
                ('AIC_Standard', _aic_result['aic_standard']),
                ('AIC_Extended', _aic_result['aic_extended']),
                ('DeltaAIC',     _aic_result['delta_aic']),
                ('ModelSelected', _aic_result['selected'].astype(np.float32)),
            ]:
                _m = np.zeros(mask_size, dtype=np.float32)
                _m[roi_mask] = arr
                maps[key] = _m.reshape(omap_size)

        # ── Exchange regime annotation (optional) ─────────────────────────
        _exch_result = None
        exch_cfg = self.params.get('ExchangeAnnotation', {})
        if exch_cfg.get('enabled', False) and 'Kt' in maps and 've' in maps:
            _exch_result = annotate_exchange_regime(
                maps['Kt'],
                maps['ve'],
                flow_rate_ml_min=exch_cfg.get('flow_rate_ml_min'),
            )
            for key, arr in [
                ('ExchangeRegime', _exch_result['regime_map'].astype(np.float32)),
                ('PS',             _exch_result['ps_map'].astype(np.float32)),
                ('ExtractionFraction', _exch_result['E_map'].astype(np.float32)),
            ]:
                maps[key] = np.where(np.isfinite(arr), arr, 0.0)

        # Build DCEResult object
        output_header = {
            'Spacing': self.DCE.Spacing,
            'Origin': self.DCE.Origin,
            'Direction': self.DCE.Direction,
        }
        for tag in _PROPAGATE_TAGS:
            if tag in self.DCE.header:
                output_header[tag] = self.DCE.header.get(tag)
        if 'StudyInstanceUID' not in output_header:
            output_header['StudyInstanceUID'] = _generate_uid()['StudyInstanceUID']

        # Embed QC and annotation metadata into the result header so it
        # flows through to every NIfTI JSON sidecar written by write_maps()
        output_header['AIF_RecirculationDetected'] = _recirc['detected']
        output_header['AIF_RecirculationFraction'] = _recirc.get('recirculation_fraction', None)
        if _exch_result is not None:
            output_header.update({
                'PctFlowLimited': _exch_result['metadata']['pct_flow_limited'],
                'PctPermLimited':  _exch_result['metadata']['pct_perm_limited'],
                'ExchangeInterpretation': _exch_result['metadata']['interpretation'],
            })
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

class DCEResult:
    '''
    Class for storing outputs of DCE tool

    Attributes
    ----------
    inputs : ArrayContainer
        ArrayContainer with the following np.ndarrays:

        - t : time vector
        - Cp : AIF conc vector (same length as t),
        - Ct : Tissue conc matrix (each row is the conc vector of a single voxel)

    maps : dict
        Dict containing np.ndarrays for all parameter maps
    ci_maps : dict
        Dict containing np.ndarrays for all parameter confidence interval maps.
        Note: these will only exist for the fitted parameters (e.g. Kt, ve, vp, kep)
    header : dict
        Key-value pairs to write to image headers when maps are written to files.
    '''

    def __init__(self, t, Cp, Ct, maps=None, ci_maps=None, header=None, iaugcbn_bin_labels=None):
        '''
        Parameters
        ----------
        t : np.ndarray
            Time vector
        Cp : np.ndarray
            AIF conc vector
        Ct : np.ndarray
            Tissue conc matrix (each row is the conc vector of a single voxel)
        maps : dict
            Dict containing np.ndarrays for all parameter maps
        ci_maps : dict
            Dict containing np.ndarrays for all parameter confidence interval maps.
        header : dict, optional
            Key-value pairs to write to image headers when maps are written to
            files. Not required but you should at least provide:

            - Spacing
            - Origin
            - Direction

            to ensure your parameter maps are written with the correct spatial
            information
        '''

        self.inputs = ArrayContainer(t=t, Cp=Cp, Ct=Ct)
        self.maps = maps
        self.ci_maps = ci_maps
        # Labels of binned IAUGCBN maps, e.g. ['IAUGCBN_0-30s', 'IAUGCBN_30-60s']
        self.iaugcbn_bin_labels = iaugcbn_bin_labels or []
        # Setup headerdata
        default_header = {
            'Spacing': (1, 1, 1),
            'Origin': (0, 0, 0),
            'Direction': list(np.eye(3).flatten()),
        }
        self.header = {**default_header, **(header or {})}
        return

    def _nifti_image_info(self, **extra) -> dict:
        '''
        Build the base image_info dict used by all write_* methods.

        Merges spatial metadata from self.header with any caller-supplied
        extra fields.  The StudyInstanceUID is preserved from the header
        so all series written in one session share the same study.
        '''
        return {
            'PixelSpacing':   self.header['Spacing'][0:2],
            'SliceThickness': self.header['Spacing'][2],
            **self.header,
            **extra,
        }

    def _write_single_nifti(self, outfile: str, array: np.ndarray,
                             base_info: dict, description: str) -> str:
        '''
        Write one NIfTI with a fresh SeriesInstanceUID/SOPInstanceUID.
        The StudyInstanceUID from base_info is preserved (not regenerated).

        Returns the SeriesInstanceUID assigned to this series.
        '''
        uids = _generate_uid()
        uids.pop('StudyInstanceUID', None)   # keep study UID from header
        nifti_write(
            outfile,
            array,
            image_info={**base_info, **uids, 'SeriesDescription': description},
        )
        return uids['SeriesInstanceUID']

    def write_maps(self, outdir=None, prefix='', suffix='',
                   save_inputs_pkl=False, **kwargs):
        '''
        Write parameter maps to files

        Parameters
        ----------
        outdir : str
            Path to an output directory
        prefix : str, optional
            Prefix to prepend to output filenames
        suffix : str, optional
            Suffix to append to output filenames
        **kwargs : dict, optional
            Keyword arguments to include in the image_info of each output map.
            These values are written to the JSON header file that accompanies
            each NIFTI.

        Returns
        -------
        outfiles : dict
            dict containing the path of each output map
        series_uids : dict
            dict containing the SeriesInstanceUIDs of each output map,
            keyed by parameter name (e.g. "Kt", "ve", "kep").

        Notes
        -----
        Use the kwargs to include things like UIDs, or other fields in the output JSON headers:

        >>> res.write_maps(outdir=outdir, StudyInstanceUID=studyUID)
        '''
        outfiles = {}
        series_uids = {}
        if outdir is None:
            outdir = os.getcwd()
        os.makedirs(outdir, exist_ok=True)

        base_info = self._nifti_image_info(**kwargs)

        # Write parameter maps
        for pname, pmap in self.maps.items():
            outfile = join(outdir, f'{prefix}{pname}{suffix}.nii')
            series_uids[pname] = self._write_single_nifti(
                outfile, pmap, base_info, pname
            )
            outfiles[pname] = outfile

        # Write confidence interval maps
        for pname, pmap in self.ci_maps.items():
            ci_key  = f'{pname}_CI'
            outfile = join(outdir, f'{prefix}{pname}CI{suffix}.nii')
            series_uids[ci_key] = self._write_single_nifti(
                outfile, pmap, base_info, ci_key
            )
            outfiles[ci_key] = outfile

        # Optionally write inputs pickle (debugging)
        if save_inputs_pkl:
            pkl_path = join(outdir, 'Inputs.pkl')
            with open(pkl_path, 'wb') as f:
                pickle.dump(self.inputs, f)

        return outfiles, series_uids

    def write_iaugcbn_bins(
        self,
        outdir=None,
        prefix='',
        suffix='',
        save_4d=True,
        **kwargs,
    ):
        '''
        Write binned IAUGCbn maps to NIfTI files.

        Each bin is written as a separate 3-D NIfTI named by its time
        window (e.g. sub01_IAUGCBN_0-30s.nii).  Optionally, all bins
        are also stacked into a single 4-D NIfTI (time axis = bins)
        for easy loading into viewers like FSLeyes or ITK-SNAP.

        Parameters
        ----------
        outdir : str or None
            Output directory.  Defaults to cwd.
        prefix : str
            Filename prefix.
        suffix : str
            Filename suffix (before .nii).
        save_4d : bool
            If True (default), also write a 4-D NIfTI stacking all bins
            along a 4th axis, with bin labels encoded in SeriesDescription.
        **kwargs
            Extra fields written into each NIfTI JSON sidecar.

        Returns
        -------
        outfiles : dict
            {bin_label: filepath} for every 3-D output.
            Key ''IAUGCBN_bins_4D'' added when save_4d=True.

        Raises
        ------
        RuntimeError
            If no binned IAUGCBN maps are present (run() was called
            without iaugcbn_bins).
        '''
        if not self.iaugcbn_bin_labels:
            raise RuntimeError(
                'No binned IAUGCBN maps found.  '
                'Re-run DCE.run(iaugcbn_bins=[(ti, tf), ...]) '
                'to generate them.'
            )

        if outdir is None:
            outdir = os.getcwd()
        os.makedirs(outdir, exist_ok=True)

        base_info = self._nifti_image_info(**kwargs)
        outfiles   = {}
        bin_arrays = []

        for label in self.iaugcbn_bin_labels:
            if label not in self.maps:
                continue
            bmap    = self.maps[label]
            outfile = join(outdir, f'{prefix}{label}{suffix}.nii')
            self._write_single_nifti(outfile, bmap, base_info, label)
            outfiles[label] = outfile
            bin_arrays.append(bmap)

        # 4-D stack: (x, y, z, N_bins) for easy viewer loading
        if save_4d and bin_arrays:
            stack      = np.stack(bin_arrays, axis=-1)
            outfile_4d = join(outdir, f'{prefix}IAUGCBN_bins_4D{suffix}.nii')
            self._write_single_nifti(
                outfile_4d, stack,
                {**base_info, 'IAUGCBNBinLabels': self.iaugcbn_bin_labels},
                'IAUGCBN bins 4D',
            )
            outfiles['IAUGCBN_bins_4D'] = outfile_4d

        return outfiles

    def write_plots(self, outdir=None, prefix='', suffix=''):
        '''
        Write QC plots to a file

        Parameters
        ----------
        outdir : str
            Path to an output directory
        prefix : str, optional
            Prefix to prepend to output filenames
        suffix : str, optional
            Suffix to append to output filenames

        Returns
        -------
        outfiles : list
            list containing the paths to each output plot written
        '''
        import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting
        outfiles = []
        fig, ax = plt.subplots(figsize=(9,6))
        fig.patch.set_alpha(0)
        ax.plot(self.inputs.t, self.inputs.Cp)
        ax.set_title('AIF')
        ax.set_ylabel('[Gd]')
        ax.set_xlabel('Time (s)')
        outfile = join(outdir, f'{prefix}AIF{suffix}.png')
        fig.savefig(
            outfile,
            dpi=150,
            bbox_inches='tight',
        )
        ax.clear()
        outfiles.append(outfile)

        # Average Conc within the ROI
        ax.plot(self.inputs.t, self.inputs.Ct.mean(axis=(0)))
        ax.set_title('Mean Conc in Tissue')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('[Gd]')
        outfile = join(outdir, f'{prefix}MeanTissue{suffix}.png')
        fig.savefig(
            outfile,
            dpi=150,
            bbox_inches='tight',
        )
        outfiles.append(outfile)
        plt.close(fig)
        return outfiles


def _acq_time_seconds(value):
    """Seconds since midnight from a DICOM AcquisitionTime (str, element or time)."""
    value = getattr(value, 'value', value)      # pydicom DataElement
    if value is None:
        return None
    if isinstance(value, time):
        return value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6
    text = str(value).strip()
    if ':' in text:                              # HH:MM:SS(.ffffff)
        parts = text.split(':')
        try:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        except (ValueError, IndexError):
            return None
    try:                                          # DICOM TM: HHMMSS.FFFFFF
        hh, mm = int(text[0:2]), int(text[2:4] or 0)
        ss = float(text[4:] or 0)
    except ValueError:
        return None
    return hh * 3600 + mm * 60 + ss


def _tr_seconds(TR):
    """Return TR in seconds.  Values > 1 are taken to be milliseconds."""
    if TR is None:
        return None
    TR = float(TR)
    if TR <= 0:
        raise ValueError(f"TR must be positive, got {TR}")
    return TR / 1000.0 if TR > 1.0 else TR


def _t1_seconds(T1):
    """Return T1 in seconds.  Values > 20 are taken to be milliseconds."""
    if T1 is None:
        return None
    T1 = float(T1)
    if T1 <= 0:
        raise ValueError(f"T1 must be positive, got {T1}")
    return T1 / 1000.0 if T1 > 20.0 else T1


class DCEImage:
    '''Class for processing a DCE image
    '''
    def __init__(self, array, TR=None, FlipAngle=None, Spacing=None, Direction=None, Origin=None, FrameDuration=None, header=None):
        self.array = array
        self.FlipAngle = FlipAngle
        self.TR = _tr_seconds(TR)
        self.Spacing = Spacing
        self.Direction = Direction
        self.Origin = Origin
        self.FrameDuration = FrameDuration
        self.motion_corrected = False
        self.header = header if header is not None else {}
        return

    @classmethod
    def from_file(cls, filename, TR=None, FlipAngle=None, Spacing=None, Direction=None, Origin=None):
        '''
        Create a DCEImage object from a DICOM file

        Parameters
        ----------
        filename : str
            Path to input file
        TR : float, optional
            TR for the image, in ms or s (values > 1 are read as ms). If not
            provided, will be pulled from the RepetitionTime field of the DICOM header. If the DICOM header does
            not contain this field and no TR is provided, you will get an error
        FlipAngle : float, optional
            Flip angle (in degrees) for the image. If not provided, will be
            pulled from the FlipAngle field of the DICOM header. If the DICOM
            header does not contain this field and no TR is provided, you will
            get an error.

        Returns
        -------
        dce : DCEImage
            A DCEImage object
        '''
        im, hdr = read_image(filename, return_all_headers=True)

        # Get number of dimensions, and number of spatial dimensions
        ndim, nsdim = im.ndim, im.ndim - 1
        if not isinstance(hdr, list):
            hdr = [hdr]
        if TR is None:
            if 'RepetitionTime' in hdr[0]:
                # DICOM stores ms, BIDS JSON stores s; __init__ normalises
                TR = float(hdr[0].get('RepetitionTime'))
            else:
                raise ValueError('RepetitionTime not found in DICOM header. Please rerun and provide a TR value')
        if FlipAngle is None:
            if 'FlipAngle' in hdr[0]:
                # FlipAngle in units of degrees in header
                FlipAngle = float(hdr[0].get('FlipAngle')) * np.pi / 180
            else:
                raise ValueError('FlipAngle not found in DICOM header. Please rerun and provide a FlipAngle value')
        else:
            FlipAngle = float(FlipAngle) * np.pi / 180

        # Spacing
        if Spacing is None:
            if 'PixelSpacing' in hdr[0] and 'SliceThickness' in hdr[0]:
                Spacing = list(hdr[0].get('PixelSpacing')) + [float(hdr[0].get('SliceThickness'))]
            else:
                Spacing = (1,) * (nsdim)

        # Direction
        if Direction is None:
            Direction = hdr[0].get('Direction', tuple(-np.eye(nsdim).flatten()))
            # Direction matrix should be NxN, where N is the number of spatial dimensions
            # If it's larger, then remove the extra dimension
            if len(Direction) == (ndim ** 2):
                Direction = trim_direction_matrix(Direction)

        # Origin
        if Origin is None:
            Origin = hdr[0].get('Origin', (0,) * (nsdim))
            Origin = Origin[0:nsdim]

        # Copy other header entries into dict
        header = {}
        for key in hdr[0].keys():
            if key not in ['PixelData', '']:
                header[key] = hdr[0].get(key)

        # Get the frame duration (if AcquisitionTime is in the header)
        frame_duration = None
        if 'AcquisitionTime' in hdr[0] and len(hdr) > 1:
            secs = [_acq_time_seconds(x.get('AcquisitionTime')) for x in hdr]
            secs = sorted({v for v in secs if v is not None})
            if len(secs) > 1:
                frame_durations = np.round(np.diff(secs), 3)
                # Use the "mode" of the frame durations as the global frame duration
                vals, counts = np.unique(frame_durations, return_counts=True)
                frame_duration = float(vals[np.argmax(counts)])

        return cls(im, TR=TR, FlipAngle=FlipAngle, Spacing=Spacing, Direction=Direction, Origin=Origin, FrameDuration=frame_duration, header=header)

    @classmethod
    def from_array(cls, array, TR, FlipAngle, **kwargs):
        '''
        Create a DCEImage object from a numpy array

        Parameters
        ----------
        array : np.array
            4D numpy array containing the image data
        TR : float
            TR for the image, in ms or s (values > 1 are read as ms)
        FlipAngle : float
            Flip angle (in degrees) for the image

        Returns
        -------
        DCEImage
            A DCEImage object
        '''
        return cls(array, TR=TR, FlipAngle=FlipAngle * np.pi / 180, **kwargs)

    def convert(self, T10, contrast_tp=None, roi_mask=None, idif_mask=None, hct=None, r=None):
        '''
        Convert DCE signal intensities to [Gd]

        Parameters
        ----------
        T10 : np.array, float
            Pre-contrast T1 map or a fixed, pre-contrast T1 value
        contrast_tp : int
            Index of last pre-contrast timepoint in image array
        roi_mask : np.ndarray, optional
            If provided, will only convert values in the specified mask. This
            can significantly reduce memory usage when working with large
            datasets, as only a select few voxels are converted.
        idif_mask : np.array, optional
            If calculating an IDIF, pass in a mask for it here. The idif_mask
            will determine where to use the hematocrit in the calculation of
            [Gd].
        hct : float, optional
            Hematocrit value to use in the calculation of [Gd] for IDIF voxels.
        r : float, optional
            Relaxivity constant

        Returns
        -------
        out : ArrayContainer
            ArrayContainer with the following maps (arrays)
            - R10
            - S0
            - R1
            - Conc

        Notes
        -----
        The returned arrays are not shaped (x,y,z) and (x,y,z,t) like the input
        data is.  Instead they are shaped (x*y*z,) and (x*y*z,t), respectively.
        This is done to ensure consistent behavior regardless of whether
        roi_mask is provided.

        # Output arrays have the same spatial shape as the input DCE image.
        '''
        # Define output shape: (x*y*z, t)
        osz = (np.prod(self.array.shape[:-1]), self.array.shape[-1])

        # Get S and S0
        S = self.array.reshape(osz)
        if contrast_tp is None or contrast_tp < 0:
            raise ValueError('contrast_tp (index of the last baseline frame) must be ≥ 0')
        # Frames 0..contrast_tp inclusive are pre-contrast
        S0 = S[:, 0:contrast_tp + 1].mean(axis=1)

        # NOTE: If T10 is an array, then we assume it's the same shape as self.array
        if isinstance(T10, np.ndarray):
            if T10.size > 1:
                T10 = T10.reshape(S0.shape)
            else:
                T10 = T10[0]

        # If an ROI mask is not provided, assume we want every voxel
        if roi_mask is None:
            roi_mask = np.ones(S0.shape, dtype=bool)
        else:
            roi_mask = roi_mask.reshape((S0.shape[0],))
        mask = roi_mask

        # If an IDIF mask is provided, build a per-voxel hct array.
        # Blood voxels need the hematocrit correction (hct > 0) to convert
        # whole-blood concentration to plasma concentration; tissue voxels
        # use hct = 0 so the correction is a no-op for them.
        if idif_mask is not None:
            idif_mask = idif_mask.reshape((S0.shape[0],))
            hct_mask = np.zeros((*idif_mask.shape, 1))  # (N_voxels, 1)
            hct_mask[idif_mask, :] = hct               # blood voxels only
            mask = mask | idif_mask
        else:
            hct_mask = np.zeros((S0.shape[0], 1))  # all tissue, hct = 0

        # Index all arrays to grab only the values of interest
        if not np.all(mask):
            S = S[mask,:]
            S0 = S0[mask]
            T10 = T10[mask]
            hct_mask = hct_mask[mask, :]

        R1 = convert_signal_to_r1(
            S,
            S0,
            1/T10,
            self.FlipAngle,
            self.TR,
        )
        # NaN R1 (saturated or invalid signal) stays NaN: mapping it to 0
        # would give Conc = −R10/r, a plausible-looking but wrong value.
        Conc = convert_r1_to_conc(
            R1,
            1/T10,
            hct=hct_mask,
            r=r,
        )
        return ArrayContainer(
            R10=1/T10,
            S0=S0,
            R1=R1,
            Conc=Conc,
        )

    def motion_correct(self, **kwargs):
        '''
        Use ANTsPy to coregister individual DCE frames to one another

        Parameters
        ----------
        **kwargs : dict, optional
            Optional kwargs to pass to ants.registration

        Notes
        -----
        By default, will perform a QuickRigid transform with Mattes MI as metric
        '''
        # Default ANTs registration parameters
        ants_settings = dict(
            type_of_transform='QuickRigid',
            aff_metric='mattes',
            aff_sampling=32,
        )
        ants_settings = {**ants_settings, **kwargs}
        # ANTs wraps ITK which only supports a subset of numpy dtypes.
        # Parse the dtype name (e.g. 'float32', 'uint16') and map it to
        # the nearest supported ITK type before passing arrays to ANTs.
        def parse_dtype(x):
            return re.match(r'(int|uint|float)(\d+)', x).groups()
        kind, size = parse_dtype(self.array.dtype.name)
        size = int(size)
        if kind == 'uint':
            if size <= 8:
                dtype_for_ants = np.uint8
            elif size <= 32:
                dtype_for_ants = np.uint32
        else:
            if size <= 32:
                dtype_for_ants = np.float32
            else:
                dtype_for_ants = np.float64
        # Allocate output array
        out = np.zeros(self.array.shape, dtype=dtype_for_ants)
        fixed = ants.from_numpy(self.array[:,:,:,0].astype(dtype_for_ants))
        out[:,:,:,0] = fixed.numpy()
        logger.info('Running motion correction')
        for i in tqdm(range(1, self.array.shape[-1])):
            moving = ants.from_numpy(self.array[:,:,:,i].astype(dtype_for_ants))
            # Run registration
            res = ants.registration(
                fixed=fixed,
                moving=moving,
                **ants_settings,
            )
            out[:,:,:,i] = res['warpedmovout'].numpy()
        self.array = out
        self.motion_corrected = True
        return

class VFAImage:
    '''
    Class for processing T1 VFA data. Handles calculation of T1 map from VFA
    series
    '''
    def __init__(self, array, TR=None, FlipAngle=None):
        self.array = array
        self.FlipAngle = FlipAngle
        self.TR = _tr_seconds(TR)

    @classmethod
    def from_file(cls, filename, TR=None, FlipAngle=None, **kwargs):
        '''
        Read a VFA series from a set of DICOM files

        Parameters
        ----------
        filename : str
            Path to directory containing the DICOM files
        TR : float, optional
            By default, will use the TR value in the DICOM header
            (RepetitionTime field). Providing a TR value here will override the
            value found in the header.
        FlipAngle : list, array-like
            By default, will use the FlipAngle values in the DICOM header
            (FlipAngle field). Providing a list or array of FlipAngle values
            here will override the values found in the headers.
        '''
        im, hdr = read_image(filename, sort_by='FlipAngle', return_all_headers=True)

        # Register each flip-angle volume to the first to correct inter-scan
        # motion.  Controlled via params['VFARegistration'] in the DCE pipeline;
        # here we accept an optional keyword for direct VFAImage construction.
        if kwargs.get('register', False):
            im = register_vfa_series(
                im,
                type_of_transform=kwargs.get('type_of_transform', 'Rigid'),
            )

        if TR is None:
            if 'RepetitionTime' in hdr[0]:
                TR = hdr[0].get('RepetitionTime')
            else:
                raise ValueError('RepetitionTime not found in DICOM header. Please rerun and provide a TR value')
        if FlipAngle is None:
            if all(['FlipAngle' in x for x in hdr]):
                FlipAngle = np.array([x.get('FlipAngle') for x in hdr])
                # Get only unique values (in order)
                index = np.unique(FlipAngle, return_index=True)[1]
                FlipAngle = np.array([FlipAngle[i] for i in sorted(index)])
            else:
                raise ValueError('FlipAngle not found in DICOM header. Please rerun and provide an array of FlipAngle values')
        return cls(im, TR=TR, FlipAngle=FlipAngle)

    @classmethod
    def from_array(cls, array, TR, FlipAngle):
        '''
        Create a VFAImage object from a pre-defined array and TR and FlipAngle values

        Parameters
        ----------
        array : np.array
            4-D array containing the image (3D x FlipAngle)
        TR : float
            TR, in ms or s (values > 1 are read as ms)
        FlipAngle : list, array-like
            Flip angle values. Length must equal array.shape[3]
        '''
        return cls(array, TR=TR, FlipAngle=FlipAngle)

    def convert(self, b1_map=None, rf_spoiling_phi0_deg=None):
        '''
        Convert the VFA series into R1 values.

        Parameters
        ----------
        b1_map : np.ndarray or float or None
            B1 ratio map (actual/nominal FA), shape (x, y, z) or scalar.
            When provided, flip angles are corrected before T1 fitting.
        rf_spoiling_phi0_deg : float or None
            RF spoiling increment (degrees). When provided, the
            Preibisch & Deichmann (2009) correction is applied to T1.

        Returns
        -------
        arrays : ArrayContainer
        '''
        angles = self.FlipAngle.copy()

        # B1 correction — spatially vary effective flip angles
        if b1_map is not None:
            # calculate_t1_from_vfa applies the B1 correction internally
            # per-voxel; pass b1_map directly rather than pre-correcting angles.
            R1, S0 = calculate_t1_from_vfa(
                self.array,
                angles,
                self.TR,
                b1_map=b1_map,
            )
        else:
            R1, S0 = calculate_t1_from_vfa(
                self.array,
                angles,
                self.TR,
            )

        # RF spoiling correction
        if rf_spoiling_phi0_deg is not None:
            from mri_suite.dce.corrections import correct_r1_for_spoiling
            R1 = correct_r1_for_spoiling(R1, self.TR, rf_spoiling_phi0_deg)

        return ArrayContainer(
            R1=R1,
            S0=S0,
        )

class ArrayContainer:
    '''Class for holding multiple numpy arrays simultaneously

    This is essentially a dict with
      1. dot access for array names
      2. a meaningful __repr__ implementation
      3. __eq__ implementation
      4. Method for dumping to pickle file
    '''
    def __init__(self, **kwargs):
        # Dynamically set one attribute per keyword argument.
        # E.g. ArrayContainer(R1=r1_arr, Conc=ct_arr) creates
        # self.R1 and self.Conc without needing an explicit __init__
        # for every possible combination of arrays.
        self.__dict__.update(kwargs)

    def __repr__(self):
        msg = "ArrayContainer\n"
        maxlen = max([len(x) for x in self.__dict__.keys()])
        for k, v in self.__dict__.items():
            msg += f"{k.ljust(maxlen)} : {v.shape}\n"
        return msg

    def __eq__(self, other):
        if isinstance(self, ArrayContainer) and isinstance(other, ArrayContainer):
            eq = set(self.__dict__.keys()) == set(other.__dict__.keys())
            if not eq:
                return False
            for key, val in self.__dict__.items():
                if not np.all(val == getattr(other, key)):
                    return False
            return True
        return NotImplemented

    def __contains__(self, item):
        return hasattr(self, item)

    def to_pickle(self, filename=None):
        '''
        Dump the contents of this container a pickle file

        Parameters
        ----------
        filename : str
            Output file to write
        '''
        with open(filename, 'wb') as f:
            pickle.dump(self.__dict__, f)
        return

# Wire semi-quantitative metrics onto DCEResult
add_semiquant_to_result(DCEResult)
