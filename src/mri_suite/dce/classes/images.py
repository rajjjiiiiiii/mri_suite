"""Image containers: the mask, DCE and VFA images, and the array holder."""

import logging
import pickle
import re

import ants
import numpy as np
from tqdm import tqdm

from mri_suite.dce import aif as aif
from mri_suite.dce.dce import (
    convert_r1_to_conc,
    convert_signal_to_r1,
)
from mri_suite.dce.io import read_image
from mri_suite.dce.t1 import calculate_t1_from_vfa, register_vfa_series
from mri_suite.dce.util import (
    trim_direction_matrix,
)

from ._common import _acq_time_seconds, _tr_seconds

logger = logging.getLogger(__name__)


class NIfTIMask:
    """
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
    """

    def __init__(self, filepath: str, label: int | None = None):
        self.filepath = filepath
        self.label = label
        img = ants.image_read(filepath)
        arr = img.numpy()
        if label is not None:
            self.array = (arr == label).astype(np.uint8)
        else:
            self.array = (arr != 0).astype(np.uint8)

    @classmethod
    def from_file(cls, filepath: str, label: int | None = None) -> "NIfTIMask":
        """Load a NIfTI mask.  Alias for __init__ for API compatibility."""
        return cls(filepath, label=label)

    def get_mask(self) -> np.ndarray:
        """
        Return a boolean array of shape (x, y, z).

        True for voxels that belong to this ROI (non-zero, or equal to
        ``label`` for multi-label masks).  Used directly as a NumPy
        boolean index into flattened image arrays.
        """
        return self.array.astype(bool)


class DCEImage:
    """Class for processing a DCE image"""

    def __init__(
        self,
        array,
        TR=None,
        FlipAngle=None,
        Spacing=None,
        Direction=None,
        Origin=None,
        FrameDuration=None,
        header=None,
    ):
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
    def from_file(
        cls, filename, TR=None, FlipAngle=None, Spacing=None, Direction=None, Origin=None
    ):
        """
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
        """
        im, hdr = read_image(filename, return_all_headers=True)

        # Get number of dimensions, and number of spatial dimensions
        ndim, nsdim = im.ndim, im.ndim - 1
        if not isinstance(hdr, list):
            hdr = [hdr]
        if TR is None:
            if "RepetitionTime" in hdr[0]:
                # DICOM stores ms, BIDS JSON stores s; __init__ normalises
                TR = float(hdr[0].get("RepetitionTime"))
            else:
                raise ValueError(
                    "RepetitionTime not found in DICOM header. Please rerun and provide a TR value"
                )
        if FlipAngle is None:
            if "FlipAngle" in hdr[0]:
                # FlipAngle in units of degrees in header
                FlipAngle = float(hdr[0].get("FlipAngle")) * np.pi / 180
            else:
                raise ValueError(
                    "FlipAngle not found in DICOM header. Please rerun and provide a FlipAngle value"
                )
        else:
            FlipAngle = float(FlipAngle) * np.pi / 180

        # Spacing
        if Spacing is None:
            if "PixelSpacing" in hdr[0] and "SliceThickness" in hdr[0]:
                Spacing = list(hdr[0].get("PixelSpacing")) + [float(hdr[0].get("SliceThickness"))]
            else:
                Spacing = (1,) * (nsdim)

        # Direction
        if Direction is None:
            Direction = hdr[0].get("Direction", tuple(-np.eye(nsdim).flatten()))
            # Direction matrix should be NxN, where N is the number of spatial dimensions
            # If it's larger, then remove the extra dimension
            if len(Direction) == (ndim**2):
                Direction = trim_direction_matrix(Direction)

        # Origin
        if Origin is None:
            Origin = hdr[0].get("Origin", (0,) * (nsdim))
            Origin = Origin[0:nsdim]

        # Copy other header entries into dict
        header = {}
        for key in hdr[0].keys():
            if key not in ["PixelData", ""]:
                header[key] = hdr[0].get(key)

        # Get the frame duration (if AcquisitionTime is in the header)
        frame_duration = None
        if "AcquisitionTime" in hdr[0] and len(hdr) > 1:
            secs = [_acq_time_seconds(x.get("AcquisitionTime")) for x in hdr]
            secs = sorted({v for v in secs if v is not None})
            if len(secs) > 1:
                frame_durations = np.round(np.diff(secs), 3)
                # Use the "mode" of the frame durations as the global frame duration
                vals, counts = np.unique(frame_durations, return_counts=True)
                frame_duration = float(vals[np.argmax(counts)])

        return cls(
            im,
            TR=TR,
            FlipAngle=FlipAngle,
            Spacing=Spacing,
            Direction=Direction,
            Origin=Origin,
            FrameDuration=frame_duration,
            header=header,
        )

    @classmethod
    def from_array(cls, array, TR, FlipAngle, **kwargs):
        """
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
        """
        return cls(array, TR=TR, FlipAngle=FlipAngle * np.pi / 180, **kwargs)

    def convert(self, T10, contrast_tp=None, roi_mask=None, idif_mask=None, hct=None, r=None):
        """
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
        """
        # Define output shape: (x*y*z, t)
        osz = (np.prod(self.array.shape[:-1]), self.array.shape[-1])

        # Get S and S0
        S = self.array.reshape(osz)
        if contrast_tp is None or contrast_tp < 0:
            raise ValueError("contrast_tp (index of the last baseline frame) must be ≥ 0")
        # Frames 0..contrast_tp inclusive are pre-contrast
        S0 = S[:, 0 : contrast_tp + 1].mean(axis=1)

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
            hct_mask[idif_mask, :] = hct  # blood voxels only
            mask = mask | idif_mask
        else:
            hct_mask = np.zeros((S0.shape[0], 1))  # all tissue, hct = 0

        # Index all arrays to grab only the values of interest
        if not np.all(mask):
            S = S[mask, :]
            S0 = S0[mask]
            T10 = T10[mask]
            hct_mask = hct_mask[mask, :]

        R1 = convert_signal_to_r1(
            S,
            S0,
            1 / T10,
            self.FlipAngle,
            self.TR,
        )
        # NaN R1 (saturated or invalid signal) stays NaN: mapping it to 0
        # would give Conc = −R10/r, a plausible-looking but wrong value.
        Conc = convert_r1_to_conc(
            R1,
            1 / T10,
            hct=hct_mask,
            r=r,
        )
        return ArrayContainer(
            R10=1 / T10,
            S0=S0,
            R1=R1,
            Conc=Conc,
        )

    def motion_correct(self, **kwargs):
        """
        Use ANTsPy to coregister individual DCE frames to one another

        Parameters
        ----------
        **kwargs : dict, optional
            Optional kwargs to pass to ants.registration

        Notes
        -----
        By default, will perform a QuickRigid transform with Mattes MI as metric
        """
        # Default ANTs registration parameters
        ants_settings = dict(
            type_of_transform="QuickRigid",
            aff_metric="mattes",
            aff_sampling=32,
        )
        ants_settings = {**ants_settings, **kwargs}

        # ANTs wraps ITK which only supports a subset of numpy dtypes.
        # Parse the dtype name (e.g. 'float32', 'uint16') and map it to
        # the nearest supported ITK type before passing arrays to ANTs.
        def parse_dtype(x):
            return re.match(r"(int|uint|float)(\d+)", x).groups()

        kind, size = parse_dtype(self.array.dtype.name)
        size = int(size)
        if kind == "uint":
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
        fixed = ants.from_numpy(self.array[:, :, :, 0].astype(dtype_for_ants))
        out[:, :, :, 0] = fixed.numpy()
        logger.info("Running motion correction")
        for i in tqdm(range(1, self.array.shape[-1])):
            moving = ants.from_numpy(self.array[:, :, :, i].astype(dtype_for_ants))
            # Run registration
            res = ants.registration(
                fixed=fixed,
                moving=moving,
                **ants_settings,
            )
            out[:, :, :, i] = res["warpedmovout"].numpy()
        self.array = out
        self.motion_corrected = True
        return


class VFAImage:
    """
    Class for processing T1 VFA data. Handles calculation of T1 map from VFA
    series
    """

    def __init__(self, array, TR=None, FlipAngle=None):
        self.array = array
        self.FlipAngle = FlipAngle
        self.TR = _tr_seconds(TR)

    @classmethod
    def from_file(cls, filename, TR=None, FlipAngle=None, **kwargs):
        """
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
        """
        im, hdr = read_image(filename, sort_by="FlipAngle", return_all_headers=True)

        # Register each flip-angle volume to the first to correct inter-scan
        # motion.  Controlled via params['VFARegistration'] in the DCE pipeline;
        # here we accept an optional keyword for direct VFAImage construction.
        if kwargs.get("register", False):
            im = register_vfa_series(
                im,
                type_of_transform=kwargs.get("type_of_transform", "Rigid"),
            )

        # One 4-D NIfTI gives one header (its JSON sidecar, a dict); a DICOM
        # series or a list of NIfTI files gives one header per file.
        if not isinstance(hdr, list):
            hdr = [hdr]
        if TR is None:
            if "RepetitionTime" in hdr[0]:
                TR = hdr[0].get("RepetitionTime")
            else:
                raise ValueError(
                    "RepetitionTime not found in DICOM header. Please rerun and provide a TR value"
                )
        if FlipAngle is None:
            n_angles = im.shape[-1]
            sidecar_angles = np.size(hdr[0].get("FlipAngle", [])) if len(hdr) == 1 else 0
            if n_angles > 1 and sidecar_angles == n_angles:
                # A 4-D file whose sidecar lists one flip angle per volume
                FlipAngle = np.asarray(hdr[0]["FlipAngle"], dtype=float)
            elif len(hdr) > 1 and all(["FlipAngle" in x for x in hdr]):
                FlipAngle = np.array([x.get("FlipAngle") for x in hdr])
                # Get only unique values (in order)
                index = np.unique(FlipAngle, return_index=True)[1]
                FlipAngle = np.array([FlipAngle[i] for i in sorted(index)])
            else:
                raise ValueError(
                    f"No flip angle per volume found in the header(s): the series has "
                    f"{n_angles} volumes.  Provide FlipAngle (a list of {n_angles} values), or "
                    "a JSON sidecar whose FlipAngle lists one value per volume."
                )
        return cls(im, TR=TR, FlipAngle=FlipAngle)

    @classmethod
    def from_array(cls, array, TR, FlipAngle):
        """
        Create a VFAImage object from a pre-defined array and TR and FlipAngle values

        Parameters
        ----------
        array : np.array
            4-D array containing the image (3D x FlipAngle)
        TR : float
            TR, in ms or s (values > 1 are read as ms)
        FlipAngle : list, array-like
            Flip angle values. Length must equal array.shape[3]
        """
        return cls(array, TR=TR, FlipAngle=FlipAngle)

    def convert(self, b1_map=None, rf_spoiling_phi0_deg=None):
        """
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
        """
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
    """Class for holding multiple numpy arrays simultaneously

    This is essentially a dict with
      1. dot access for array names
      2. a meaningful __repr__ implementation
      3. __eq__ implementation
      4. Method for dumping to pickle file
    """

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
        """
        Dump the contents of this container a pickle file

        Parameters
        ----------
        filename : str
            Output file to write
        """
        with open(filename, "wb") as f:
            pickle.dump(self.__dict__, f)
        return
