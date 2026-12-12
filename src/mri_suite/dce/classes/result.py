"""DCEResult: the maps, fit parameters and writers produced by a DCE run."""

import os
import pickle
from os.path import join

import numpy as np

from mri_suite.dce import aif as aif
from mri_suite.dce.io import nifti_write
from mri_suite.dce.semiquant import add_semiquant_to_result

from ._common import _generate_uid
from .images import ArrayContainer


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


# Wire semi-quantitative metrics onto DCEResult
add_semiquant_to_result(DCEResult)
