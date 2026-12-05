"""
bids_output.py — BIDS-compliant derivative output
===================================================
Writes quantitative parameter maps to BIDS derivative structure with
correct filenames, JSON sidecars (BIDS-compatible), and dataset_description.

BIDS derivative naming (MRI quantitative maps):
    sub-{id}/[ses-{session}/]
        anat/
            sub-{id}_[ses-{session}_]space-{space}_desc-{desc}_{suffix}.nii.gz
            sub-{id}_[ses-{session}_]space-{space}_desc-{desc}_{suffix}.json

Suffixes used
-------------
  T1map, T2map, T2starmap  — relaxometry
  MDmap, FAmap, ADCmap     — diffusion
  Ktmap, vemap, kepmap     — DCE pharmacokinetics
  CBFmap                   — perfusion (ASL)
  MTRmap                   — magnetisation transfer

References
----------
Gorgolewski KJ et al. (2016). The brain imaging data structure. Sci Data 3:160044.
BIDS Extension Proposal 001: Quantitative MRI (qMRI).

Quick start
-----------
    from mri_suite.io.bids_output import BIDSWriter

    writer = BIDSWriter(bids_root="./derivatives/qMRI/")
    writer.write_map(
        arr         = kt_map,
        spacing     = (1.5, 1.5, 4.0),
        origin      = (0, 0, 0),
        subject_id  = "01",
        session_id  = "BL",
        suffix      = "Ktmap",
        meta        = {"Units": "min-1", "SeriesDescription": "Ktrans"},
    )
    writer.write_dataset_description(
        name    = "DCE-MRI Pharmacokinetic Maps",
        authors = ["Raji, A."],
    )
"""



from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from mri_suite.core.io import to_ants
from mri_suite.core.provenance import bids_generated_by, build_provenance

# Mapping from common internal names to BIDS suffix
__all__ = [
    "BIDSWriter",
    "BIDS_SUFFIX_MAP",
]
BIDS_SUFFIX_MAP = {
    "Kt":      "Ktmap",
    "ve":      "vemap",
    "kep":     "kepmap",
    "vp":      "vpmap",
    "T1":      "T1map",
    "T2":      "T2map",
    "T2s":     "T2starmap",
    "adc":     "ADCmap",
    "ADC":     "ADCmap",
    "MD":      "MDmap",
    "FA":      "FAmap",
    "AD":      "ADmap",
    "RD":      "RDmap",
    "cbf":     "CBFmap",
    "CBF":     "CBFmap",
    "ficvf":   "FICVFmap",
    "ODI":     "ODImap",
    "mtr":     "MTRmap",
    "ChiSq":   "ChiSqmap",
    "R2":      "R2map",
    "IAUGCBN":    "IAUGCBNmap",
    "ARIAEmask":  "ARIAEmask",
    "ARIAHmask":  "ARIAHmask",
    "ARIAElabels":"ARIAElabels",
    "ARIAHlabels":   "ARIAHlabels",
    # Correction outputs
    "N4corrected":   "T1w",
    "BiasField":     "BiasField",
    "Gibbs":         "dwi",
    "Rician":        "dwi",
    "B0corr":        "dwi",
    "eddy_corrected":"dwi",
    "Dixon_water":   "water",
    "Dixon_fat":     "fat",
    "Dixon_FF":      "FatFraction",
    "Dixon_B0hz":    "B0map",
    "RETROICOR":     "bold",
    "STC":           "bold",
    "GradCorr":          "dwi",
    # Segmentation ML outputs
    "brain_mask":       "mask",
    "brain_masked":     "T1w",
    "Atropos6":         "dseg",
    "WMH_antsxnet":     "WMHmask",
    "WMH_sysu":         "WMHmask",
    "WMH_shiva":        "WMHmask",
    "WMH_hypermapp3r":  "WMHmask",
    "DeepFLASH":        "dseg",
    "CortThickness":    "thickness",
    "DKT":              "dseg",
    "HOA_subcortical":  "dseg",
    "PVS_mask":         "PVSmask",
    "TumorSeg":         "dseg",
    "vessels":          "angio",
    "cerebellum":           "dseg",
    "mouse_cortthickness":  "thickness",
    "rat_brain_mask":       "mask",
    "mouse_brain_mask":     "mask",
    "mouse_parcellation":   "dseg",
}





class BIDSWriter:
    """
    Write quantitative MRI maps to a BIDS derivatives directory.

    Parameters
    ----------
    bids_root : str
        Root of the BIDS derivatives directory.
    pipeline_name : str
        Name of the analysis pipeline (used in dataset_description.json).
    """

    def __init__(self, bids_root: str, pipeline_name: str = "mri-suite"):
        self.bids_root     = Path(bids_root)
        self.pipeline_name = pipeline_name
        self.bids_root.mkdir(parents=True, exist_ok=True)

    def _subject_dir(
        self,
        subject_id: str,
        session_id: str | None,
        modality: str = "anat",
    ) -> Path:
        """Return (and create) the BIDS subject/session/modality directory."""
        p = self.bids_root / f"sub-{subject_id}"
        if session_id:
            p = p / f"ses-{session_id}"
        p = p / modality
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _bids_filename(
        self,
        subject_id: str,
        session_id: str | None,
        suffix:     str,
        space:      str | None = None,
        desc:       str | None = None,
        ext:        str = ".nii.gz",
    ) -> str:
        """Construct a BIDS-compliant filename."""
        parts = [f"sub-{subject_id}"]
        if session_id:
            parts.append(f"ses-{session_id}")
        if space:
            parts.append(f"space-{space}")
        if desc:
            parts.append(f"desc-{desc}")
        parts.append(suffix)
        return "_".join(parts) + ext

    def write_map(
        self,
        arr:        np.ndarray,
        spacing:    tuple,
        origin:     tuple,
        subject_id: str,
        suffix:     str,
        session_id: str | None = None,
        space:      str | None = None,
        desc:       str | None = None,
        modality:   str = "anat",
        meta:       dict | None = None,
    ) -> Path:
        """
        Write a single parameter map to the BIDS derivatives directory.

        Parameters
        ----------
        arr : np.ndarray (x, y, z)
            Parameter map array.
        spacing : tuple  Voxel spacing in mm.
        origin : tuple   Image origin.
        subject_id : str
        suffix : str
            BIDS suffix (e.g. 'Ktmap').  Use BIDS_SUFFIX_MAP to translate
            internal names, or provide directly.
        session_id : str or None
        space : str or None   e.g. 'MNI152', 'T1w', 'individual'
        desc : str or None    e.g. 'Tofts', 'DKI'
        modality : str        BIDS modality folder. Default 'anat'.
        meta : dict or None   Additional JSON sidecar fields.

        Returns
        -------
        Path  Path to the written NIfTI file.
        """
        # Translate internal name to BIDS suffix if needed
        bids_suffix = BIDS_SUFFIX_MAP.get(suffix, suffix)

        subdir  = self._subject_dir(subject_id, session_id, modality)
        fname   = self._bids_filename(
            subject_id, session_id, bids_suffix, space, desc
        )
        nii_path = subdir / fname
        json_path = nii_path.with_suffix("").with_suffix(".json")

        # Write NIfTI
        # (a PlacedOrigin from mri_suite.core.io.load_ants also carries orientation)
        to_ants(arr, spacing[:3], origin[:3]).to_file(str(nii_path))

        # Write JSON sidecar (BIDS-compliant keys)
        sidecar: dict = {
            "GeneratedBy": bids_generated_by(self.pipeline_name),
            "CreatedAt": datetime.now().isoformat(),
            "Provenance": build_provenance(step="bids_output.write_map", hash_inputs=False),
        }
        if meta:
            sidecar.update(meta)

        json_path.write_text(json.dumps(sidecar, indent=2, default=str))
        return nii_path

    def write_maps_from_dict(
        self,
        maps:       dict[str, np.ndarray],
        spacing:    tuple,
        origin:     tuple,
        subject_id: str,
        session_id: str | None = None,
        space:      str | None = None,
        desc:       str | None = None,
        modality:   str = "anat",
        meta:       dict | None = None,
    ) -> dict[str, Path]:
        """
        Write all maps in a dict (e.g. DCEResult.maps) to BIDS derivatives.

        Returns
        -------
        dict {map_name: output_path}
        """
        out_paths = {}
        for name, arr in maps.items():
            if not isinstance(arr, np.ndarray) or arr.ndim != 3:
                continue
            p = self.write_map(
                arr, spacing, origin, subject_id,
                suffix=name, session_id=session_id,
                space=space, desc=desc, modality=modality, meta=meta,
            )
            out_paths[name] = p
        return out_paths

    def write_dataset_description(
        self,
        name:    str = "qMRI Parameter Maps",
        authors: list[str] | None = None,
    ) -> Path:
        """
        Write dataset_description.json to the BIDS derivatives root.

        Parameters
        ----------
        name : str      Dataset name.
        authors : list  List of author names.

        Returns
        -------
        Path  Path to the written JSON.
        """
        desc = {
            "Name":          name,
            "BIDSVersion":   "1.8.0",
            "DatasetType":   "derivative",
            "GeneratedBy":   [bids_generated_by(self.pipeline_name)],
            "Authors":       authors or [],
            "CreatedAt":     datetime.now().isoformat(),
        }
        p = self.bids_root / "dataset_description.json"
        p.write_text(json.dumps(desc, indent=2))
        return p
