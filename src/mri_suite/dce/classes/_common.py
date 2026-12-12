"""Shared helpers: DICOM tags carried to outputs, UID generation and time and unit conversion."""

from datetime import time

import pydicom.uid as _dcm_uid

from mri_suite.dce import aif as aif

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
