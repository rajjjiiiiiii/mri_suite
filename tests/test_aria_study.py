"""run_aria_study: sessions run in time order, each compared with the one before."""

from __future__ import annotations

import pytest

import mri_suite.clinical.aria_analysis as aria_mod
from mri_suite.clinical.aria_analysis import _session_sort_key


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        (["W16", "BL", "W8", "W4"], ["BL", "W4", "W8", "W16"]),
        (["ses-10", "ses-2", "ses-1"], ["ses-1", "ses-2", "ses-10"]),
        (["month12", "month3", "baseline"], ["baseline", "month3", "month12"]),
    ],
)
def test_session_ids_sort_with_numbers_by_value(ids, expected):
    assert sorted(ids, key=_session_sort_key) == expected


class _FakeResult:
    def __init__(self, session_id):
        self.session_id = session_id
        self.output_files = {"FLAIR_registered": f"{session_id}_flair_reg.nii.gz"}
        self.aria_e = {"grade": "None", "n_lesions": 0, "total_volume_mm3": 0.0}
        self.aria_h = {"grade": 0, "n_microhemorrhages": 0, "siderosis_detected": False}


class _FakeARIA:
    """Stands in for ARIAAnalysis: records the order and the baseline of each run."""

    calls: list[tuple[str, str | None]] = []

    def __init__(self, flair_fu, flair_bl=None, session_id="", **kwargs):
        self.session_id = session_id
        _FakeARIA.calls.append((session_id, flair_bl))

    def run(self):
        return _FakeResult(self.session_id)

    def write_report(self, result, prev_result):
        return f"{self.session_id}_report.html"


def test_run_aria_study_runs_w8_before_w16(tmp_path, monkeypatch):
    """Regression: text order ran W16 before W8, so W8 was compared with W16."""
    monkeypatch.setattr(aria_mod, "ARIAAnalysis", _FakeARIA)
    _FakeARIA.calls = []
    sessions = [{"session_id": s, "flair": f"{s}.nii.gz"} for s in ("W16", "BL", "W8")]
    out = aria_mod.run_aria_study(
        [{"subject_id": "sub01", "sessions": sessions}], outdir=str(tmp_path)
    )
    assert [c[0] for c in _FakeARIA.calls] == ["BL", "W8", "W16"]
    assert _FakeARIA.calls[1][1] == "BL_flair_reg.nii.gz"  # W8 against baseline
    assert _FakeARIA.calls[2][1] == "W8_flair_reg.nii.gz"  # W16 against W8
    assert [r["session"] for r in out] == ["BL", "W8", "W16"]
