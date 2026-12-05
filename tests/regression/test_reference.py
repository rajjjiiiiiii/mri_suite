"""
Regression tests on reference phantoms (see ``phantoms.py``).

Two questions per mapping function:

* **Accuracy:** does it recover the known parameter maps of a synthetic phantom?
* **Stability:** are its outputs the same as the stored reference outputs?
  A failure here means a change altered numerical results.  If that was the
  intent, regenerate with ``generate_reference.py`` and note it in CHANGELOG.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_reference as gen  # noqa: E402
import phantoms  # noqa: E402

CASES = phantoms.CASES
MANIFEST = json.loads(gen.MANIFEST.read_text())

# Stored outputs must agree to this precision across platforms and the
# supported numpy/scipy versions (curve_fit is not bit-reproducible across BLAS).
RTOL = 1e-5
ATOL_FRACTION = 1e-6  # of the reference map's largest magnitude


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """Run each case at most once per test session."""
    cache: dict[str, dict[str, np.ndarray]] = {}
    base = tmp_path_factory.mktemp("regression")

    def get(name: str) -> dict[str, np.ndarray]:
        if name not in cache:
            cache[name] = phantoms.run_case(CASES[name], base / name)
        return cache[name]

    return get


def _check_params():
    for case in CASES.values():
        for check in case.checks:
            marks = (
                [pytest.mark.xfail(reason=check.known_issue, strict=True)]
                if check.known_issue
                else []
            )
            yield pytest.param(case.name, check, id=f"{case.name}-{check.output}", marks=marks)


@pytest.mark.parametrize("name, check", list(_check_params()))
def test_recovers_ground_truth(name, check, outputs):
    out = outputs(name)
    truth = phantoms.simulate(CASES[name])[check.truth]
    assert check.output in out, f"{name}: no output {check.output!r} (have {sorted(out)})"
    err = np.abs(out[check.output] - truth)
    if check.rel is not None:
        med = float(np.median(err / np.abs(truth)))
        assert med <= check.rel, (
            f"{name}.{check.output}: median relative error {med:.4f} > {check.rel}"
        )
    if check.abs is not None:
        med = float(np.median(err))
        assert med <= check.abs, f"{name}.{check.output}: median abs error {med:.4g} > {check.abs}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_stored_reference(name, outputs):
    entry = MANIFEST["Cases"].get(name)
    assert entry, f"no reference for {name!r}: run tests/regression/generate_reference.py {name}"
    with np.load(gen.REFERENCE / entry["File"]) as ref:
        expected = {k: ref[k] for k in ref.files}
    actual = gen.stored_outputs(outputs(name))
    assert sorted(actual) == sorted(expected), f"{name}: output names changed"
    unknown = set(CASES[name].stability) - set(expected)
    assert not unknown, f"{name}: stability tolerance for unknown outputs {sorted(unknown)}"
    changed = []
    for key, exp in expected.items():
        got = actual[key]
        rtol, atol_fraction = CASES[name].stability.get(key, (RTOL, ATOL_FRACTION))
        atol = atol_fraction * float(np.nanmax(np.abs(exp))) if exp.size else 0.0
        if got.shape != exp.shape or not np.allclose(
            got, exp, rtol=rtol, atol=atol, equal_nan=True
        ):
            diff = np.abs(got - exp) if got.shape == exp.shape else None
            changed.append(f"{key} (max diff {np.nanmax(diff):.3g})" if diff is not None else key)
    assert not changed, (
        f"{name}: outputs differ from the stored reference: {', '.join(changed)}.  If this is "
        "intended, run tests/regression/generate_reference.py and record it in CHANGELOG.md."
    )


def test_manifest_matches_files_and_cases():
    assert MANIFEST["SchemaVersion"] == gen.SCHEMA_VERSION
    assert MANIFEST["Seed"] == phantoms.SEED
    assert tuple(MANIFEST["Shape"]) == phantoms.SHAPE
    assert set(MANIFEST["Cases"]) == set(CASES), "regenerate references for added/removed cases"
    for name, entry in MANIFEST["Cases"].items():
        path = gen.REFERENCE / entry["File"]
        assert gen.sha256(path) == entry["SHA256"], f"{path.name} changed outside the generator"
        assert entry["GeneratedWith"]["Version"]
