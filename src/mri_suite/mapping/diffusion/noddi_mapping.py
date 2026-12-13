"""
NODDI Mapping — AMICo-style Dictionary Fitting
================================================
Neurite Orientation Dispersion and Density Imaging (NODDI) for multi-shell
DWI data using an AMICo-style (Accelerated Microstructure Imaging via
Convex Optimisation) approach.

Tissue model:  Brain — Stick + Zeppelin + Ball (Zhang et al. 2012)
ODF model:     Watson distribution (single-fiber orientation)
Fitting:       Dictionary-based regularised least squares (no MCMC)

Compartments
------------
  Intra-cellular (IC) — restricted diffusion along neurites
    Stick:      S_ic(b,g) = exp(-b · d_par · (g·n)²)
    Dispersed with Watson ODF (concentration κ, orientation n̂)

  Extra-cellular (EC) — hindered diffusion around neurites
    Zeppelin:   S_ec(b,g) = exp(-b · (d_perp + (d_par-d_perp)·(g·n)²))
    d_perp = d_par · (1 - ficvf)   [tortuosity model]

  CSF / free water (ISO) — isotropic free diffusion
    Ball:       S_iso(b) = exp(-b · d_iso)

Full signal:
    S(b,g) = S0 · [ ficvf·(1-fiso)·S_ic  +  (1-ficvf)·(1-fiso)·S_ec
                    +  fiso·S_iso ]

Free parameters fitted per voxel
---------------------------------
  ficvf : intra-cellular volume fraction  [0, 1]
  ODI   : orientation dispersion index = 2/π · arctan(1/κ)  [0, 1]
  fiso  : isotropic (CSF) volume fraction [0, 1]

Fixed microstructural constants (literature values, brain)
----------------------------------------------------------
  d_par  : 1.7e-3 mm²/s  (parallel diffusivity, axons)
  d_iso  : 3.0e-3 mm²/s  (free water diffusivity at 37 °C)

AMICo dictionary approach
--------------------------
1. Build a grid of (ODI, ficvf) values.
2. For each grid point, compute the predicted normalised signal
   across all (b, g) measurements using numerical Watson convolution.
3. At fit time, solve per voxel:
      min ‖A·x - y‖²  s.t. x ≥ 0, ‖x‖₁ = 1
   where columns of A are dictionary atoms and y is the measured signal.
4. The fibre axis of each voxel comes from a diffusion tensor fit.  The atoms
   are evaluated for that axis, a free-water (ball) column is added, and one
   non-negative least-squares solve gives all three fractions at once:
   fiso is the ball's share of the weights, ficvf and ODI the weighted means
   of the tissue atoms (Daducci et al. 2015).

Watson ODF convolution
-----------------------
The Watson distribution on the sphere has no closed-form convolution with
the stick signal.  The dispersed signal depends only on the angle between
gradient and fibre axis, so it is computed by Gauss-Legendre quadrature over
the fibre's polar angle and a uniform rule over its azimuth, and tabulated per
b-shell against that angle.

References
----------
Zhang H et al. (2012) NeuroImage 61:1000–1016.  NODDI original.
Daducci A et al. (2015) IEEE TMI 34:612–621.     AMICo.
Kaden E et al. (2016) NeuroImage 139:346–359.    Spherical mean technique.

Quick start
-----------
    from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi

    model = NODDIModel()          # kernels are built on first use (a few seconds)
    out   = calculate_noddi(
                "sub01_NODDI.nii.gz",
                b_vals = b_vals,   # shape (N,)
                b_vecs = b_vecs,   # shape (N, 3)
                model  = model,
                outdir = "./noddi/",
            )
    # Output maps: ficvf, ODI, fiso, noddi_msk
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

# ============================================================================
# Physical constants
# ============================================================================
__all__ = [
    "NODDIModel",
    "calculate_noddi",
]

# Default d_par: import from species_params so NODDIModel defaults
# stay in sync with the central constant table.
# Override for NHP (1.5e-3) or rodent (1.2e-3) via NODDIModel(d_par=...).
from mri_suite.core.io import load_ants, save_nifti
from mri_suite.core.species_params import NODDI_CONSTANTS as _NODDI_CONSTANTS

logger = logging.getLogger(__name__)

D_PAR = _NODDI_CONSTANTS["human"]["d_par"]  # 1.7e-3 mm²/s (Zhang 2012)
D_ISO = 3.0e-3  # mm²/s  free water diffusivity
D_PERP_SCALE = 1.0  # d_perp = d_par * (1 - ficvf)  [tortuosity]


# ============================================================================
# Watson-dispersed signals by quadrature
#
# A Watson-dispersed stick or zeppelin is rotationally symmetric about the mean
# fibre axis mu, so its signal for gradient g depends only on b and c = |g . mu|.
# It is computed by Gauss-Legendre quadrature over the polar angle of the fibre
# (Watson weight exp(kappa * cos^2)) and a uniform rule over its azimuth.  This is
# accurate to well below 0.1 % for kappa up to ~60 (ODI down to ~0.01).
# ============================================================================

_N_POLAR = 96  # Gauss-Legendre nodes in t = cos(polar angle), on [-1, 1]
_N_AZIMUTH = 72  # uniform azimuth samples in [0, 2*pi)
_T_NODES, _T_WEIGHTS = np.polynomial.legendre.leggauss(_N_POLAR)
_PHI = np.linspace(0.0, 2.0 * np.pi, _N_AZIMUTH, endpoint=False)

#: Kernel lookup grid in u = c^2 = (g . mu)^2, the variable the signals depend on.
_U_GRID = np.linspace(0.0, 1.0, 129)


def _watson_kappa_from_odi(odi: float) -> float:
    """Convert ODI ∈ (0,1] to Watson κ ∈ [0, ∞)."""
    odi = float(np.clip(odi, 1e-6, 1.0 - 1e-6))
    return 1.0 / np.tan(odi * np.pi / 2.0)


def _dispersed_signal(
    b: np.ndarray,
    c: np.ndarray,
    kappa: float,
    d_par: float,
    d_perp: float,
) -> np.ndarray:
    """Watson-dispersed zeppelin (a stick when ``d_perp = 0``) signal, normalised to S0.

    ``b`` (N,) are b-values (s/mm²) and ``c`` (N,) the cosine between each gradient and
    the mean fibre axis.  Returns shape (N,).
    """
    b = np.asarray(b, dtype=np.float64)[:, None, None]
    c = np.clip(np.abs(np.asarray(c, dtype=np.float64)), 0.0, 1.0)[:, None, None]
    t = _T_NODES[None, :, None]  # cos of the fibre's polar angle from mu
    s = np.sqrt(1.0 - _T_NODES**2)[None, :, None]
    # (g . n) for a fibre n at polar cos t and azimuth phi, with g in the (mu, x) plane
    gn = c * t + np.sqrt(1.0 - c**2) * s * np.cos(_PHI)[None, None, :]
    sig = np.exp(-b * (d_perp + (d_par - d_perp) * gn**2)).mean(axis=2)  # (N, T)
    # Watson weights exp(kappa t^2), scaled by their maximum to avoid overflow
    w = _T_WEIGHTS * np.exp(kappa * (_T_NODES**2 - 1.0))
    # einsum rather than @: numpy on Apple Accelerate flags spurious matmul warnings here
    return np.einsum("nt,t->n", sig, w / w.sum())


def _dispersed_stick_signal(
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    mu: np.ndarray,
    kappa: float,
    d_par: float = D_PAR,
) -> np.ndarray:
    """Watson-dispersed stick signal for fibre axis ``mu``.  Shape (N,)."""
    mu = np.asarray(mu, dtype=np.float64) / np.linalg.norm(mu)
    return _dispersed_signal(b_vals, np.asarray(b_vecs) @ mu, kappa, d_par, 0.0)


def _dispersed_zeppelin_signal(
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    mu: np.ndarray,
    kappa: float,
    d_par: float,
    d_perp: float,
) -> np.ndarray:
    """Watson-dispersed zeppelin signal for fibre axis ``mu``.  Shape (N,)."""
    mu = np.asarray(mu, dtype=np.float64) / np.linalg.norm(mu)
    return _dispersed_signal(b_vals, np.asarray(b_vecs) @ mu, kappa, d_par, d_perp)


def _ball_signal(b_vals: np.ndarray, d_iso: float = D_ISO) -> np.ndarray:
    """Isotropic ball signal. Shape (N,)."""
    return np.exp(-np.asarray(b_vals, dtype=np.float64) * d_iso)


# ============================================================================
# Fibre orientation from a diffusion tensor fit
# ============================================================================


def _principal_directions(
    signals: np.ndarray, b_vals: np.ndarray, b_vecs: np.ndarray
) -> np.ndarray:
    """Principal diffusion direction of each voxel from a log-linear tensor fit.

    ``signals`` is (V, N).  Uses the b ≤ 1600 s/mm² volumes, where the tensor model
    holds, when they include six or more diffusion-weighted directions; otherwise all
    volumes.  Returns unit vectors, shape (V, 3).
    """
    use = b_vals <= 1600
    if np.count_nonzero(use & (b_vals >= 50)) < 6:
        use = np.ones_like(b_vals, dtype=bool)
    b, g = b_vals[use], b_vecs[use]
    design = np.column_stack(
        [
            np.ones_like(b),
            -b * g[:, 0] ** 2,
            -b * g[:, 1] ** 2,
            -b * g[:, 2] ** 2,
            -2 * b * g[:, 0] * g[:, 1],
            -2 * b * g[:, 0] * g[:, 2],
            -2 * b * g[:, 1] * g[:, 2],
        ]
    )
    y = np.log(np.maximum(signals[:, use], 1e-6))
    with np.errstate(all="ignore"):
        coef = y @ np.linalg.pinv(design).T  # (V, 7)
    dxx, dyy, dzz, dxy, dxz, dyz = coef[:, 1:].T
    tensors = np.stack(
        [
            np.stack([dxx, dxy, dxz], -1),
            np.stack([dxy, dyy, dyz], -1),
            np.stack([dxz, dyz, dzz], -1),
        ],
        axis=-2,
    )
    tensors = np.nan_to_num(tensors)
    _, vecs = np.linalg.eigh(tensors)
    return vecs[..., :, -1]  # eigenvector of the largest eigenvalue


# ============================================================================
# Model: rotation-invariant kernels on a grid of (ODI, ficvf)
# ============================================================================


@dataclass
class NODDIModel:
    """
    Pre-computed NODDI signal kernels for AMICO-style fitting.

    Build once per protocol (b-values + b-vectors), then reuse across
    all subjects / sessions with the same acquisition.

    Each atom is the tissue signal (intra- plus extra-cellular) of one
    (ODI, ficvf) grid point.  A Watson-dispersed signal depends only on the
    angle between gradient and fibre axis, so the atoms are tabulated per
    b-shell against that angle and, at fit time, evaluated for each voxel's
    fibre direction (from a diffusion tensor fit).

    Species-specific d_par values
    ------------------------------
    The module default D_PAR = 1.7e-3 mm²/s is validated for human WM
    (Zhang et al. 2012).  Using the wrong d_par systematically biases
    ficvf (intra-cellular fraction) and ODI:

      Species    Field   d_par (mm²/s)   Reference
      ---------  ------  --------------  -------------------------
      Human       3T     1.7e-3          Zhang et al. 2012
      NHP/macaque 3T     1.5e-3          Jbabdi et al. 2015
      Rodent      9.4T   1.2e-3          Jelescu et al. 2016

    Override when working with non-human data:

        from mri_suite.core.species_params import NODDI_CONSTANTS
        model = NODDIModel(d_par=NODDI_CONSTANTS["nhp"]["d_par"])
        model.build(b_vals, b_vecs)

    Parameters
    ----------
    n_odi   : int   Grid points for ODI  (default 20)
    n_ficvf : int   Grid points for ficvf (default 20)
    d_par   : float Parallel diffusivity (mm²/s).  Default 1.7e-3 (human 3T).
                    Use 1.5e-3 for NHP, 1.2e-3 for rodent at 9.4T.
    d_iso   : float Free-water diffusivity (mm²/s).  Default 3.0e-3.
                    Use 2.8e-3 for rodent at very high field (>9T).

    Attributes (after ``build``)
    ----------------------------
    kernels    : (n_shells, n_atoms, len(u grid)) atom signal per shell against
                 u = (g . fibre axis)^2
    shells     : (n_shells,) b-values of the kernels (s/mm², rounded to 10)
    dictionary : (N_meas, n_atoms) atoms averaged over six fibre orientations.
                 Kept for compatibility; the fit does not use it.
    """

    n_odi: int = 20
    n_ficvf: int = 20
    d_par: float = D_PAR
    d_iso: float = D_ISO

    # Set after build()
    odi_grid: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    ficvf_grid: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    kernels: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    shells: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    dictionary: np.ndarray = field(
        default_factory=lambda: np.empty(0), repr=False
    )  # (N_meas, N_atoms), orientation-averaged
    b_vals: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    b_vecs: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    _built: bool = field(default=False, repr=False)
    _kernels_by_u: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    def build(
        self,
        b_vals: np.ndarray,
        b_vecs: np.ndarray,
        verbose: bool = True,
    ) -> NODDIModel:
        """
        Tabulate the signal kernels for a given acquisition protocol.

        Parameters
        ----------
        b_vals : (N,) b-values in s/mm²
        b_vecs : (N, 3) unit gradient directions (image frame)

        Returns
        -------
        self
            For chaining.
        """
        b_vals = np.asarray(b_vals, dtype=np.float64)
        b_vecs = np.asarray(b_vecs, dtype=np.float64)

        if len(b_vals) != len(b_vecs):
            raise ValueError(
                f"b_vals length ({len(b_vals)}) does not match b_vecs length "
                f"({len(b_vecs)}).  Check that your .bval and .bvec files were "
                "generated from the same DWI series and have the same number of volumes."
            )
        if b_vecs.ndim != 2 or b_vecs.shape[1] != 3:
            raise ValueError(
                f"b_vecs must have shape (N, 3), got {b_vecs.shape}.  "
                "In FSL convention: load with np.loadtxt().T to get (N, 3)."
            )

        norms = np.linalg.norm(b_vecs, axis=1, keepdims=True)
        b_vecs = b_vecs / np.where(norms > 0, norms, 1.0)

        self.b_vals = b_vals
        self.b_vecs = b_vecs

        # Parameter grids
        # ODI: avoid 0 (κ→∞, pure stick) and 1 (κ=0, isotropic)
        self.odi_grid = np.linspace(0.03, 0.97, self.n_odi)
        self.ficvf_grid = np.linspace(0.05, 0.95, self.n_ficvf)
        n_atoms = self.n_odi * self.n_ficvf

        self.shells = np.unique(np.round(b_vals[b_vals >= 50], -1))
        c_grid = np.sqrt(_U_GRID)

        if verbose:
            logger.info(
                f"[NODDI] Building kernels ({self.n_odi} ODI × {self.n_ficvf} ficvf = "
                f"{n_atoms} atoms, {len(self.shells)} shells) …"
            )

        kernels = np.zeros((len(self.shells), n_atoms, len(_U_GRID)))
        for s, b in enumerate(self.shells):
            bb = np.full(len(c_grid), b)
            col = 0
            for odi in self.odi_grid:
                kappa = _watson_kappa_from_odi(odi)
                s_ic = _dispersed_signal(bb, c_grid, kappa, self.d_par, 0.0)
                for ficvf in self.ficvf_grid:
                    d_perp = self.d_par * (1.0 - ficvf)  # tortuosity
                    s_ec = _dispersed_signal(bb, c_grid, kappa, self.d_par, d_perp)
                    kernels[s, col] = ficvf * s_ic + (1.0 - ficvf) * s_ec
                    col += 1
        self.kernels = kernels
        self._kernels_by_u = np.ascontiguousarray(kernels.transpose(0, 2, 1))

        # Orientation-averaged atoms (six canonical directions), for compatibility
        fibre_dirs = np.array(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float64
        )
        fibre_dirs /= np.linalg.norm(fibre_dirs, axis=1, keepdims=True)
        self._built = True
        self.dictionary = np.mean([self.atoms(mu) for mu in fibre_dirs], axis=0)

        if verbose:
            logger.info(f"[NODDI] Kernels built.  Shape: {kernels.shape}")

        return self

    def _check_built(self) -> None:
        if not self._built:
            raise RuntimeError("NODDIModel.build(b_vals, b_vecs) must be called before fitting.")

    def atoms(self, fibre_dir: np.ndarray) -> np.ndarray:
        """Tissue atoms for the built protocol and one fibre axis.  Shape (N_meas, n_atoms).

        b≈0 measurements are 1 for every atom.
        """
        self._check_built()
        mu = np.asarray(fibre_dir, dtype=np.float64)
        mu = mu / max(float(np.linalg.norm(mu)), 1e-12)
        u = np.clip((self.b_vecs @ mu) ** 2, 0.0, 1.0)
        out = np.ones((len(self.b_vals), self.kernels.shape[1]))
        shell_of = np.searchsorted(self.shells, np.round(self.b_vals, -1))
        pos = u * (len(_U_GRID) - 1)
        lo = np.minimum(pos.astype(int), len(_U_GRID) - 2)
        frac = pos - lo
        dw = self.b_vals >= 50
        kt = self._kernels_by_u  # (n_shells, n_grid, n_atoms)
        sh, j, f = shell_of[dw], lo[dw], frac[dw][:, None]
        out[dw] = kt[sh, j] * (1.0 - f) + kt[sh, j + 1] * f
        return out

    def predict(
        self,
        ficvf: float,
        odi: float,
        fiso: float,
        fibre_dir: np.ndarray,
        b_vals: np.ndarray | None = None,
        b_vecs: np.ndarray | None = None,
    ) -> np.ndarray:
        """NODDI signal (normalised to S0 = 1) for given parameters and fibre axis.

        Computed directly from the model (not from the tabulated kernels), for the built
        protocol or for ``b_vals``/``b_vecs`` if given.  Useful to simulate data or to
        check a fit.
        """
        if b_vals is None or b_vecs is None:
            self._check_built()
            b_vals, b_vecs = self.b_vals, self.b_vecs
        b_vals = np.asarray(b_vals, dtype=np.float64)
        b_vecs = np.asarray(b_vecs, dtype=np.float64)
        kappa = _watson_kappa_from_odi(odi)
        d_perp = self.d_par * (1.0 - ficvf)
        s_ic = _dispersed_stick_signal(b_vals, b_vecs, fibre_dir, kappa, self.d_par)
        s_ec = _dispersed_zeppelin_signal(b_vals, b_vecs, fibre_dir, kappa, self.d_par, d_perp)
        tissue = ficvf * s_ic + (1.0 - ficvf) * s_ec
        return (1.0 - fiso) * tissue + fiso * _ball_signal(b_vals, self.d_iso)


# ============================================================================
# Per-voxel fitting
# ============================================================================


def _fit_noddi_pixel(
    signal: np.ndarray,
    model: NODDIModel,
    fibre_dir: np.ndarray,
) -> tuple[float, float, float]:
    """
    AMICO-style NODDI fit for one voxel.

    Steps
    -----
    1. Normalise the signal by the median b≈0 signal.
    2. Build the voxel's dictionary: the tissue atoms for its fibre axis, plus
       one free-water (ball) column.
    3. Solve NNLS: min ‖A·x − y‖  s.t. x ≥ 0.
    4. fiso = weight of the ball / total weight; ficvf and ODI are the
       weighted means of the tissue atoms' grid values.

    Returns
    -------
    ficvf, ODI, fiso   (all in [0, 1]; zeros on failure)
    """
    b_vals = model.b_vals
    b0_mask = b_vals < 50
    if b0_mask.sum() == 0 or not np.all(np.isfinite(signal)):
        return 0.0, 0.0, 0.0
    s0 = float(np.median(signal[b0_mask]))
    if s0 <= 0:
        return 0.0, 0.0, 0.0

    y = signal / s0
    atoms = model.atoms(fibre_dir)
    A = np.column_stack([atoms, _ball_signal(b_vals, model.d_iso)])
    coeffs, _ = nnls(A, y)

    total = coeffs.sum()
    if total < 1e-12:
        return 0.0, 0.0, 0.0
    fiso = float(coeffs[-1] / total)
    tissue = coeffs[:-1]
    t_total = tissue.sum()
    if t_total < 1e-12:
        return 0.0, 0.0, fiso

    C = tissue.reshape(model.n_odi, model.n_ficvf)
    odi_est = float(np.dot(C.sum(axis=1), model.odi_grid) / t_total)
    ficvf_est = float(np.dot(C.sum(axis=0), model.ficvf_grid) / t_total)
    return float(np.clip(ficvf_est, 0.0, 1.0)), float(np.clip(odi_est, 0.0, 1.0)), fiso


# ============================================================================
# I/O helpers (consistent with dwi_mapping.py)
# ============================================================================


def _load_image(path: str):
    return load_ants(path, dtype=None)


def _load_json(path: str) -> dict:
    """Load JSON sidecar; return empty dict if absent."""
    stem = Path(path).name.split(".")[0]
    json_path = Path(path).parent / f"{stem}.json"
    if not json_path.exists():
        return {}
    with open(json_path) as fh:
        return json.load(fh)


def _save_nifti(arr, spacing, origin, out_path, base_json, overrides) -> None:
    """Write float32 NIfTI (spacing, origin and orientation) + JSON sidecar."""
    save_nifti(arr, out_path, spacing=spacing, origin=origin, sidecar={**base_json, **overrides})


def _out_path(outdir: str, img_path: Path, suffix: str) -> Path:
    stem = img_path.name.split(".")[0]
    ext = "." + ".".join(img_path.name.split(".")[1:])
    return Path(outdir) / f"{stem}-noddi{suffix}{ext}"


def _uid(base: str, n: int) -> str:
    return f"{base}.{n}"


# ============================================================================
# Public API
# ============================================================================


def calculate_noddi(
    input_image: str,
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    model: NODDIModel | None = None,
    outdir: str = "./",
    mask: np.ndarray | None = None,
    verbose: bool = True,
) -> dict:
    """
    Fit NODDI maps (ficvf, ODI, fiso) from multi-shell DWI data.

    Parameters
    ----------
    input_image : str
        Path to 4-D NIfTI (.nii or .nii.gz).  A JSON sidecar with the
        same stem must exist in the same directory.
    b_vals : array-like, shape (N,)
        b-values in s/mm².  Must include at least two non-zero shells
        (e.g. b=1000 and b=2000) plus b≈0 volumes.
    b_vecs : np.ndarray, shape (N, 3)
        Unit gradient directions in image (voxel) frame.
        b=0 rows may be zero vectors.
    model : NODDIModel or None
        Pre-built NODDIModel instance.  If None, one is built automatically
        from the provided b_vals / b_vecs using default grid sizes (20×20).
        Reuse a pre-built model across subjects sharing the same protocol
        to avoid redundant dictionary construction.
    outdir : str
        Output directory (created if absent).
    mask : np.ndarray or None
        Boolean (x, y, z).  Defaults to mean(b≈0 volumes) > 0.
    verbose : bool
        Print progress.

    Returns
    -------
    dict with keys:
        'ficvf'     : (x, y, z) intra-cellular volume fraction [0, 1]
        'ODI'       : (x, y, z) orientation dispersion index   [0, 1]
        'fiso'      : (x, y, z) isotropic (CSF) fraction       [0, 1]
        'noddi_msk' : (x, y, z) quality mask
        'fibre_dir' : (x, y, z, 3) fibre axis used for each voxel (tensor fit)
        'b_vals'    : b-values used
        'b_vecs'    : b-vectors used
        'im'        : raw image array
        'model'     : NODDIModel instance (reuse for next subject)
    """
    os.makedirs(outdir, exist_ok=True)

    b_vals = np.asarray(b_vals, dtype=np.float64)
    b_vecs = np.asarray(b_vecs, dtype=np.float64)

    # Validate shell structure
    shells = np.unique(np.round(b_vals, -2))  # round to nearest 100
    non_zero_shells = shells[shells > 50]
    if len(non_zero_shells) < 2:
        raise ValueError(
            f"Multi-shell data required (≥2 non-zero b-value shells). Found shells: {shells}."
        )

    # Build model if not provided
    if model is None:
        model = NODDIModel()
        model.build(b_vals, b_vecs, verbose=verbose)
    elif not model._built:
        model.build(b_vals, b_vecs, verbose=verbose)

    # Load image
    img_path = Path(input_image)
    im, im_arr, spacing3, origin3 = _load_image(input_image)
    base_json = _load_json(input_image)
    nx, ny, nz, n_vols = im_arr.shape

    assert n_vols == len(b_vals), f"b_vals length {len(b_vals)} != image 4th dim {n_vols}"

    # Default mask: mean b≈0 signal
    b0_mask_vols = b_vals < 50
    if mask is None:
        b0_mean = im_arr[..., b0_mask_vols].mean(axis=-1) if b0_mask_vols.any() else im_arr[..., 0]
        mask = b0_mean > 0

    # Output arrays
    ficvf_map = np.zeros((nx, ny, nz), dtype=np.float32)
    odi_map = np.zeros((nx, ny, nz), dtype=np.float32)
    fiso_map = np.zeros((nx, ny, nz), dtype=np.float32)

    voxels = np.argwhere(mask)
    n_voxels = len(voxels)

    if verbose:
        logger.info(f"[NODDI] Fitting {n_voxels:,} voxels …")

    # Fibre axis of every voxel from a tensor fit, then one NNLS fit per voxel
    signals = im_arr[voxels[:, 0], voxels[:, 1], voxels[:, 2], :].astype(np.float64)
    fibre_dirs = _principal_directions(signals, b_vals, model.b_vecs)
    fibre_map = np.zeros((nx, ny, nz, 3), dtype=np.float32)

    for idx, ((x, y, z), signal, mu) in enumerate(zip(voxels, signals, fibre_dirs)):
        if verbose and idx % 50_000 == 0 and idx > 0:
            logger.info(f"  {idx:,} / {n_voxels:,}")
        ficvf, odi, fiso = _fit_noddi_pixel(signal, model, mu)
        ficvf_map[x, y, z] = ficvf
        odi_map[x, y, z] = odi
        fiso_map[x, y, z] = fiso
        fibre_map[x, y, z] = mu

    ficvf_map[~mask] = 0.0
    odi_map[~mask] = 0.0
    fiso_map[~mask] = 0.0

    # Quality mask: failed fits (all zero) or implausibly high fiso (CSF voxels)
    noddi_msk = ((ficvf_map == 0.0) & (odi_map == 0.0) | (fiso_map > 0.9)).astype(np.float32)

    # Save outputs
    base_uid = base_json.get("SeriesInstanceUID", "")
    base_sop = base_json.get("SOPInstanceUID", "")
    base_desc = base_json.get("SeriesDescription", "NODDI")

    outputs = [
        (ficvf_map, "-ficvf", 1, f"{base_desc} [NODDI ficvf]", "fraction"),
        (odi_map, "-ODI", 2, f"{base_desc} [NODDI ODI]", "fraction"),
        (fiso_map, "-fiso", 3, f"{base_desc} [NODDI fiso]", "fraction"),
        (noddi_msk, "-noddi_msk", 4, f"{base_desc} [NODDI mask]", "UNK"),
    ]
    for arr, suffix, n, desc, units in outputs:
        _save_nifti(
            arr,
            spacing3,
            origin3,
            _out_path(outdir, img_path, suffix),
            base_json,
            {
                "SeriesInstanceUID": _uid(base_uid, n),
                "SOPInstanceUID": _uid(base_sop, n),
                "Units": units,
                "SeriesDescription": desc,
            },
        )

    if verbose:
        logger.info(f"[NODDI] Done.  Outputs written to '{outdir}'.")

    return {
        "ficvf": ficvf_map,
        "ODI": odi_map,
        "fiso": fiso_map,
        "noddi_msk": noddi_msk,
        "fibre_dir": fibre_map,
        "b_vals": b_vals,
        "b_vecs": b_vecs,
        "im": im_arr,
        "model": model,
    }


# ============================================================================
# Diagnostic plots
# ============================================================================


def plot_noddi_summary(output: dict, z: int = 0) -> tuple:
    """
    Three-panel slice summary: ficvf, ODI, fiso.

    Parameters
    ----------
    output : dict returned by calculate_noddi
    z      : slice index
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    panels = [
        (output["ficvf"], "ficvf\n(neurite density)", "hot", (0, 1)),
        (output["ODI"], "ODI\n(orientation dispersion)", "plasma", (0, 1)),
        (output["fiso"], "fiso\n(CSF fraction)", "Blues", (0, 1)),
    ]
    for ax, (arr, title, cmap, clim) in zip(axes, panels):
        sl = arr[:, :, z].T
        im = ax.imshow(sl, cmap=cmap, origin="lower", vmin=clim[0], vmax=clim[1])
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"NODDI — slice z={z}", y=1.01)
    fig.tight_layout()
    return fig, axes


def plot_noddi_signal(
    output: dict,
    x: int,
    y: int,
    z: int = 0,
) -> tuple:
    """
    Plot measured signal and NODDI model reconstruction for one voxel,
    grouped by b-shell.

    Parameters
    ----------
    output : dict returned by calculate_noddi
    x, y, z : voxel indices
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting

    b_vals = output["b_vals"]
    signal = output["im"][x, y, z, :].astype(np.float64)
    model: NODDIModel = output["model"]

    ficvf = float(output["ficvf"][x, y, z])
    odi = float(output["ODI"][x, y, z])
    fiso = float(output["fiso"][x, y, z])

    # Reconstruct the signal from the fitted parameters and the voxel's fibre axis
    mu = output["fibre_dir"][x, y, z] if "fibre_dir" in output else np.array([0.0, 0.0, 1.0])
    if not np.any(mu):
        mu = np.array([0.0, 0.0, 1.0])

    b0_mask = b_vals < 50
    s0 = float(np.median(signal[b0_mask])) if b0_mask.any() else 1.0

    s_recon = s0 * model.predict(ficvf, odi, fiso, mu, b_vals, model.b_vecs)

    # Sort by b-value for clean plotting
    order = np.argsort(b_vals)
    b_sort = b_vals[order]
    s_sort = signal[order]
    r_sort = s_recon[order]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(b_sort, s_sort, "ko", ms=4, label="Measured", zorder=3)
    ax.semilogy(b_sort, r_sort, "r-", lw=1.5, label="NODDI recon")

    # Shade shells
    shells = np.unique(np.round(b_vals, -2))
    for sh in shells[shells > 50]:
        ax.axvspan(sh - 80, sh + 80, alpha=0.06, color="steelblue")

    ax.set_xlabel("b-value (s/mm²)")
    ax.set_ylabel("Signal (log scale)")
    ax.set_title(f"NODDI  Voxel ({x},{y},{z})\nficvf={ficvf:.3f}   ODI={odi:.3f}   fiso={fiso:.3f}")
    ax.legend()
    fig.tight_layout()
    return fig, ax
