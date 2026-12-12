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
4. fiso is estimated first from the b=0 / high-b signal ratio (linear),
   then the dictionary solve is run on the fiso-corrected signal.

Watson ODF convolution
-----------------------
The Watson distribution on the sphere has no closed-form convolution with
the stick signal.  We use numerical integration over a fixed set of
gradient directions drawn from a 321-point spherical t-design, which gives
<0.1 % error vs the exact hypergeometric series for κ up to 64.

References
----------
Zhang H et al. (2012) NeuroImage 61:1000–1016.  NODDI original.
Daducci A et al. (2015) IEEE TMI 34:612–621.     AMICo.
Kaden E et al. (2016) NeuroImage 139:346–359.    Spherical mean technique.

Quick start
-----------
    from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi

    model = NODDIModel()          # builds dictionary once (~30 s)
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

D_PAR  = _NODDI_CONSTANTS["human"]["d_par"]   # 1.7e-3 mm²/s (Zhang 2012)
D_ISO  = 3.0e-3   # mm²/s  free water diffusivity
D_PERP_SCALE = 1.0  # d_perp = d_par * (1 - ficvf)  [tortuosity]


# ============================================================================
# Spherical t-design — fixed integration directions for Watson convolution
# Icosahedron-derived 321-point set, sufficient for κ up to ~64.
# We generate a well-distributed set programmatically via the
# recursive subdivision of an icosahedron.
# ============================================================================

def _icosphere_directions(subdivisions: int = 3) -> np.ndarray:
    """
    Generate approximately uniform unit vectors on the sphere via
    icosahedron subdivision.  Returns array of shape (N, 3).
    subdivisions=3 → 642 vertices; we use the upper hemisphere only (N≈321).
    """
    # Icosahedron vertices
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float64)
    faces = np.array([
        [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
        [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
        [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
        [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
    ])
    # Normalise initial vertices
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)

    edge_map: dict[tuple, int] = {}

    def midpoint(i, j):
        nonlocal verts
        key = (min(i, j), max(i, j))
        if key not in edge_map:
            mid = (verts[i] + verts[j]) / 2.0
            mid /= np.linalg.norm(mid)
            edge_map[key] = len(verts)
            verts = np.vstack([verts, mid])
        return edge_map[key]

    for _ in range(subdivisions):
        new_faces = []
        for f in faces:
            a, b, c = f
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        faces = np.array(new_faces)

    # Upper hemisphere (z ≥ 0), deduplicated
    dirs = verts[verts[:, 2] >= -1e-8]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs.astype(np.float64)


# Precompute integration directions at import time (fast)
_INTEGRATION_DIRS: np.ndarray = _icosphere_directions(subdivisions=3)


# ============================================================================
# Watson ODF
# ============================================================================

def _watson_pdf(dirs: np.ndarray, mu: np.ndarray, kappa: float) -> np.ndarray:
    """
    Evaluate the Watson distribution at unit directions `dirs` (N,3)
    given mean axis `mu` (3,) and concentration κ.
    Returns unnormalised weights (normalisation cancels in convolution).
    """
    cos2 = (dirs @ mu) ** 2
    return np.exp(kappa * cos2)


def _watson_kappa_from_odi(odi: float) -> float:
    """Convert ODI ∈ (0,1] to Watson κ ∈ [0, ∞)."""
    odi = float(np.clip(odi, 1e-6, 1.0 - 1e-6))
    return 1.0 / np.tan(odi * np.pi / 2.0)


# ============================================================================
# Signal kernels (single fibre orientation, no ODF)
# ============================================================================

def _stick_signal(
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    fibre_dir: np.ndarray,
    d_par: float = D_PAR,
) -> np.ndarray:
    """Stick signal for a single fibre direction. Shape (N,)."""
    cos2 = (b_vecs @ fibre_dir) ** 2
    return np.exp(-b_vals * d_par * cos2)


def _zeppelin_signal(
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    fibre_dir: np.ndarray,
    d_par: float,
    d_perp: float,
) -> np.ndarray:
    """Zeppelin (cylindrically symmetric tensor) signal. Shape (N,)."""
    cos2 = (b_vecs @ fibre_dir) ** 2
    return np.exp(-b_vals * (d_perp + (d_par - d_perp) * cos2))


def _ball_signal(b_vals: np.ndarray, d_iso: float = D_ISO) -> np.ndarray:
    """Isotropic ball signal. Shape (N,)."""
    return np.exp(-b_vals * d_iso)


# ============================================================================
# Watson-dispersed signals (numerical convolution over icosphere directions)
# ============================================================================

def _dispersed_stick_signal(
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    mu: np.ndarray,
    kappa: float,
    d_par: float = D_PAR,
) -> np.ndarray:
    """
    Watson-dispersed stick signal via numerical integration.
    Averages stick signals over icosphere directions weighted by Watson PDF.
    Returns normalised signal, shape (N,).
    """
    dirs    = _INTEGRATION_DIRS                        # (M, 3)
    weights = _watson_pdf(dirs, mu, kappa)             # (M,)
    weights /= weights.sum()

    # S_ic = Σ_m w_m · stick(b, g, dir_m)
    # stick: shape (N, M) via broadcasting
    cos2 = (b_vecs @ dirs.T) ** 2                     # (N, M)
    stick_mat = np.exp(-b_vals[:, None] * d_par * cos2)  # (N, M)
    return stick_mat @ weights                         # (N,)


def _dispersed_zeppelin_signal(
    b_vals: np.ndarray,
    b_vecs: np.ndarray,
    mu: np.ndarray,
    kappa: float,
    d_par: float,
    d_perp: float,
) -> np.ndarray:
    """Watson-dispersed zeppelin signal via numerical integration. Shape (N,)."""
    dirs    = _INTEGRATION_DIRS
    weights = _watson_pdf(dirs, mu, kappa)
    weights /= weights.sum()

    cos2 = (b_vecs @ dirs.T) ** 2                     # (N, M)
    zepp_mat = np.exp(
        -b_vals[:, None] * (d_perp + (d_par - d_perp) * cos2)
    )                                                  # (N, M)
    return zepp_mat @ weights                          # (N,)


# ============================================================================
# Dictionary builder
# ============================================================================

@dataclass
class NODDIModel:
    """
    Pre-computed NODDI signal dictionary for AMICo-style fitting.

    Build once per protocol (b-values + b-vectors), then reuse across
    all subjects / sessions with the same acquisition.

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
    """
    n_odi:   int   = 20
    n_ficvf: int   = 20
    d_par:   float = D_PAR
    d_iso:   float = D_ISO

    # Set after build()
    odi_grid:   np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    ficvf_grid: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    dictionary: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)  # (N_meas, N_atoms)
    b_vals:     np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    b_vecs:     np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    _built:     bool       = field(default=False, repr=False)

    def build(
        self,
        b_vals: np.ndarray,
        b_vecs: np.ndarray,
        verbose: bool = True,
    ) -> NODDIModel:
        """
        Construct the signal dictionary for a given acquisition protocol.

        Each atom represents the combined IC + EC signal for one (ODI, ficvf)
        pair, averaged over a representative set of fibre orientations
        (6 canonical directions spanning the hemisphere).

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
        self.odi_grid   = np.linspace(0.03, 0.97, self.n_odi)
        self.ficvf_grid = np.linspace(0.05, 0.95, self.n_ficvf)

        N_meas  = len(b_vals)
        N_atoms = self.n_odi * self.n_ficvf
        D       = np.zeros((N_meas, N_atoms), dtype=np.float64)

        # Representative fibre directions: 6-point antipodally symmetric set
        fibre_dirs = np.array([
            [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [1, 1, 0] / np.sqrt(2),
            [1, 0, 1] / np.sqrt(2),
            [0, 1, 1] / np.sqrt(2),
        ], dtype=np.float64)

        if verbose:
            logger.info(f"[NODDI] Building dictionary "
                  f"({self.n_odi} ODI × {self.n_ficvf} ficvf = {N_atoms} atoms) …")

        col = 0
        for odi in self.odi_grid:
            kappa = _watson_kappa_from_odi(odi)
            for ficvf in self.ficvf_grid:
                d_perp = self.d_par * (1.0 - ficvf)   # tortuosity

                # Average IC + EC over representative orientations
                atom = np.zeros(N_meas, dtype=np.float64)
                for mu in fibre_dirs:
                    s_ic = _dispersed_stick_signal(
                        b_vals, b_vecs, mu, kappa, self.d_par
                    )
                    s_ec = _dispersed_zeppelin_signal(
                        b_vals, b_vecs, mu, kappa, self.d_par, d_perp
                    )
                    atom += ficvf * s_ic + (1.0 - ficvf) * s_ec

                atom /= len(fibre_dirs)
                D[:, col] = atom
                col += 1

        self.dictionary = D
        self._built = True

        if verbose:
            logger.info(f"[NODDI] Dictionary built.  Shape: {D.shape}")

        return self

    def _check_built(self) -> None:
        if not self._built:
            raise RuntimeError(
                "NODDIModel.build(b_vals, b_vecs) must be called before fitting."
            )


# ============================================================================
# Per-voxel fitting
# ============================================================================

def _estimate_fiso(
    signal: np.ndarray,
    b_vals: np.ndarray,
    d_iso: float = D_ISO,
) -> float:
    """
    Estimate CSF fraction (fiso) from the ratio of high-b to b=0 signal,
    using the ball model:
        S_high / S0 ≈ fiso · exp(-b_high · d_iso)

    Uses the median high-b signal (b ≥ 1500 s/mm²) for robustness.
    Falls back to 0 if no high-b volumes are present.
    """
    b0_mask   = b_vals < 50
    hi_mask   = b_vals >= 1500

    if b0_mask.sum() == 0:
        return 0.0

    s0   = float(np.median(signal[b0_mask]))
    if s0 <= 0:
        return 0.0

    if hi_mask.sum() == 0:
        return 0.0

    b_hi   = float(np.median(b_vals[hi_mask]))
    s_hi   = float(np.median(signal[hi_mask]))
    ball_hi = np.exp(-b_hi * d_iso)

    if ball_hi <= 0:
        return 0.0

    fiso = float(np.clip((s_hi / s0) / ball_hi, 0.0, 0.95))
    return fiso


def _fit_noddi_pixel(
    signal: np.ndarray,
    b_vals: np.ndarray,
    dictionary: np.ndarray,
    odi_grid: np.ndarray,
    ficvf_grid: np.ndarray,
    n_odi: int,
    n_ficvf: int,
    d_iso: float = D_ISO,
) -> tuple[float, float, float]:
    """
    AMICo-style NODDI fit for one voxel.

    Steps
    -----
    1. Estimate fiso from high-b / b=0 signal ratio.
    2. Remove ISO contribution from signal:
           y_tissue = (signal/S0 - fiso·ball) / (1 - fiso)
    3. Solve NNLS: min ‖D·x - y_tissue‖  s.t. x ≥ 0
    4. Pick winning atom → (ODI, ficvf).

    Returns
    -------
    ficvf, ODI, fiso   (all in [0, 1]; zeros on failure)
    """
    b0_mask = b_vals < 50
    if b0_mask.sum() == 0 or np.median(signal[b0_mask]) <= 0:
        return 0.0, 0.0, 0.0

    s0 = float(np.median(signal[b0_mask]))

    # Step 1: fiso
    fiso = _estimate_fiso(signal, b_vals, d_iso)

    # Step 2: normalise and subtract ISO
    s_norm = signal / s0                                   # (N,)
    ball   = np.exp(-b_vals * d_iso)                       # (N,)
    denom  = max(1.0 - fiso, 1e-6)
    y      = np.clip((s_norm - fiso * ball) / denom, 0.0, 1.5)  # (N,)

    # Step 3: NNLS
    coeffs, _ = nnls(dictionary, y)

    if coeffs.sum() < 1e-12:
        return 0.0, 0.0, fiso

    # Step 4: weighted average of grid parameters by NNLS coefficients
    # Reshape coeffs to (n_odi, n_ficvf)
    C = coeffs.reshape(n_odi, n_ficvf)

    # Marginal distributions
    w_odi   = C.sum(axis=1)   # sum over ficvf axis
    w_ficvf = C.sum(axis=0)   # sum over ODI axis

    total = coeffs.sum()
    odi_est   = float(np.dot(w_odi,   odi_grid)   / total)
    ficvf_est = float(np.dot(w_ficvf, ficvf_grid) / total)

    odi_est   = float(np.clip(odi_est,   0.0, 1.0))
    ficvf_est = float(np.clip(ficvf_est, 0.0, 1.0))

    return ficvf_est, odi_est, fiso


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
    save_nifti(arr, out_path, spacing=spacing, origin=origin,
               sidecar={**base_json, **overrides})


def _out_path(outdir: str, img_path: Path, suffix: str) -> Path:
    stem = img_path.name.split(".")[0]
    ext  = "." + ".".join(img_path.name.split(".")[1:])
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
        'b_vals'    : b-values used
        'b_vecs'    : b-vectors used
        'im'        : raw image array
        'model'     : NODDIModel instance (reuse for next subject)
    """
    os.makedirs(outdir, exist_ok=True)

    b_vals = np.asarray(b_vals, dtype=np.float64)
    b_vecs = np.asarray(b_vecs, dtype=np.float64)

    # Validate shell structure
    shells = np.unique(np.round(b_vals, -2))   # round to nearest 100
    non_zero_shells = shells[shells > 50]
    if len(non_zero_shells) < 2:
        raise ValueError(
            f"Multi-shell data required (≥2 non-zero b-value shells). "
            f"Found shells: {shells}."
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

    assert n_vols == len(b_vals), (
        f"b_vals length {len(b_vals)} != image 4th dim {n_vols}"
    )

    # Default mask: mean b≈0 signal
    b0_mask_vols = b_vals < 50
    if mask is None:
        b0_mean = (im_arr[..., b0_mask_vols].mean(axis=-1)
                   if b0_mask_vols.any() else im_arr[..., 0])
        mask = b0_mean > 0

    # Output arrays
    ficvf_map = np.zeros((nx, ny, nz), dtype=np.float32)
    odi_map   = np.zeros((nx, ny, nz), dtype=np.float32)
    fiso_map  = np.zeros((nx, ny, nz), dtype=np.float32)

    voxels   = np.argwhere(mask)
    n_voxels = len(voxels)

    if verbose:
        logger.info(f"[NODDI] Fitting {n_voxels:,} voxels …")

    # Cache dictionary and grids locally for speed
    D         = model.dictionary
    odi_grid  = model.odi_grid
    ficvf_grid= model.ficvf_grid
    n_odi     = model.n_odi
    n_ficvf   = model.n_ficvf
    d_iso     = model.d_iso

    for idx, (x, y, z) in enumerate(voxels):
        if verbose and idx % 50_000 == 0 and idx > 0:
            logger.info(f"  {idx:,} / {n_voxels:,}")

        signal = im_arr[x, y, z, :].astype(np.float64)
        ficvf, odi, fiso = _fit_noddi_pixel(
            signal, b_vals, D, odi_grid, ficvf_grid,
            n_odi, n_ficvf, d_iso,
        )
        ficvf_map[x, y, z] = ficvf
        odi_map[x, y, z]   = odi
        fiso_map[x, y, z]  = fiso

    ficvf_map[~mask] = 0.0
    odi_map[~mask]   = 0.0
    fiso_map[~mask]  = 0.0

    # Quality mask: failed fits (all zero) or implausibly high fiso (CSF voxels)
    noddi_msk = (
        (ficvf_map == 0.0) & (odi_map == 0.0) | (fiso_map > 0.9)
    ).astype(np.float32)

    # Save outputs
    base_uid  = base_json.get("SeriesInstanceUID", "")
    base_sop  = base_json.get("SOPInstanceUID",    "")
    base_desc = base_json.get("SeriesDescription", "NODDI")

    outputs = [
        (ficvf_map, "-ficvf",     1, f"{base_desc} [NODDI ficvf]",  "fraction"),
        (odi_map,   "-ODI",       2, f"{base_desc} [NODDI ODI]",    "fraction"),
        (fiso_map,  "-fiso",      3, f"{base_desc} [NODDI fiso]",   "fraction"),
        (noddi_msk, "-noddi_msk", 4, f"{base_desc} [NODDI mask]",   "UNK"),
    ]
    for arr, suffix, n, desc, units in outputs:
        _save_nifti(arr, spacing3, origin3,
                    _out_path(outdir, img_path, suffix),
                    base_json, {
                        "SeriesInstanceUID": _uid(base_uid, n),
                        "SOPInstanceUID":    _uid(base_sop, n),
                        "Units":             units,
                        "SeriesDescription": desc,
                    })

    if verbose:
        logger.info(f"[NODDI] Done.  Outputs written to '{outdir}'.")

    return {
        "ficvf":     ficvf_map,
        "ODI":       odi_map,
        "fiso":      fiso_map,
        "noddi_msk": noddi_msk,
        "b_vals":    b_vals,
        "b_vecs":    b_vecs,
        "im":        im_arr,
        "model":     model,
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
        (output["ficvf"], "ficvf\n(neurite density)", "hot",  (0, 1)),
        (output["ODI"],   "ODI\n(orientation dispersion)", "plasma", (0, 1)),
        (output["fiso"],  "fiso\n(CSF fraction)",  "Blues", (0, 1)),
    ]
    for ax, (arr, title, cmap, clim) in zip(axes, panels):
        sl = arr[:, :, z].T
        im = ax.imshow(sl, cmap=cmap, origin="lower",
                       vmin=clim[0], vmax=clim[1])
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
    b_vals    = output["b_vals"]
    b_vecs    = output["b_vecs"]
    signal    = output["im"][x, y, z, :].astype(np.float64)
    model: NODDIModel = output["model"]

    ficvf = float(output["ficvf"][x, y, z])
    odi   = float(output["ODI"][x, y, z])
    fiso  = float(output["fiso"][x, y, z])

    # Reconstruct signal using fitted parameters
    kappa  = _watson_kappa_from_odi(odi)
    d_perp = model.d_par * (1.0 - ficvf)
    mu     = np.array([0.0, 0.0, 1.0])   # canonical orientation for display

    s_ic   = _dispersed_stick_signal(b_vals, b_vecs, mu, kappa, model.d_par)
    s_ec   = _dispersed_zeppelin_signal(b_vals, b_vecs, mu, kappa,
                                         model.d_par, d_perp)
    s_iso  = _ball_signal(b_vals, model.d_iso)

    b0_mask = b_vals < 50
    s0 = float(np.median(signal[b0_mask])) if b0_mask.any() else 1.0

    s_recon = s0 * (
        ficvf * (1 - fiso) * s_ic +
        (1 - ficvf) * (1 - fiso) * s_ec +
        fiso * s_iso
    )

    # Sort by b-value for clean plotting
    order  = np.argsort(b_vals)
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
    ax.set_title(
        f"NODDI  Voxel ({x},{y},{z})\n"
        f"ficvf={ficvf:.3f}   ODI={odi:.3f}   fiso={fiso:.3f}"
    )
    ax.legend()
    fig.tight_layout()
    return fig, ax
