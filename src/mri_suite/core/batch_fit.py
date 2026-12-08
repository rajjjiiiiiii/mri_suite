"""
Bounded nonlinear least squares for many voxels at once.

:func:`batch_least_squares` fits the same model to every row of a signal
array with one vectorised Levenberg–Marquardt iteration for all rows, instead
of one ``scipy.optimize.curve_fit`` call per voxel.  Per voxel the work is
the same (a handful of model evaluations per iteration and a small linear
solve), but it runs as a few large NumPy operations, which removes the
per-call overhead that dominates ``curve_fit`` for small models.

Algorithm
---------
Levenberg–Marquardt with Marquardt scaling (damping proportional to the
diagonal of JᵀJ, so parameters of very different size are handled alike):

- the Jacobian is a forward difference with SciPy's default relative step
  (``sqrt(eps) * max(1, |p|)``), stepping inwards at an upper bound;
- box bounds: each step is projected onto the box, and a parameter that sits
  on a bound with the gradient pointing outwards is held fixed for that
  step (an active-set projected LM);
- a step is kept only if it lowers the sum of squares; the damping then
  shrinks (÷3), otherwise it grows (×4) and the step is retried;
- a voxel stops when the cost changes by less than ``ftol`` (relative), the
  step is shorter than ``xtol`` (relative to the parameters), the projected
  gradient is below ``gtol``, or the damping exceeds ``1e10`` (no downhill
  step left).  These match ``curve_fit``'s default tolerances.

Uncertainties are computed as ``curve_fit`` does with
``absolute_sigma=False``: ``sqrt(diag(pinv(JᵀJ) · SSE / (m − n)))``.

The answer agrees with ``curve_fit`` to within the solvers' tolerance for
well-posed fits.  Where a fit has several minima (e.g. magnitude
inversion recovery near a signal null) the two solvers may stop in
different ones, exactly as two runs of either solver from different
starts would.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

_EPS_STEP = np.sqrt(np.finfo(float).eps)
_LAMBDA0 = 1e-3
_LAMBDA_MAX = 1e10


@dataclass
class BatchFit:
    """Result of :func:`batch_least_squares`; one row per voxel."""

    popt: np.ndarray  # (n_vox, n_params)
    perr: np.ndarray  # (n_vox, n_params) 1-sigma; 0 where undefined
    sse: np.ndarray  # (n_vox,) sum of squared residuals (inf: failed)
    converged: np.ndarray  # (n_vox,) bool
    n_iter: np.ndarray  # (n_vox,) iterations used

    @property
    def ok(self) -> np.ndarray:
        """Rows with a finite result."""
        return np.isfinite(self.sse) & np.all(np.isfinite(self.popt), axis=1)


def _evaluate(func, x, p, extra):
    """Model for every row: ``func(x, *columns_of_p, *extra)`` -> (n, m)."""
    with np.errstate(all="ignore"):
        return func(x, *(p[:, [k]] for k in range(p.shape[1])), *extra)


def _rows(x, idx):
    return x[idx] if (x.ndim == 2 and x.shape[0] > 1) else x


def _jacobian(func, x, p, f0, lower, upper, extra):
    n, k = p.shape
    jac = np.empty((n, f0.shape[1], k))
    for j in range(k):
        h = _EPS_STEP * np.maximum(1.0, np.abs(p[:, j]))
        h = np.where(p[:, j] + h > upper[j], -h, h)  # step inwards at an upper bound
        q = p.copy()
        q[:, j] += h
        jac[:, :, j] = (_evaluate(func, x, q, extra) - f0) / h[:, None]
    return jac


def _solve_step(jtj, grad, lam, free):
    """(JᵀJ + λ·diag(JᵀJ)) δ = −g on the free parameters; δ = 0 elsewhere."""
    n, k, _ = jtj.shape
    diag = np.diagonal(jtj, axis1=1, axis2=2)
    scale = np.maximum(diag, 1e-12 * np.max(diag, axis=1, keepdims=True) + 1e-300)
    m = jtj + (lam[:, None] * scale)[:, :, None] * np.eye(k)
    rhs = -grad
    fixed = ~free
    if fixed.any():
        m = np.where(fixed[:, :, None] | fixed[:, None, :], 0.0, m)
        m = m + np.where(fixed, 1.0, 0.0)[:, :, None] * np.eye(k)
        rhs = np.where(fixed, 0.0, rhs)
    bad = ~np.all(np.isfinite(m), axis=(1, 2)) | ~np.all(np.isfinite(rhs), axis=1)
    if bad.any():
        m[bad] = np.eye(k)
        rhs[bad] = 0.0
    return np.linalg.solve(m, rhs[:, :, None])[:, :, 0], bad


def batch_least_squares(
    func: Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    p0: np.ndarray,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    *,
    extra: Sequence[np.ndarray] = (),
    max_iter: int = 200,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
) -> BatchFit:
    """
    Fit ``y[i] ≈ func(x, *p[i], *extra_i)`` for every row ``i``.

    Parameters
    ----------
    func
        Model ``func(x, p_1, ..., p_k, *extra)``.  It is called with each
        parameter as an ``(n_rows, 1)`` column and must broadcast against
        ``x`` to return ``(n_rows, m)``; ordinary NumPy model functions
        written for one voxel usually do.
    x
        ``(m,)`` sampling points shared by all rows, or ``(n_rows, m)``.
    y
        ``(n_rows, m)`` data.
    p0
        ``(n_rows, k)`` starting values (moved inside the bounds).
    bounds
        ``(lower, upper)``, each of length ``k`` (``±inf`` for none).
    extra
        Per-row constants passed after the parameters, each ``(n_rows,)``
        (given to ``func`` as ``(n_rows, 1)`` columns).
    max_iter
        Iterations per row (each tries steps until one lowers the cost).
    ftol, xtol, gtol
        Stopping tolerances (see the module docstring).
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.array(p0, dtype=np.float64, copy=True)
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError("p0 must be (n_rows, n_params) with one row per row of y")
    n, k = p.shape
    m = y.shape[1]
    x = np.asarray(x, dtype=np.float64)
    if bounds is None:
        lower, upper = np.full(k, -np.inf), np.full(k, np.inf)
    else:
        lower = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (k,))
        upper = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (k,))
    extra = [np.asarray(e, dtype=np.float64).reshape(n, 1) for e in extra]
    p = np.clip(p, lower, upper)

    lam = np.full(n, _LAMBDA0)
    n_iter = np.zeros(n, dtype=int)
    converged = np.zeros(n, dtype=bool)
    f = _evaluate(func, x, p, extra)
    r = f - y
    cost = np.sum(r * r, axis=1)
    alive = np.isfinite(cost)
    cost = np.where(alive, cost, np.inf)

    for _ in range(max_iter):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        xi = _rows(x, idx)
        ei = [e[idx] for e in extra]
        pi, fi, ri, ci, li = p[idx], f[idx], r[idx], cost[idx], lam[idx]
        jac = _jacobian(func, xi, pi, fi, lower, upper, ei)
        jac = np.where(np.isfinite(jac), jac, 0.0)
        grad = np.einsum("nmk,nm->nk", jac, ri)
        jtj = np.einsum("nmk,nml->nkl", jac, jac)
        free = ~(((pi <= lower) & (grad > 0)) | ((pi >= upper) & (grad < 0)))
        pg = np.where(free, grad, 0.0)
        gnorm = np.max(np.abs(pg) * np.maximum(np.abs(pi), 1.0), axis=1)

        # inner loop: raise the damping until a step goes downhill (or give up)
        todo = np.ones(idx.size, dtype=bool)
        new_p, new_f, new_r, new_c = pi.copy(), fi.copy(), ri.copy(), ci.copy()
        step_norm = np.zeros(idx.size)
        for _try in range(30):
            t = np.flatnonzero(todo)
            if t.size == 0:
                break
            delta, bad = _solve_step(jtj[t], grad[t], li[t], free[t])
            cand = np.clip(pi[t] + delta, lower, upper)
            fc = _evaluate(func, _rows(xi, t), cand, [e[t] for e in ei])
            rc = fc - y[idx[t]]
            cc = np.sum(rc * rc, axis=1)
            better = np.isfinite(cc) & (cc < ci[t]) & ~bad
            ok = t[better]
            new_p[ok], new_f[ok], new_r[ok], new_c[ok] = (
                cand[better],
                fc[better],
                rc[better],
                cc[better],
            )
            step_norm[ok] = np.linalg.norm(cand[better] - pi[ok], axis=1)
            li[ok] = np.maximum(li[ok] / 3.0, 1e-15)
            todo[ok] = False
            worse = t[~better]
            li[worse] *= 4.0
            todo[worse[li[worse] > _LAMBDA_MAX]] = False

        moved = new_c < ci
        n_iter[idx] += 1
        p[idx], f[idx], r[idx], cost[idx], lam[idx] = new_p, new_f, new_r, new_c, li
        small_cost = moved & ((ci - new_c) <= ftol * ci)
        small_step = moved & (step_norm <= xtol * (xtol + np.linalg.norm(new_p, axis=1)))
        stuck = ~moved  # no downhill step at any damping: a (bounded) minimum
        flat = gnorm <= gtol * np.maximum(ci, 1e-300)
        done = small_cost | small_step | stuck | flat
        converged[idx[done]] = True
        alive[idx[done]] = False

    # uncertainties as curve_fit (absolute_sigma=False)
    perr = np.zeros((n, k))
    good = np.isfinite(cost) & np.all(np.isfinite(p), axis=1)
    if m > k and good.any():
        g = np.flatnonzero(good)
        jac = _jacobian(func, _rows(x, g), p[g], f[g], lower, upper, [e[g] for e in extra])
        jac = np.where(np.isfinite(jac), jac, 0.0)
        cov = np.linalg.pinv(np.einsum("nmk,nml->nkl", jac, jac))
        var = np.diagonal(cov, axis1=1, axis2=2) * (cost[g] / (m - k))[:, None]
        perr[g] = np.sqrt(np.where(var >= 0, var, np.nan))
    perr = np.where(np.isfinite(perr), perr, 0.0)
    return BatchFit(popt=p, perr=perr, sse=cost, converged=converged, n_iter=n_iter)
