"""
group_analysis.py — Group-Level Statistical Analysis of Quantitative MRI Parameter Maps
=========================================================================================
Provides voxelwise and ROI-level statistical tools for comparing quantitative
MRI parameter maps across subject groups, including:

  - Voxelwise independent- and paired-samples t-tests with Cohen's d effect
    size maps
  - Non-parametric permutation testing with max-T FWER control
  - Multiple-comparison correction: Benjamini-Hochberg FDR and Bonferroni
  - Threshold-free cluster enhancement (TFCE) for spatial inference
  - ROI-level group comparison: Welch t-test on per-subject (session-
    averaged) means (``roi_mixed_effects``; not a mixed-effects model)
  - Longitudinal paired-change maps with voxelwise significance

Quick start
-----------
    from mri_suite.analysis.group_analysis import GroupAnalysis, voxelwise_ttest
    import numpy as np

    rng = np.random.default_rng(0)
    mask = np.ones((8, 8, 8), dtype=bool)

    # 10 subjects per group, 8x8x8 maps
    group_a = rng.normal(1500, 50, (8, 8, 8, 10))
    group_b = rng.normal(1400, 50, (8, 8, 8, 10))

    result = voxelwise_ttest(group_a, group_b, mask)
    print(result["t_map"].shape)      # (8, 8, 8)
    print(result["cohen_d_map"].mean())

    # Or use the object-oriented interface:
    ga = GroupAnalysis(mask=mask, n_perms=1000)
    ga.add_group("healthy", group_a)
    ga.add_group("patient", group_b)
    ttest_result = ga.run_ttest("healthy", "patient")

Notes
-----
- All voxelwise functions operate only inside the provided boolean mask;
  voxels outside the mask are set to 0.0 (t-maps) or 1.0 (p-maps).
- Permutation testing uses the max-T method (Nichols & Holmes 2002): the
  null distribution is the maximum |t| (two-sided; t or −t for one-sided
  alternatives) across all in-mask voxels per permutation, giving
  FWER-corrected p = (1 + #{max_null ≥ t_obs}) / (1 + n_perms) with strong
  FWER control.
- TFCE scoring follows Smith & Nichols (2009): only positive t-values are
  scored; the function can be called on −t_map to test the negative tail.
- GroupAnalysis.write_results() requires ANTs (antspyx) for NIfTI output and
  raises ImportError with a clear message when ANTs is not installed.

References
----------
Nichols TE & Holmes AP (2002). Nonparametric permutation tests for functional
neuroimaging: a primer with examples. Hum Brain Mapp 15(1):1–25.

Benjamini Y & Hochberg Y (1995). Controlling the false discovery rate: a
practical and powerful approach to multiple testing. J R Stat Soc B 57(1):289–300.

Smith SM & Nichols TE (2009). Threshold-free cluster enhancement: addressing
problems of smoothing, threshold dependence and localisation in cluster
inference. NeuroImage 44(1):83–98.
"""

from __future__ import annotations

__all__ = [
    "voxelwise_ttest",
    "permutation_test",
    "fdr_correction",
    "tfce",
    "roi_mixed_effects",
    "effect_size_interpretation",
    "voxelwise_paired_change",
    "GroupAnalysis",
]

from typing import Any

import numpy as np
from scipy import ndimage
from scipy import stats as scipy_stats

from mri_suite.core.io import image_geometry, save_nifti

# ── Internal helpers ─────────────────────────────────────────────────────────

def _pooled_std(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the pooled standard deviation for Cohen's d along the last axis.

    Both *a* and *b* are (x, y, z, N) arrays.  Returns a (x, y, z) array.
    Division by zero (both groups constant) yields 0.0 rather than NaN so
    that downstream maps remain finite.
    """
    na, nb = a.shape[-1], b.shape[-1]
    var_a = np.var(a, axis=-1, ddof=1)
    var_b = np.var(b, axis=-1, ddof=1)
    pooled = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    return np.where(pooled == 0.0, 1.0, pooled)   # avoid 0/0 → d=0 is fine


# ── Voxelwise t-test ─────────────────────────────────────────────────────────

def voxelwise_ttest(
    group_a: np.ndarray,
    group_b: np.ndarray,
    mask: np.ndarray,
    paired: bool = False,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """
    Voxelwise independent- or paired-samples t-test.

    Parameters
    ----------
    group_a : np.ndarray, shape (x, y, z, N_a)
        Parameter maps for group A.
    group_b : np.ndarray, shape (x, y, z, N_b)
        Parameter maps for group B.  For paired tests N_a must equal N_b.
    mask : np.ndarray, shape (x, y, z), dtype bool
        Brain mask.  Voxels outside the mask are set to 0.0 / 1.0.
    paired : bool
        If True, use a paired t-test (scipy.stats.ttest_rel).
    alternative : str
        One of ``"two-sided"``, ``"less"``, or ``"greater"``.

    Returns
    -------
    dict with keys:

    t_map : np.ndarray (x, y, z)
        Voxelwise t-statistics; 0.0 outside mask.
    p_map : np.ndarray (x, y, z)
        Voxelwise p-values; 1.0 outside mask.
    df : float
        Degrees of freedom (scalar; equal across voxels for balanced designs).
    cohen_d_map : np.ndarray (x, y, z)
        Cohen's d effect size; 0.0 outside mask.
    """
    group_a = np.asarray(group_a, dtype=float)
    group_b = np.asarray(group_b, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    spatial = mask.shape
    t_map = np.zeros(spatial, dtype=float)
    p_map = np.ones(spatial, dtype=float)
    cohen_d_map = np.zeros(spatial, dtype=float)

    # Flatten spatial dims for efficiency
    n_vox = int(np.prod(spatial))
    a_flat = group_a.reshape(n_vox, -1)   # (n_vox, N_a)
    b_flat = group_b.reshape(n_vox, -1)   # (n_vox, N_b)
    mask_flat = mask.ravel()

    in_idx = np.where(mask_flat)[0]

    if in_idx.size == 0:
        na = group_a.shape[-1]
        nb = group_b.shape[-1]
        df = float(na + nb - 2) if not paired else float(na - 1)
        return {"t_map": t_map, "p_map": p_map, "df": df,
                "cohen_d_map": cohen_d_map}

    a_in = a_flat[in_idx]   # (k, N_a)
    b_in = b_flat[in_idx]   # (k, N_b)

    if paired:
        t_vals, p_vals = scipy_stats.ttest_rel(
            a_in, b_in, axis=1, alternative=alternative
        )
        na = group_a.shape[-1]
        df = float(na - 1)
        diff = a_in - b_in
        mean_d = np.mean(diff, axis=1)
        std_d = np.std(diff, axis=1, ddof=1)
        std_d = np.where(std_d == 0.0, 1.0, std_d)
        d_vals = mean_d / std_d
    else:
        t_vals, p_vals = scipy_stats.ttest_ind(
            a_in, b_in, axis=1, equal_var=True, alternative=alternative
        )
        na, nb = group_a.shape[-1], group_b.shape[-1]
        df = float(na + nb - 2)
        mean_a = np.mean(a_in, axis=1)
        mean_b = np.mean(b_in, axis=1)
        pooled = np.sqrt(
            ((na - 1) * np.var(a_in, axis=1, ddof=1) +
             (nb - 1) * np.var(b_in, axis=1, ddof=1)) / (na + nb - 2)
        )
        pooled = np.where(pooled == 0.0, 1.0, pooled)
        d_vals = (mean_a - mean_b) / pooled

    t_map.ravel()[in_idx] = t_vals
    p_map.ravel()[in_idx] = p_vals
    cohen_d_map.ravel()[in_idx] = d_vals

    return {"t_map": t_map, "p_map": p_map, "df": df,
            "cohen_d_map": cohen_d_map}


# ── Permutation test ──────────────────────────────────────────────────────────

def permutation_test(
    group_a: np.ndarray,
    group_b: np.ndarray,
    mask: np.ndarray,
    n_perms: int = 5000,
    seed: int = 42,
    stat: str = "t",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Non-parametric permutation test with max-T FWER control.

    Implements the single-step max-statistic method of Nichols & Holmes
    (2002, Hum Brain Mapp 15:1–25, §"Multiple comparisons"): group labels are
    permuted, and for each permutation the maximum of the (tail-transformed)
    statistic over all in-mask voxels is recorded.  The FWER-corrected p-value
    of voxel v is

        p_FWER(v) = (1 + #{perms: max_null ≥ T_obs(v)}) / (1 + n_perms)

    (the +1 counts the observed labelling, so p is never 0).  For
    ``alternative="two-sided"`` (default) T = |t|; for ``"greater"`` T = t
    (A > B); for ``"less"`` T = −t.

    Parameters
    ----------
    group_a : np.ndarray, shape (x, y, z, N_a)
    group_b : np.ndarray, shape (x, y, z, N_b)
    mask    : np.ndarray, shape (x, y, z), bool
    n_perms : int
        Number of random label permutations.
    seed : int
        Random seed for reproducibility.
    stat : str
        ``"t"`` to use the t-statistic, ``"mean_diff"`` to use the raw mean
        difference as the test statistic.
    alternative : str
        ``"two-sided"`` (default), ``"greater"`` or ``"less"``.
    alpha : float
        FWER level for ``significant_mask`` (default 0.05).

    Returns
    -------
    dict with keys:

    t_obs : np.ndarray (x, y, z)
        Observed (signed) t-statistic (or mean-difference) map; 0.0 outside
        mask.
    p_perm : np.ndarray (x, y, z)
        FWER-corrected max-T permutation p-value map; 1.0 outside mask.
        (Before this fix it was an uncorrected, one-sided p without the +1.)
    p_fwer : np.ndarray (x, y, z)
        Same values as ``p_perm`` (explicitly named).
    p_uncorrected : np.ndarray (x, y, z)
        Per-voxel uncorrected permutation p-value,
        (1 + #{T_perm(v) ≥ T_obs(v)}) / (1 + n_perms); 1.0 outside mask.
    significant_mask : np.ndarray (x, y, z) bool
        Voxels with FWER-corrected p < ``alpha``.
    max_null_distribution : np.ndarray (n_perms,)
        Maximum tail-transformed statistic (max |t| for two-sided) across
        in-mask voxels for each permutation.
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(
            "alternative must be 'two-sided', 'greater' or 'less'; "
            f"got {alternative!r}"
        )
    group_a = np.asarray(group_a, dtype=float)
    group_b = np.asarray(group_b, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    spatial = mask.shape
    n_vox = int(np.prod(spatial))
    na = group_a.shape[-1]
    nb = group_b.shape[-1]

    a_flat = group_a.reshape(n_vox, -1)
    b_flat = group_b.reshape(n_vox, -1)
    mask_flat = mask.ravel()
    in_idx = np.where(mask_flat)[0]

    t_obs_map = np.zeros(spatial, dtype=float)
    p_fwer_map = np.ones(spatial, dtype=float)
    p_unc_map = np.ones(spatial, dtype=float)
    max_null = np.zeros(n_perms, dtype=float)

    if in_idx.size == 0:
        return {
            "t_obs": t_obs_map,
            "p_perm": p_fwer_map,
            "p_fwer": p_fwer_map.copy(),
            "p_uncorrected": p_unc_map,
            "significant_mask": np.zeros(spatial, dtype=bool),
            "max_null_distribution": max_null,
        }

    a_in = a_flat[in_idx]   # (k, N_a)
    b_in = b_flat[in_idx]   # (k, N_b)
    combined = np.concatenate([a_in, b_in], axis=1)   # (k, N_a+N_b)
    n_total = na + nb

    def _stat_from_split(x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
        """Compute per-voxel statistic from (k, na) and (k, nb) arrays."""
        if stat == "mean_diff":
            return np.mean(x_a, axis=1) - np.mean(x_b, axis=1)
        # t-statistic (equal-variance)
        ma = np.mean(x_a, axis=1)
        mb = np.mean(x_b, axis=1)
        var_a = np.var(x_a, axis=1, ddof=1)
        var_b = np.var(x_b, axis=1, ddof=1)
        pooled_se = np.sqrt(
            (((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2)) *
            (1.0 / na + 1.0 / nb)
        )
        pooled_se = np.where(pooled_se == 0.0, 1.0, pooled_se)
        return (ma - mb) / pooled_se

    def _tail(x: np.ndarray) -> np.ndarray:
        if alternative == "two-sided":
            return np.abs(x)
        return x if alternative == "greater" else -x

    # Observed statistic
    t_obs_vals = _stat_from_split(a_in, b_in)
    t_obs_map.ravel()[in_idx] = t_obs_vals
    obs_tail = _tail(t_obs_vals)

    # Permutation loop
    rng = np.random.default_rng(seed)
    exceed_count = np.zeros(in_idx.size, dtype=float)

    for i in range(n_perms):
        perm = rng.permutation(n_total)
        perm_a = combined[:, perm[:na]]
        perm_b = combined[:, perm[na:]]
        perm_tail = _tail(_stat_from_split(perm_a, perm_b))
        max_null[i] = float(np.max(perm_tail))
        exceed_count += perm_tail >= obs_tail

    # FWER-corrected p from the max-statistic null (+1 for the observed labels)
    sorted_null = np.sort(max_null)
    n_ge = n_perms - np.searchsorted(sorted_null, obs_tail, side="left")
    p_fwer_map.ravel()[in_idx] = (1.0 + n_ge) / (1.0 + n_perms)
    p_unc_map.ravel()[in_idx] = (1.0 + exceed_count) / (1.0 + n_perms)

    significant_mask = np.zeros(spatial, dtype=bool)
    significant_mask.ravel()[in_idx] = p_fwer_map.ravel()[in_idx] < alpha

    return {
        "t_obs": t_obs_map,
        "p_perm": p_fwer_map,
        "p_fwer": p_fwer_map.copy(),
        "p_uncorrected": p_unc_map,
        "significant_mask": significant_mask,
        "max_null_distribution": max_null,
    }


# ── FDR correction ────────────────────────────────────────────────────────────

def fdr_correction(
    p_map: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.05,
    method: str = "bh",
) -> dict[str, Any]:
    """
    Multiple-comparison correction over in-mask p-values.

    Parameters
    ----------
    p_map  : np.ndarray (x, y, z)
        Uncorrected voxelwise p-values; values outside mask are ignored.
    mask   : np.ndarray (x, y, z), bool
    alpha  : float
        Family-wise or FDR threshold.
    method : str
        ``"bh"`` for Benjamini-Hochberg FDR, ``"bonferroni"`` for Bonferroni.

    Returns
    -------
    dict with keys:

    p_corrected : np.ndarray (x, y, z)
        Corrected p-values inside mask (adjusted BH p-values or Bonferroni-
        scaled values); 1.0 outside mask.
    significant_mask : np.ndarray (x, y, z) bool
        Voxels passing the corrected threshold.
    threshold : float
        The p-value threshold applied (BH adaptive threshold or alpha/m).
    """
    p_map = np.asarray(p_map, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    spatial = mask.shape
    mask_flat = mask.ravel()
    in_idx = np.where(mask_flat)[0]
    m = in_idx.size

    p_corr_map = np.ones(spatial, dtype=float)
    sig_mask = np.zeros(spatial, dtype=bool)
    threshold = 0.0

    if m == 0:
        return {"p_corrected": p_corr_map, "significant_mask": sig_mask,
                "threshold": threshold}

    p_in = p_map.ravel()[in_idx]

    if method == "bonferroni":
        threshold = alpha / m
        p_corr = np.minimum(p_in * m, 1.0)
        p_corr_map.ravel()[in_idx] = p_corr
        sig_mask.ravel()[in_idx] = p_corr <= alpha

    else:   # Benjamini-Hochberg
        sort_order = np.argsort(p_in)
        ranks = np.arange(1, m + 1, dtype=float)
        sorted_p = p_in[sort_order]

        # BH: find the largest k where p(k) <= k * alpha / m
        bh_threshold_per_rank = ranks * alpha / m
        below = sorted_p <= bh_threshold_per_rank
        if below.any():
            k_max = int(np.max(np.where(below)[0]))
            threshold = float(bh_threshold_per_rank[k_max])
        else:
            k_max = -1
            threshold = 0.0

        # Adjusted BH p-values: p_adj[i] = min_{j>=i} (p(j) * m/j)
        p_adj_sorted = np.minimum.accumulate(
            (sorted_p * m / ranks)[::-1]
        )[::-1]
        p_adj_sorted = np.minimum(p_adj_sorted, 1.0)

        # Unsort
        p_adj = np.empty(m, dtype=float)
        p_adj[sort_order] = p_adj_sorted
        p_corr_map.ravel()[in_idx] = p_adj
        sig_mask.ravel()[in_idx] = p_adj <= alpha

    return {"p_corrected": p_corr_map, "significant_mask": sig_mask,
            "threshold": float(threshold)}


# ── TFCE ──────────────────────────────────────────────────────────────────────

def tfce(
    t_map: np.ndarray,
    mask: np.ndarray,
    E: float = 0.5,
    H: float = 2.0,
    dh: float = 0.1,
) -> np.ndarray:
    """
    Threshold-free cluster enhancement (TFCE).

    Integrates spatial cluster extent and t-statistic height over all
    thresholds, rewarding both large clusters and high peak statistics without
    requiring a single cluster-forming threshold.

    Only positive t-values are scored.  To test the negative tail, pass
    ``-t_map`` instead.

    Parameters
    ----------
    t_map : np.ndarray (x, y, z)
        Voxelwise t-statistic map.
    mask  : np.ndarray (x, y, z), bool
        Brain mask.  Only in-mask voxels are considered.
    E : float
        Cluster-extent exponent (default 0.5).
    H : float
        Height exponent (default 2.0).
    dh : float
        Step size for threshold integration (default 0.1).

    Returns
    -------
    np.ndarray (x, y, z)
        TFCE score map; 0.0 at voxels outside the mask or with t ≤ 0.
    """
    t_map = np.asarray(t_map, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    tfce_map = np.zeros_like(t_map)
    t_masked = np.where(mask, t_map, 0.0)

    t_max = float(np.max(t_masked))
    if t_max <= 0.0:
        return tfce_map

    thresholds = np.arange(dh, t_max + dh, dh)

    for h in thresholds:
        binary = (t_masked >= h).astype(int)
        if not binary.any():
            break
        labeled, n_clusters = ndimage.label(binary)
        if n_clusters == 0:
            continue
        cluster_sizes = ndimage.sum(binary, labeled,
                                    range(1, n_clusters + 1))
        # Map each voxel to its cluster size
        extent_map = np.zeros_like(t_map)
        for ci, sz in enumerate(cluster_sizes, start=1):
            extent_map[labeled == ci] = sz

        tfce_map += (extent_map ** E) * (h ** H) * dh

    return tfce_map


# ── Effect-size interpretation ────────────────────────────────────────────────

def effect_size_interpretation(d: float) -> str:
    """
    Verbal label for Cohen's d effect size magnitude.

    Parameters
    ----------
    d : float
        Cohen's d (signed or unsigned).

    Returns
    -------
    str
        One of ``"negligible"``, ``"small"``, ``"medium"``, or ``"large"``.
    """
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    if abs_d < 0.5:
        return "small"
    if abs_d < 0.8:
        return "medium"
    return "large"


# ── ROI mixed-effects analysis ────────────────────────────────────────────────

def roi_mixed_effects(
    rows: list[dict],
    param: str,
    group_col: str = "group",
    subject_col: str = "subject_id",
    session_col: str = "session_id",
) -> dict[str, Any]:
    """
    Welch two-sample t-test on per-subject means (averaged over sessions); not a mixed-effects model.

    Computes a per-subject mean from ``{param}_mean`` across all sessions,
    then performs a Welch two-sample t-test (``scipy.stats.ttest_ind`` with
    ``equal_var=False``) between the two groups found in ``group_col``.
    Despite the name, no random-effects / mixed model is fitted: averaging
    sessions per subject first is the "summary statistics" approach, which
    discards session-count weighting and within-subject variance.  The name
    is kept for backward compatibility.

    Parameters
    ----------
    rows : list of dict
        Rows from ``QuantSummary.rows`` (or any list of dicts containing at
        least ``{param}_mean``, *subject_col*, *session_col*, and *group_col*).
    param : str
        Parameter name.  The column ``{param}_mean`` must be present.
    group_col : str
        Column name identifying group membership.
    subject_col : str
        Column name for the subject identifier.
    session_col : str
        Column name for the session identifier.

    Returns
    -------
    dict with keys:

    beta : float
        Mean difference (group1 − group0) on per-subject means.
    se : float
        Standard error of the difference.
    t : float
        Welch t-statistic.
    p : float
        Two-sided p-value.
    n_group0 : int
        Number of subjects in group 0 (the alphabetically first group label).
    n_group1 : int
        Number of subjects in group 1.
    cohen_d : float
        Cohen's d for the group difference.
    effect_size_interpretation : str
        Verbal label from :func:`effect_size_interpretation`.
    """
    col = f"{param}_mean"

    # Collect per-subject values grouped by group label
    from collections import defaultdict
    subj_vals: dict[Any, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        grp = row.get(group_col)
        subj = row.get(subject_col)
        val = row.get(col)
        if grp is None or subj is None or val is None:
            continue
        try:
            subj_vals[grp][subj].append(float(val))
        except (TypeError, ValueError):
            continue

    group_labels = sorted(subj_vals.keys())
    if len(group_labels) < 2:
        raise ValueError(
            f"roi_mixed_effects requires exactly 2 groups; "
            f"found: {group_labels}"
        )
    g0, g1 = group_labels[0], group_labels[1]

    means_g0 = np.array([np.mean(v) for v in subj_vals[g0].values()])
    means_g1 = np.array([np.mean(v) for v in subj_vals[g1].values()])

    t_stat, p_val = scipy_stats.ttest_ind(means_g1, means_g0,
                                           equal_var=False)

    beta = float(np.mean(means_g1) - np.mean(means_g0))
    n0, n1 = len(means_g0), len(means_g1)

    # SE of the difference (Welch)
    se = float(np.sqrt(
        np.var(means_g1, ddof=1) / n1 + np.var(means_g0, ddof=1) / n0
    )) if n0 > 1 and n1 > 1 else float("nan")

    # Cohen's d (pooled SD)
    pooled = np.sqrt(
        ((n1 - 1) * np.var(means_g1, ddof=1) +
         (n0 - 1) * np.var(means_g0, ddof=1)) / (n0 + n1 - 2)
    ) if (n0 + n1) > 2 else 1.0
    cohen_d = beta / (pooled if pooled != 0 else 1.0)

    return {
        "beta": beta,
        "se": se,
        "t": float(t_stat),
        "p": float(p_val),
        "n_group0": n0,
        "n_group1": n1,
        "cohen_d": float(cohen_d),
        "effect_size_interpretation": effect_size_interpretation(cohen_d),
    }


# ── Voxelwise paired change ───────────────────────────────────────────────────

def voxelwise_paired_change(
    baseline: np.ndarray,
    followup: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """
    Longitudinal paired-change maps with voxelwise significance.

    Parameters
    ----------
    baseline : np.ndarray, shape (x, y, z, N)
        Baseline parameter maps for N subjects.
    followup : np.ndarray, shape (x, y, z, N)
        Follow-up parameter maps for the same N subjects.
    mask : np.ndarray, shape (x, y, z), bool
        Brain mask.

    Returns
    -------
    dict with keys:

    mean_change_map : np.ndarray (x, y, z)
        Mean (followup − baseline) across subjects; 0.0 outside mask.
    pct_change_map : np.ndarray (x, y, z)
        Percentage change relative to baseline mean; 0.0 outside mask.
    t_map : np.ndarray (x, y, z)
        Paired t-statistic; 0.0 outside mask.
    p_map : np.ndarray (x, y, z)
        Two-sided p-value; 1.0 outside mask.
    significant_mask : np.ndarray (x, y, z) bool
        Voxels with p < 0.05 (uncorrected).
    """
    baseline = np.asarray(baseline, dtype=float)
    followup = np.asarray(followup, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    spatial = mask.shape
    n_vox = int(np.prod(spatial))

    mean_change_map = np.zeros(spatial, dtype=float)
    pct_change_map = np.zeros(spatial, dtype=float)
    t_map_out = np.zeros(spatial, dtype=float)
    p_map_out = np.ones(spatial, dtype=float)

    mask_flat = mask.ravel()
    in_idx = np.where(mask_flat)[0]

    if in_idx.size == 0:
        return {
            "mean_change_map": mean_change_map,
            "pct_change_map": pct_change_map,
            "t_map": t_map_out,
            "p_map": p_map_out,
            "significant_mask": np.zeros(spatial, dtype=bool),
        }

    bl_flat = baseline.reshape(n_vox, -1)[in_idx]   # (k, N)
    fu_flat = followup.reshape(n_vox, -1)[in_idx]   # (k, N)

    diff = fu_flat - bl_flat   # (k, N)
    mean_change = np.mean(diff, axis=1)
    mean_bl = np.mean(bl_flat, axis=1)
    pct_change = np.where(
        mean_bl != 0.0, 100.0 * mean_change / mean_bl, 0.0
    )

    t_vals, p_vals = scipy_stats.ttest_rel(fu_flat, bl_flat, axis=1)

    mean_change_map.ravel()[in_idx] = mean_change
    pct_change_map.ravel()[in_idx] = pct_change
    t_map_out.ravel()[in_idx] = t_vals
    p_map_out.ravel()[in_idx] = p_vals

    significant_mask = p_map_out < 0.05

    return {
        "mean_change_map": mean_change_map,
        "pct_change_map": pct_change_map,
        "t_map": t_map_out,
        "p_map": p_map_out,
        "significant_mask": significant_mask,
    }


# ── Object-oriented interface ─────────────────────────────────────────────────

class GroupAnalysis:
    """
    Object-oriented wrapper for group-level voxelwise analysis.

    Stores named groups of parameter maps and provides methods to run
    statistical comparisons and save results.

    Parameters
    ----------
    mask : np.ndarray (x, y, z), bool
        Brain mask applied to all analyses.
    n_perms : int
        Number of permutations used by :meth:`run_permutation`.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> mask = np.ones((8, 8, 8), dtype=bool)
    >>> ga = GroupAnalysis(mask=mask, n_perms=500)
    >>> ga.add_group("ctrl", rng.normal(1500, 50, (8, 8, 8, 10)))
    >>> ga.add_group("ms",   rng.normal(1400, 50, (8, 8, 8, 10)))
    >>> result = ga.run_ttest("ctrl", "ms")
    >>> result["t_map"].shape
    (8, 8, 8)
    """

    def __init__(self, mask: np.ndarray, n_perms: int = 5000) -> None:
        self.mask = np.asarray(mask, dtype=bool)
        self.n_perms = int(n_perms)
        self._groups: dict[str, np.ndarray] = {}

    def __repr__(self) -> str:  # pragma: no cover
        groups = list(self._groups.keys())
        return (f"GroupAnalysis(mask_shape={self.mask.shape}, "
                f"n_perms={self.n_perms}, groups={groups})")

    def add_group(self, name: str, maps: np.ndarray) -> None:
        """
        Register a group of parameter maps.

        Parameters
        ----------
        name : str
            Group label (e.g. ``"healthy"`` or ``"patient"``).
        maps : np.ndarray, shape (x, y, z, N)
            One map per subject.  The spatial dimensions must match the mask.
        """
        maps = np.asarray(maps, dtype=float)
        if maps.shape[:3] != self.mask.shape:
            raise ValueError(
                f"maps spatial shape {maps.shape[:3]} does not match "
                f"mask shape {self.mask.shape}"
            )
        self._groups[name] = maps

    def _get_groups(self, group_a: str, group_b: str):
        """Retrieve and validate two stored group arrays."""
        if group_a not in self._groups:
            raise KeyError(f"Group '{group_a}' not found.")
        if group_b not in self._groups:
            raise KeyError(f"Group '{group_b}' not found.")
        return self._groups[group_a], self._groups[group_b]

    def run_permutation(self, group_a: str, group_b: str) -> dict[str, Any]:
        """
        Permutation test (max-T) between two registered groups.

        Parameters
        ----------
        group_a : str
            Label of the first group.
        group_b : str
            Label of the second group.

        Returns
        -------
        dict
            Same as :func:`permutation_test`.
        """
        a, b = self._get_groups(group_a, group_b)
        return permutation_test(a, b, self.mask, n_perms=self.n_perms)

    def write_results(self, outdir: str, geometry=None) -> dict[str, str]:
        """
        Save t-map and p-map NIfTI files for the most recently run t-test.

        Requires ``antspyx`` (``import ants``).  Raises :class:`ImportError`
        with a clear install instruction when ANTs is not available.

        Parameters
        ----------
        outdir : str
            Output directory path.  Created if it does not exist.
        geometry : str, ImageGeometry or None
            Geometry for the maps: a reference NIfTI in the analysis space
            (e.g. the template or any subject map) or an ImageGeometry.
            Without it maps are written with 1 mm voxels at the origin.

        Returns
        -------
        dict
            Mapping ``{"t_map": path_str, "p_map": path_str}``.

        Raises
        ------
        RuntimeError
            If no t-test result is cached (call :meth:`run_ttest` first).
        ImportError
            If ``antspyx`` is not installed.
        """
        try:
            import ants  # noqa: F401  (availability check)
        except ImportError as exc:
            raise ImportError(
                "antspyx is required for write_results(). "
                "Install with: pip install antspyx"
            ) from exc

        if not hasattr(self, "_last_ttest"):
            raise RuntimeError(
                "No t-test result cached.  Call run_ttest() first."
            )

        from pathlib import Path
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)

        result = self._last_ttest
        paths: dict[str, str] = {}
        for key in ("t_map", "p_map"):
            path = str(out / f"{key}.nii.gz")
            save_nifti(result[key], path, geometry=image_geometry(geometry))
            paths[key] = path

        return paths

    def run_ttest(self, group_a: str, group_b: str) -> dict[str, Any]:
        """
        Voxelwise independent t-test between two registered groups.

        The result is cached internally for optional use by
        :meth:`write_results`.

        Parameters
        ----------
        group_a : str
            Label of the first group.
        group_b : str
            Label of the second group.

        Returns
        -------
        dict
            Same as :func:`voxelwise_ttest`.
        """
        a, b = self._get_groups(group_a, group_b)
        result = voxelwise_ttest(a, b, self.mask)
        self._last_ttest = result
        return result
