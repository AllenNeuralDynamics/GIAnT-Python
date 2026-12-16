"""Principled user-ROI fluorescence extraction, baseline fitting, Z-detrending, and deconvolution.

Implements variance- and signal-weighted spatial extraction (non-negative
rank-1 footprint + precision-weighted WLS using ``finv`` and SiPM shot-noise
variance), asymmetric-Huber penalized B-spline baseline fitting with optional
axial Z-motion regression, and fast O(T) non-negative AR(1) OASIS
deconvolution for hand-drawn user ROIs (such as somata and dendritic branches).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ...numerics.unmixing import invert_mixing_matrix
from .solver_baseline import fit_ch2_bspline_baseline
from .solver_setup import SolverParams


@dataclass
class RoiExtractionResult:
    """Principled extracted traces for all user ROIs of one trial.

    All trace arrays have shape ``(rois, channels, frames)`` in analysis
    channel order ``[activity, secondary, ...]``; ``snr`` has shape
    ``(rois, channels)``.

    Attributes
    ----------
    f_wls : np.ndarray
        Precision-weighted WLS fluorescence in ROI-sum photon-count units.
    f0 : np.ndarray
        Asymmetric-Huber B-spline baseline ``F0(t)`` (including axial Z-drift
        when ``motion_z`` is supplied).
    df : np.ndarray
        Baseline-subtracted brightness change ``F_wls - F0``.
    dff : np.ndarray
        Relative brightness change ``dF / max(F0, eps)``.
    df_denoised : np.ndarray
        Non-negative AR(1) denoised trace.
    events : np.ndarray
        Deconvolved non-negative event amplitudes.
    sigma : np.ndarray
        Analytical per-frame noise standard deviation of ``f_wls``.
    snr : np.ndarray
        Per-ROI, per-channel signal-to-noise ratio of shape ``(rois, channels)``.
    n_pixels : np.ndarray
        Number of observed ROI pixels per ROI and channel, shape
        ``(rois, channels)``, used to normalize ROI-summed ``f0`` to per-pixel
        ``per_trial_F0``.
    """

    f_wls: np.ndarray
    f0: np.ndarray
    df: np.ndarray
    dff: np.ndarray
    df_denoised: np.ndarray
    events: np.ndarray
    sigma: np.ndarray
    snr: np.ndarray
    n_pixels: np.ndarray


def _learn_nonnegative_footprint(
    px: np.ndarray,
    finv: np.ndarray,
    b_px: np.ndarray,
    v_px: np.ndarray,
    kept: np.ndarray,
    n_iter: int = 8,
) -> np.ndarray:
    """Learn a non-negative unit-sum spatial footprint inside one ROI channel.

    Runs precision-weighted rank-1 non-negative power iteration on the dynamic
    residual ``px - b_px`` so responsive somatic/dendritic pixels dominate
    while dark nuclei, unimaged margins, and static lipofuscin granules are
    automatically down-weighted. Falls back smoothly to SNR-weighted positive
    baseline weights when dynamic activity is absent.

    Parameters
    ----------
    px : np.ndarray
        ROI pixel traces of shape ``(pixels, frames)``.
    finv : np.ndarray
        Per-sample variance multiplier of shape ``(pixels, frames)``.
    b_px : np.ndarray
        Per-pixel baseline of shape ``(pixels,)``.
    v_px : np.ndarray
        Calibrated per-pixel base variance of shape ``(pixels,)`` (including
        empirical noise floor and unmixing variance propagation).
    kept : np.ndarray
        Boolean mask of kept frames of shape ``(frames,)``.
    n_iter : int
        Number of alternating non-negative power-iteration updates.

    Returns
    -------
    np.ndarray
        Unit-sum non-negative spatial weights of shape ``(pixels,)``.
    """
    n_px = px.shape[0]
    if n_px == 0:
        return np.zeros(0, dtype=np.float64)
    if n_px == 1:
        return np.ones(1, dtype=np.float64)

    ok_k = kept & np.any(np.isfinite(px), axis=0)
    if int(ok_k.sum()) < 5:
        base_w = np.maximum(np.nan_to_num(b_px, nan=0.0), 0.0)
        s = float(base_w.sum())
        return base_w / s if s > 0 else np.full(n_px, 1.0 / n_px, dtype=np.float64)

    y = px[:, ok_k]
    f = finv[:, ok_k]
    valid = np.isfinite(y) & np.isfinite(f) & (f > 0.0)
    b_safe = np.maximum(np.nan_to_num(b_px, nan=0.0), 0.0)
    v_safe = np.maximum(np.nan_to_num(v_px, nan=1.0), 1e-12)
    var = np.where(valid, f * v_safe[:, None], np.inf)
    w = np.where(valid, 1.0 / np.maximum(var, 1e-12), 0.0)

    # Unrectified dynamic residual so zero-mean shot noise cancels instead of biasing noisy pixels
    res = np.where(valid, y - b_safe[:, None], 0.0)
    sd = np.sqrt(np.where(valid, var, 1.0))
    # Initialize from SNR-weighted positive excursion above 1 SD
    pos_exc = np.where(valid, np.maximum(res - sd, 0.0), 0.0)
    dyn_energy = np.sum(w * pos_exc, axis=1)
    if float(np.sum(dyn_energy)) <= 0.0:
        # Quiet trial: use precision-weighted positive baseline
        w_sum = np.sum(w, axis=1)
        a = np.where(w_sum > 0.0, b_safe * np.sqrt(w_sum), 0.0)
        s = float(a.sum())
        return a / s if s > 0.0 else np.full(n_px, 1.0 / n_px, dtype=np.float64)

    a = dyn_energy / max(float(dyn_energy.sum()), 1e-12)
    for _ in range(n_iter):
        num_c = np.sum((w * a[:, None]) * res, axis=0)
        den_c = np.sum(w * (a[:, None] ** 2), axis=0)
        c = np.where(den_c > 0.0, np.maximum(num_c / np.maximum(den_c, 1e-12), 0.0), 0.0)
        if float(c.sum()) <= 0.0:
            break
        num_a = np.sum((w * c[None, :]) * res, axis=1)
        den_a = np.sum(w * (c[None, :] ** 2), axis=1)
        a_new = np.where(den_a > 0.0, np.maximum(num_a / np.maximum(den_a, 1e-12), 0.0), 0.0)
        s = float(a_new.sum())
        if s <= 0.0:
            break
        a = a_new / s

    # Blend 10% baseline weight if footprint collapsed to a single noisy pixel
    eff_n = 1.0 / max(float(np.sum(a * a)), 1e-12)
    if eff_n < min(3.0, 0.25 * n_px):
        base_w = np.where(np.sum(w, axis=1) > 0.0, b_safe, 0.0)
        sb = float(base_w.sum())
        if sb > 0.0:
            a = 0.85 * a + 0.15 * (base_w / sb)
            a /= float(a.sum())
    return a


def extract_roi_wls(
    px: np.ndarray,
    finv: np.ndarray | None = None,
    *,
    discard: np.ndarray | None = None,
    unmixing_matrix: tuple[tuple[float, float], tuple[float, float]] | None = None,
    photon_scale: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract variance- and signal-weighted WLS traces for one user ROI.

    Models pixel ``i`` on channel ``k`` as ``y[k, i, t] = a[k, i] * F[k, t] + eps``
    with unit-sum non-negative footprint ``a[k, :]`` (so ``F[k, t]`` is in
    ROI-sum photon-count units) and per-sample SiPM shot-noise variance
    ``finv[i, t] * photon_scale * max(b[k, i], 1)`` (propagated through
    ``M^{-1}`` when ``unmixing_matrix`` is active).

    Parameters
    ----------
    px : np.ndarray
        ROI pixel traces of shape ``(channels, pixels, frames)`` in analysis
        channel order (already unmixed when ``unmixing_matrix`` is set).
    finv : np.ndarray, optional
        Per-pixel, per-frame variance multiplier of shape ``(pixels, frames)``.
        Defaults to ones where ``px`` is finite.
    discard : np.ndarray, optional
        Boolean mask of discarded frames of shape ``(frames,)``.
    unmixing_matrix : tuple of ((float, float), (float, float)), optional
        2x2 forward mixing matrix in analysis order used for analytical
        variance propagation through ``M^{-1}``.
    photon_scale : float
        Raw counts per unit photon pulse (default 25.0).

    Returns
    -------
    f_wls : np.ndarray
        Extracted WLS fluorescence of shape ``(channels, frames)``.
    sigma : np.ndarray
        Analytical per-frame noise SD of shape ``(channels, frames)``.
    footprints : np.ndarray
        Learned unit-sum non-negative spatial weights of shape
        ``(channels, pixels)``.
    """
    arr = np.asarray(px, dtype=np.float64)
    n_ch, n_px, n_t = arr.shape
    f_wls = np.full((n_ch, n_t), np.nan, dtype=np.float64)
    sigma = np.full((n_ch, n_t), np.nan, dtype=np.float64)
    footprints = np.zeros((n_ch, n_px), dtype=np.float64)
    if n_ch == 0 or n_px == 0 or n_t == 0:
        return f_wls, sigma, footprints

    kept = np.ones(n_t, dtype=bool) if discard is None else ~np.asarray(discard, dtype=bool)
    f_arr = (
        np.ones((n_px, n_t), dtype=np.float64)
        if finv is None
        else np.asarray(finv, dtype=np.float64)
    )
    g = max(float(photon_scale), 1e-6)

    # Unbiased quiet-frame resting baseline per pixel (avoids the +0.84 SD
    # positive residual bias of a per-pixel 20th percentile on inactive pixels)
    b_all = np.zeros((n_ch, n_px), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in range(n_ch):
            k_cols = kept & np.any(np.isfinite(arr[k]), axis=0)
            if int(k_cols.sum()) >= 8:
                roi_mean = np.nanmean(arr[k][:, k_cols], axis=0)
                med = float(np.nanmedian(roi_mean))
                mad = float(np.nanmedian(np.abs(roi_mean - med))) * 1.4826
                quiet = roi_mean <= (med + 0.5 * mad)
                if int(quiet.sum()) < 4:
                    quiet = roi_mean <= float(np.nanpercentile(roi_mean, 50))
                b_k = np.nanmean(arr[k][:, k_cols][:, quiet], axis=1)
                miss = ~np.isfinite(b_k)
                if np.any(miss):
                    b_k[miss] = np.nanmedian(arr[k][miss][:, k_cols], axis=1)
            elif np.any(k_cols):
                b_k = np.nanmean(arr[k][:, k_cols], axis=1)
            else:
                b_k = np.nanmedian(arr[k], axis=1)
            b_all[k] = np.maximum(np.nan_to_num(b_k, nan=0.0), 0.0)

    # Propagate per-pixel baseline variance through M^{-1} when unmixing is active
    w_sq: np.ndarray | None = None
    if unmixing_matrix is not None and n_ch >= 2:
        m = np.asarray(unmixing_matrix, dtype=np.float64)
        if not np.array_equal(m, np.eye(2)):
            w_sq = invert_mixing_matrix(m) ** 2

    for k in range(n_ch):
        if w_sq is not None and k < 2:
            v_px_k = g * (
                w_sq[k, 0] * np.maximum(b_all[0], g) + w_sq[k, 1] * np.maximum(b_all[1], g)
            )
        else:
            v_px_k = g * np.maximum(b_all[k], g)
        # Floor per-pixel variance by empirical lag-diff variance (normalized by median finv)
        # so dark pixels with background/readout noise do not receive inflated WLS precision.
        if n_t >= 4:
            dy = np.diff(arr[k], axis=1)
            ok_d = (kept[:-1] & kept[1:])[None, :] & np.isfinite(dy)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med_dy = np.nanmedian(np.where(ok_d, dy, np.nan), axis=1, keepdims=True)
                mad_dy = np.nanmedian(np.where(ok_d, np.abs(dy - med_dy), np.nan), axis=1) * 1.4826
                emp_var = 0.5 * (mad_dy**2)
                med_f = np.nanmedian(
                    np.where(kept[None, :] & np.isfinite(f_arr) & (f_arr > 0.0), f_arr, np.nan),
                    axis=1,
                )
            emp_v0 = np.where(
                np.isfinite(emp_var) & np.isfinite(med_f) & (med_f > 0.0),
                emp_var / med_f,
                0.0,
            )
            v_px_k = np.maximum(v_px_k, emp_v0)

        a = _learn_nonnegative_footprint(arr[k], f_arr, b_all[k], v_px_k, kept)
        footprints[k] = a

        valid = np.isfinite(arr[k]) & np.isfinite(f_arr) & (f_arr > 0.0)
        var = np.where(valid, f_arr * v_px_k[:, None], np.inf)
        prec = np.where(valid, 1.0 / np.maximum(var, 1e-12), 0.0)

        # Model y[k, i, t] = b[k, i] + a[k, i] * dF[k, t] so dark nuclei and
        # static lipofuscin granules never bias F_wls when active pixels drop out.
        res_k = np.where(valid, arr[k] - b_all[k][:, None], 0.0)
        num = np.sum((prec * a[:, None]) * res_k, axis=0)
        den = np.sum(prec * (a[:, None] ** 2), axis=0)
        ok_t = den > 0.0
        b_sum = float(np.sum(b_all[k]))
        f_wls[k, ok_t] = b_sum + num[ok_t] / den[ok_t]
        sigma[k, ok_t] = 1.0 / np.sqrt(den[ok_t])

    if discard is not None:
        bad = np.asarray(discard, dtype=bool)
        f_wls[:, bad] = np.nan
        sigma[:, bad] = np.nan
    return f_wls, sigma, footprints


def fit_roi_baseline(
    f_wls: np.ndarray,
    sigma: np.ndarray,
    *,
    discard: np.ndarray | None = None,
    analyze_hz: float = 200.0,
    baseline_window_s: float = 15.0,
    motion_z: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit asymmetric-Huber B-spline baseline ``F0(t)`` with optional Z-motion drift.

    Parameters
    ----------
    f_wls : np.ndarray
        WLS fluorescence trace of shape ``(frames,)``.
    sigma : np.ndarray
        Per-frame noise SD of shape ``(frames,)``.
    discard : np.ndarray, optional
        Boolean mask of discarded frames of shape ``(frames,)``.
    analyze_hz : float
        Analysis frame rate in Hz.
    baseline_window_s : float
        Physical B-spline baseline window in seconds (default 15.0).
    motion_z : np.ndarray, optional
        Axial Z-shift trace of shape ``(frames,)``; when non-constant, added as
        a zero-mean drift regressor fit on quiet/baseline epochs.

    Returns
    -------
    f0 : np.ndarray
        Fitted baseline ``F0(t)`` of shape ``(frames,)``.
    df : np.ndarray
        Baseline-subtracted ``f_wls - f0`` of shape ``(frames,)``.
    dff : np.ndarray
        Relative ``df / max(f0, eps)`` of shape ``(frames,)``.
    """
    y = np.asarray(f_wls, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    n_t = y.shape[0]
    if n_t == 0 or not np.any(np.isfinite(y)):
        nan = np.full(n_t, np.nan, dtype=np.float64)
        return nan, nan.copy(), nan.copy()

    bad = np.zeros(n_t, dtype=bool) if discard is None else np.asarray(discard, dtype=bool)
    ok = (~bad) & np.isfinite(y)
    if int(ok.sum()) < 4:
        med = float(np.nanmedian(y[ok])) if np.any(ok) else np.nan
        f0 = np.full(n_t, med, dtype=np.float64)
        df = y - f0
        dff = df / np.maximum(np.abs(f0), 1e-6)
        f0[bad] = np.nan
        df[bad] = np.nan
        dff[bad] = np.nan
        return f0, df, dff

    # Build finv = sigma^2 (finite positive on ok frames, huge on bad/missing frames)
    s_med = (
        float(np.nanmedian(s[ok & np.isfinite(s) & (s > 0.0)]))
        if np.any(ok & np.isfinite(s) & (s > 0.0))
        else 1.0
    )
    s_use = np.where(ok & np.isfinite(s) & (s > 0.0), s, s_med)
    finv = np.where(ok, (s_use / max(s_med, 1e-9)) ** 2, 1e12)
    y_fill = np.where(ok, y, float(np.nanmedian(y[ok])))

    z_drift: np.ndarray | None = None
    if motion_z is not None:
        z_arr = np.asarray(motion_z, dtype=np.float64).ravel()
        if z_arr.shape == (n_t,):
            z_ok = ok & np.isfinite(z_arr)
            if int(z_ok.sum()) >= 8 and float(np.nanstd(z_arr[z_ok])) > 1e-9:
                z_mu = float(np.nanmean(z_arr[z_ok]))
                z_sd = float(np.nanstd(z_arr[z_ok]))
                z_drift = np.where(z_ok, (z_arr - z_mu) / z_sd, 0.0)

    sp = SolverParams(
        analyze_hz=float(analyze_hz),
        baseline_window_ch2_s=float(baseline_window_s),
    )
    f0 = fit_ch2_bspline_baseline(
        y_fill[None, :],
        finv[None, :],
        sp,
        min_baseline=1e-6,
        shared_drift=z_drift,
        n_irls=4,
    )[0]
    f0[bad] = np.nan
    df = y - f0
    dff = np.where(np.isfinite(f0) & (f0 > 1e-6), df / np.maximum(f0, 1e-6), np.nan)
    return f0, df, dff


def deconvolve_roi_ar1(
    df: np.ndarray,
    sigma: np.ndarray,
    *,
    discard: np.ndarray | None = None,
    analyze_hz: float = 200.0,
    tau_s: float = 0.35,
    lam_z: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run O(T) non-negative L1-penalized AR(1) OASIS deconvolution on one ROI trace.

    Solves the weighted non-negative AR(1) problem::

        min_{c, s >= 0}  0.5 * sum_t w_t (c_t - y_t)^2 + lam * sum_t s_t
        subject to       c_t = gamma * c_{t-1} + s_t,  s_t >= 0

    using the Pool Adjacent Violators / OASIS active-set algorithm with
    ``gamma = exp(-1 / (tau_s * analyze_hz))``.

    Parameters
    ----------
    df : np.ndarray
        Baseline-subtracted trace of shape ``(frames,)``.
    sigma : np.ndarray
        Per-frame noise SD of shape ``(frames,)``.
    discard : np.ndarray, optional
        Boolean mask of discarded frames of shape ``(frames,)``.
    analyze_hz : float
        Analysis frame rate in Hz.
    tau_s : float
        Indicator exponential decay time constant in seconds.
    lam_z : float
        L1 event penalty multiplier in noise-SD units (default 2.0).

    Returns
    -------
    c : np.ndarray
        Denoised non-negative AR(1) trace of shape ``(frames,)``.
    s : np.ndarray
        Deconvolved non-negative event amplitudes of shape ``(frames,)``.
    snr : float
        Peak-to-noise ratio ``max(c) / median(sigma)`` (0.0 if no events).
    """
    y = np.asarray(df, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    n_t = y.shape[0]
    if n_t == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0

    bad = np.zeros(n_t, dtype=bool) if discard is None else np.asarray(discard, dtype=bool)
    ok = (~bad) & np.isfinite(y)
    if int(ok.sum()) < 2:
        nan = np.full(n_t, np.nan, dtype=np.float64)
        return nan, nan.copy(), 0.0

    # Robust noise SD: use larger of analytical sigma and lag-diff empirical MAD
    valid_sig = ok & np.isfinite(sig) & (sig > 0.0)
    sig_anal = float(np.nanmedian(sig[valid_sig])) if np.any(valid_sig) else np.nan
    dy = np.diff(y)
    ok_d = ok[:-1] & ok[1:]
    sig_emp = (
        float(np.median(np.abs(dy[ok_d] - np.median(dy[ok_d])))) * 1.4826 / np.sqrt(2.0)
        if int(ok_d.sum()) >= 5
        else 0.0
    )
    sig_scale = max(
        sig_anal if np.isfinite(sig_anal) else 0.0,
        sig_emp,
        1e-9,
    )
    # Normalized weights w_t in [0, 1] (0 on missing/discarded frames); floor s_t at
    # least at sig_emp so underestimated analytical noise cannot weaken L1 calibration.
    sig_floor = max(sig_emp, 0.5 * sig_scale)
    s_t = np.where(valid_sig, np.maximum(sig, sig_floor), sig_scale)
    w = np.where(ok, (sig_scale / s_t) ** 2, 0.0)
    y_clean = np.where(ok, y, 0.0)

    gamma = float(np.exp(-1.0 / max(tau_s * analyze_hz, 1e-6)))
    # Matched-filter noise SD of a unit AR(1) kernel g_t = gamma^t is sig_scale / sqrt(1 - gamma^2),
    # so penalizing s_t with lam = lam_z * sig_scale / sqrt(1 - gamma^2) thresholds at ~lam_z SDs.
    lam = max(float(lam_z), 0.0) * sig_scale / np.sqrt(max(1.0 - gamma * gamma, 1e-6))
    mu = np.full(n_t, lam * (1.0 - gamma), dtype=np.float64)
    mu[-1] = lam

    # OASIS active-set pools: each pool stores [v_num, w_den, t_start, length]
    # where v_num = sum_{j=0}^{l-1} w_{t+j} * gamma^j * (y_{t+j} - mu_{t+j}/w_{t+j})
    #             = sum_{j=0}^{l-1} gamma^j * (w_{t+j} * y_{t+j} - mu_{t+j})
    # and   w_den = sum_{j=0}^{l-1} w_{t+j} * gamma^(2*j)
    pools: list[list[float]] = []
    for t in range(n_t):
        pools.append([w[t] * y_clean[t] - mu[t], w[t], float(t), 1.0])
        while len(pools) > 1:
            prev = pools[-2]
            curr = pools[-1]
            g_l = gamma ** prev[3]
            val_prev = prev[0] / prev[1] if prev[1] > 0.0 else 0.0
            val_curr = curr[0] / curr[1] if curr[1] > 0.0 else 0.0
            if val_prev * g_l <= val_curr:
                break
            prev[0] += curr[0] * g_l
            prev[1] += curr[1] * (g_l * g_l)
            prev[3] += curr[3]
            pools.pop()

    c = np.zeros(n_t, dtype=np.float64)
    s_out = np.zeros(n_t, dtype=np.float64)
    for v_num, w_den, t0_f, length_f in pools:
        t0 = int(t0_f)
        length = int(length_f)
        val = max(v_num / w_den, 0.0) if w_den > 0.0 else 0.0
        if val > 0.0:
            c[t0 : t0 + length] = val * (gamma ** np.arange(length, dtype=np.float64))
            if t0 == 0:
                s_out[0] = val
            else:
                s_out[t0] = max(val - gamma * c[t0 - 1], 0.0)

    c[bad] = np.nan
    s_out[bad] = np.nan
    c_max = float(np.nanmax(c[ok])) if np.any(ok) else 0.0
    snr = c_max / sig_scale if np.isfinite(c_max) and c_max > 0.0 else 0.0
    return c, s_out, float(snr)


def extract_user_rois(
    roi_px: list[np.ndarray],
    roi_finv: list[np.ndarray] | None = None,
    *,
    discard: np.ndarray | None = None,
    analyze_hz: float = 200.0,
    tau_s: float = 0.03,
    tau2_s: float = 0.35,
    baseline_window_s: float = 15.0,
    unmixing_matrix: tuple[tuple[float, float], tuple[float, float]] | None = None,
    photon_scale: float = 25.0,
    motion_z: np.ndarray | None = None,
    lam_z: float = 2.0,
) -> RoiExtractionResult:
    """Run full principled extraction (WLS, B-spline F0 + Z-drift, OASIS AR(1)) on user ROIs.

    Parameters
    ----------
    roi_px : list of np.ndarray
        Per-ROI pixel traces, each of shape ``(channels, pixels, frames)`` in
        analysis channel order.
    roi_finv : list of np.ndarray, optional
        Per-ROI variance multipliers, each of shape ``(pixels, frames)``.
    discard : np.ndarray, optional
        Boolean mask of discarded frames of shape ``(frames,)``.
    analyze_hz : float
        Analysis frame rate in Hz.
    tau_s : float
        Activity channel (channel 0) exponential decay constant in seconds.
    tau2_s : float
        Secondary channel (channel 1+) exponential decay constant in seconds.
    baseline_window_s : float
        Physical B-spline baseline window in seconds.
    unmixing_matrix : tuple of ((float, float), (float, float)), optional
        2x2 forward mixing matrix in analysis order.
    photon_scale : float
        Raw counts per unit photon pulse.
    motion_z : np.ndarray, optional
        Axial Z-shift trace of shape ``(frames,)`` for Z-motion detrending.
    lam_z : float
        OASIS L1 event penalty multiplier in noise-SD units.

    Returns
    -------
    RoiExtractionResult
        Extracted WLS, baseline, dF, dFF, denoised, event, noise-SD, and SNR
        arrays for all ROIs.
    """
    n_rois = len(roi_px)
    if n_rois == 0:
        empty3 = np.zeros((0, 0, 0), dtype=np.float64)
        empty2 = np.zeros((0, 0), dtype=np.float64)
        return RoiExtractionResult(
            f_wls=empty3,
            f0=empty3.copy(),
            df=empty3.copy(),
            dff=empty3.copy(),
            df_denoised=empty3.copy(),
            events=empty3.copy(),
            sigma=empty3.copy(),
            snr=empty2,
            n_pixels=empty2.copy(),
        )

    n_ch = int(roi_px[0].shape[0])
    n_t = int(roi_px[0].shape[2])
    f_wls = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    f0 = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    df = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    dff = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    df_den = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    events = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    sigma = np.full((n_rois, n_ch, n_t), np.nan, dtype=np.float64)
    snr = np.zeros((n_rois, n_ch), dtype=np.float64)
    n_pixels = np.zeros((n_rois, n_ch), dtype=np.float64)

    kept_mask = np.ones(n_t, dtype=bool) if discard is None else ~np.asarray(discard, dtype=bool)
    for r, px in enumerate(roi_px):
        finv_r = None if roi_finv is None else roi_finv[r]
        fw, sig, _ = extract_roi_wls(
            px,
            finv_r,
            discard=discard,
            unmixing_matrix=unmixing_matrix,
            photon_scale=photon_scale,
        )
        f_wls[r] = fw
        sigma[r] = sig
        for k in range(n_ch):
            obs_px = np.any(np.isfinite(px[k][:, kept_mask]), axis=1)
            n_pixels[r, k] = float(np.sum(obs_px))
            b_k, df_k, dff_k = fit_roi_baseline(
                fw[k],
                sig[k],
                discard=discard,
                analyze_hz=analyze_hz,
                baseline_window_s=baseline_window_s,
                motion_z=motion_z,
            )
            f0[r, k] = b_k
            df[r, k] = df_k
            dff[r, k] = dff_k
            tau_k = float(tau_s) if k == 0 else float(tau2_s)
            c_k, s_k, snr_k = deconvolve_roi_ar1(
                df_k,
                sig[k],
                discard=discard,
                analyze_hz=analyze_hz,
                tau_s=tau_k,
                lam_z=lam_z,
            )
            df_den[r, k] = c_k
            events[r, k] = s_k
            snr[r, k] = snr_k

    return RoiExtractionResult(
        f_wls=f_wls,
        f0=f0,
        df=df,
        dff=dff,
        df_denoised=df_den,
        events=events,
        sigma=sigma,
        snr=snr,
        n_pixels=n_pixels,
    )


_ROI_EXTRACT_FIELDS = (
    "f_wls",
    "f0",
    "df",
    "dff",
    "df_denoised",
    "events",
    "sigma",
    "snr",
    "n_pixels",
)


def write_roi_extracted(parent: object, result: RoiExtractionResult | None) -> None:
    """Write an optional :class:`RoiExtractionResult` under ``parent/roi_extracted``.

    Parameters
    ----------
    parent : h5py.Group
        Parent HDF5 group (e.g. ``/traces`` or ``/trial``).
    result : RoiExtractionResult or None
        Extraction result; nothing is written when None.
    """
    if result is None:
        return
    g = parent.create_group("roi_extracted")
    for name in _ROI_EXTRACT_FIELDS:
        g[name] = np.asarray(getattr(result, name), dtype=np.float64)


def read_roi_extracted(parent: object) -> RoiExtractionResult | None:
    """Read an optional :class:`RoiExtractionResult` from ``parent/roi_extracted``.

    Parameters
    ----------
    parent : h5py.Group
        Parent HDF5 group (e.g. ``/traces`` or ``/trial``).

    Returns
    -------
    RoiExtractionResult or None
        Loaded extraction result, or None if the group is absent.
    """
    if "roi_extracted" not in parent:
        return None
    g = parent["roi_extracted"]
    return RoiExtractionResult(**{
        name: np.asarray(g[name][()], dtype=np.float64) for name in _ROI_EXTRACT_FIELDS
    })
