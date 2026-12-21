"""Acquisition-independent spectral unmixing and variance propagation kernels.

All functions operate on 2-channel data in **analysis order**
``[activity, secondary]`` using a 2x2 mixing matrix ``M`` where::

    [y_act]   [M_00  M_01] [f_act]
    [y_sec] = [M_10  M_11] [f_sec] + static_background + noise

Unmixing is applied strictly to **baseline-subtracted dynamic residuals**
``(y - B)`` and added back onto ``B`` so temporally static non-indicator
emitters (autofluorescence, second harmonic generation, lipofuscin granules)
never distort or drive ``F0`` negative. Noise variances are propagated
analytically through the squared entries of ``M^{-1}``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtri

from ..calibration.estimate import slow_baseline_rows


def invert_mixing_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate and invert a 2x2 spectral mixing matrix.

    Parameters
    ----------
    matrix : array_like of shape (2, 2)
        Forward mixing matrix mapping true indicator signals to measured
        channels.

    Returns
    -------
    np.ndarray
        Float64 inverse matrix ``W = M^{-1}`` of shape ``(2, 2)``.

    Raises
    ------
    ValueError
        If ``matrix`` is not 2x2, contains non-finite values, or is singular.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (2, 2) or not np.all(np.isfinite(m)):
        raise ValueError(f"mixing matrix must be finite 2x2, got shape {m.shape}")
    det = float(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
    if abs(det) <= 1e-6:
        raise ValueError(f"mixing matrix is singular or ill-conditioned (det={det:.3e})")
    return np.array(
        [
            [m[1, 1] / det, -m[0, 1] / det],
            [-m[1, 0] / det, m[0, 0] / det],
        ],
        dtype=np.float64,
    )


def unmix_dynamic_pair(
    y1: np.ndarray,
    y2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply baseline-preserving dynamic spectral unmixing to a 2-channel pair.

    Computes ``y_tilde = B + M^{-1} (Y - B)`` elementwise so static
    non-indicator emitters (autofluorescence, SHG, lipofuscin) remain
    untouched in ``B`` while dynamic cross-channel bleedthrough is removed
    exactly in both directions.

    Parameters
    ----------
    y1, y2 : np.ndarray
        Measured channel 1 (activity) and channel 2 (secondary) arrays of
        identical shape.
    b1, b2 : np.ndarray
        Baseline arrays broadcastable to ``y1`` and ``y2``.
    matrix : np.ndarray
        Forward 2x2 mixing matrix in ``[y1, y2]`` order.

    Returns
    -------
    y1_unmixed, y2_unmixed : np.ndarray
        Baseline-preserving unmixed arrays (float64).
    """
    w = invert_mixing_matrix(matrix)
    b1_a = np.asarray(b1, dtype=np.float64)
    b2_a = np.asarray(b2, dtype=np.float64)
    r1 = np.asarray(y1, dtype=np.float64) - b1_a
    r2 = np.asarray(y2, dtype=np.float64) - b2_a
    # Skip zero-coefficient contributions so 0.0 * NaN never corrupts an uncoupled channel.
    u1 = b1_a + w[0, 0] * r1
    if w[0, 1] != 0.0:
        u1 = u1 + w[0, 1] * r2
    u2 = b2_a + w[1, 1] * r2
    if w[1, 0] != 0.0:
        u2 = u2 + w[1, 0] * r1
    return u1, u2


def propagate_unmixed_variance(
    var1: np.ndarray,
    var2: np.ndarray,
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate independent per-channel noise variances through ``M^{-1}``.

    Parameters
    ----------
    var1, var2 : np.ndarray
        Per-sample noise variance arrays of identical (or broadcastable) shape
        for channel 1 and channel 2.
    matrix : np.ndarray
        Forward 2x2 mixing matrix in ``[var1, var2]`` order.

    Returns
    -------
    v1_unmixed, v2_unmixed : np.ndarray
        Propagated per-sample noise variances (float64).
    """
    w = invert_mixing_matrix(matrix)
    v1 = np.asarray(var1, dtype=np.float64)
    v2 = np.asarray(var2, dtype=np.float64)
    # Skip zero-coefficient terms so 0.0 * NaN never corrupts an uncoupled channel.
    u1 = (w[0, 0] ** 2) * v1
    if w[0, 1] != 0.0:
        u1 = u1 + (w[0, 1] ** 2) * v2
    u2 = (w[1, 1] ** 2) * v2
    if w[1, 0] != 0.0:
        u2 = u2 + (w[1, 0] ** 2) * v1
    return u1, u2


def unmix_traces_1d(
    f1: np.ndarray,
    f2: np.ndarray,
    matrix: np.ndarray,
    baseline_window_frames: int = 1600,
    quantile: float = 0.5,
    bad: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply baseline-preserving dynamic unmixing to 1-D or 2-D ROI/global traces.

    Parameters
    ----------
    f1, f2 : np.ndarray
        Traces of shape ``(frames,)`` or ``(rois, frames)``.
    matrix : np.ndarray
        Forward 2x2 mixing matrix in ``[f1, f2]`` order.
    baseline_window_frames : int
        Slow rolling baseline window in frames.
    quantile : float
        Baseline quantile level in ``(0, 1)``.
    bad : np.ndarray, optional
        Boolean mask of shape ``(frames,)`` marking discarded frames to exclude
        from slow baseline estimation.

    Returns
    -------
    u1, u2 : np.ndarray
        Unmixed traces of the same shape as ``f1`` and ``f2``.

    Raises
    ------
    ValueError
        If ``bad`` is provided and does not have shape ``(frames,)``.
    """
    a1 = np.asarray(f1, dtype=np.float64)
    a2 = np.asarray(f2, dtype=np.float64)
    squeeze = a1.ndim == 1
    if squeeze:
        a1 = a1[None, :]
        a2 = a2[None, :]
    if a1.shape[0] == 0 or a1.shape[1] == 0:
        return (a1[0].copy(), a2[0].copy()) if squeeze else (a1.copy(), a2.copy())
    bad_mask = None
    if bad is not None:
        bad_mask = np.asarray(bad, dtype=bool)
        if bad_mask.shape != (a1.shape[1],):
            raise ValueError(f"bad mask must have shape ({a1.shape[1]},), got {bad_mask.shape}")
    src1 = np.where(bad_mask[None, :], np.nan, a1) if bad_mask is not None else a1
    src2 = np.where(bad_mask[None, :], np.nan, a2) if bad_mask is not None else a2
    # every row at once: the same baselines as slow_baseline_1d row by row
    b1 = slow_baseline_rows(src1, baseline_window_frames, quantile)
    b2 = slow_baseline_rows(src2, baseline_window_frames, quantile)
    u1, u2 = unmix_dynamic_pair(a1, a2, b1, b2, matrix)
    return (u1[0], u2[0]) if squeeze else (u1, u2)


def preclean_activity_movie_80hz(
    act_movie: np.ndarray,
    sec_movie: np.ndarray,
    alpha_sec_to_act: float,
    bad_frames: np.ndarray | None = None,
    align_hz: float = 80.0,
    sec_baseline_window_s: float = 20.0,
    sec_baseline_quantile: float = 0.15,
) -> np.ndarray:
    """Subtract dynamic secondary-channel bleedthrough from an 80 Hz activity movie.

    Designed to run **before** ``slap2-f0`` (``s8_ft``) and localization when
    ``secondary_role == 'calcium'``: removing slow red calcium spikes from the
    green movie prevents them from leaking into ``s8_ft``'s +/-100 ms blind
    window while preserving the activity channel's raw static baseline.

    Operates only on imaged pixels (sparse multi-ROI frames are mostly NaN).

    Parameters
    ----------
    act_movie, sec_movie : np.ndarray
        Registered 80 Hz movies of shape ``(frames, rows, cols)``.
    alpha_sec_to_act : float
        Count-space bleedthrough slope from ``sec_movie`` into ``act_movie``.
    bad_frames : np.ndarray, optional
        Boolean mask of discarded frames (excluded from baseline estimation).
    align_hz : float
        Registered movie frame rate in Hz (default 80.0).
    sec_baseline_window_s : float
        Slow rolling baseline window for ``sec_movie`` in seconds.
    sec_baseline_quantile : float
        Low quantile used for ``sec_movie``'s slow baseline.

    Returns
    -------
    np.ndarray
        Cleaned activity movie (float32, same shape and NaN mask as
        ``act_movie``).
    """
    act = np.asarray(act_movie, dtype=np.float32)
    alpha = float(alpha_sec_to_act)
    if not math.isfinite(alpha) or alpha == 0.0:
        return act.copy()

    sec = np.asarray(sec_movie, dtype=np.float32)
    n_f = act.shape[0]
    ok_f = np.ones(n_f, dtype=bool) if bad_frames is None else ~np.asarray(bad_frames, dtype=bool)
    valid_px = np.any(np.isfinite(act[ok_f]) & np.isfinite(sec[ok_f]), axis=0)
    out = act.copy()
    if not valid_px.any():
        return out

    w = max(16, min(int(round(sec_baseline_window_s * align_hz)), n_f))
    half = w // 2
    step = max(1, w // 8)
    knots = np.unique(np.concatenate([np.arange(0, n_f, step), [n_f - 1]]))

    sec_v = sec[:, valid_px].astype(np.float64)
    if bad_frames is not None:
        sec_v[~ok_f] = np.nan

    if n_f >= 2:
        diffs = np.abs(np.diff(sec_v, axis=0))
        with np.errstate(invalid="ignore"):
            mad_diff = np.nanmedian(diffs, axis=0)
        sd_px = np.where(
            np.isfinite(mad_diff),
            mad_diff / (0.6744897501960817 * math.sqrt(2.0)),
            0.0,
        )
    else:
        sd_px = np.zeros(sec_v.shape[1], dtype=np.float64)

    z_q = float(ndtri(np.clip(sec_baseline_quantile, 1e-6, 1.0 - 1e-6)))
    knot_vals = np.full((knots.size, sec_v.shape[1]), np.nan, dtype=np.float64)
    for i, k in enumerate(knots):
        lo = max(0, int(k) - half)
        hi = min(n_f, int(k) + half + 1)
        seg = sec_v[lo:hi]
        with np.errstate(invalid="ignore"):
            q_lo = np.nanquantile(seg, sec_baseline_quantile, axis=0)
        b_init = q_lo - z_q * sd_px
        # Refine with a symmetric quiet-band mean around b_init so stationary
        # Gaussian noise has zero baseline bias while positive spikes are excluded.
        in_band = np.isfinite(seg) & (np.abs(seg - b_init[None, :]) <= 2.5 * sd_px[None, :])
        cnt = in_band.sum(axis=0)
        band_sum = np.where(in_band, seg, 0.0).sum(axis=0)
        knot_vals[i] = np.where(
            (sd_px > 0.0) & (cnt >= 3),
            band_sum / np.maximum(cnt, 1),
            b_init,
        )

    # Interpolate knot values per pixel across frames
    t_all = np.arange(n_f, dtype=np.float64)
    t_knots = knots.astype(np.float64)
    b_sec = np.empty_like(sec_v)
    for j in range(sec_v.shape[1]):
        col = knot_vals[:, j]
        ok = np.isfinite(col)
        if ok.any():
            b_sec[:, j] = np.interp(t_all, t_knots[ok], col[ok])
        else:
            b_sec[:, j] = 0.0

    # Subtract dynamic secondary component only where both channels are finite
    sec_raw_v = sec[:, valid_px].astype(np.float64)
    act_v = act[:, valid_px].astype(np.float64)
    both = np.isfinite(act_v) & np.isfinite(sec_raw_v)
    cleaned_v = np.where(both, act_v - alpha * (sec_raw_v - b_sec), act_v)
    out[:, valid_px] = cleaned_v.astype(np.float32)
    return out


def inflate_sd_80hz(
    sd_act: np.ndarray,
    var_sec: np.ndarray,
    alpha_sec_to_act: float,
) -> np.ndarray:
    """Inflate an 80 Hz F0-network ``/sd`` map for subtracted secondary-channel noise.

    Parameters
    ----------
    sd_act : np.ndarray
        Activity-channel noise SD map (from ``slap2-f0``).
    var_sec : np.ndarray
        Secondary-channel noise variance map (same shape or broadcastable).
    alpha_sec_to_act : float
        Bleedthrough coefficient subtracted from the activity channel.

    Returns
    -------
    np.ndarray
        Adjusted noise SD map (float32).
    """
    sd = np.asarray(sd_act, dtype=np.float64)
    vs = np.maximum(np.asarray(var_sec, dtype=np.float64), 0.0)
    return np.sqrt(sd * sd + (float(alpha_sec_to_act) ** 2) * vs).astype(np.float32)
