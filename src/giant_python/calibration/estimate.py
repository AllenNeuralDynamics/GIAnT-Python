"""Bleedthrough calibration estimators from registered 80 Hz SLAP2 movies.

Two complementary estimators measure the off-diagonal entries of a rig's
2x2 spectral mixing matrix strictly from **baseline-subtracted dynamic
events**, so temporally static emitters (background autofluorescence, second
harmonic generation, and lipofuscin granules) cancel out:

1. :func:`estimate_soma_bleedthrough`: measures ``red -> green``
   (calcium-to-glutamate) bleedthrough from annotated soma ROIs
   (:attr:`~giant_python.extraction.raster.annotations.UserRoi.is_soma`) in
   dual-labeled recordings. Soma masks are eroded inward to exclude
   perisomatic synapses, lipofuscin puncta and high-motion frames are masked,
   and the regression is restricted to the **post-peak calcium decay tail**
   (avoiding fast coincident glutamate transients at spike onset) with
   errors-in-variables noise-variance correction.
2. :func:`estimate_single_indicator_bleedthrough`: measures ``green -> red``
   bleedthrough from recordings expressing a single dynamic indicator (e.g.,
   iGluSnFR4f with no red fluorophore, or the flipped Wisconsin rig). Active
   events are detected on the source channel and their bleedthrough ratio is
   estimated on **post-peak decay frames** (avoiding peak-selection winner's
   curse) with noise-variance correction and lipofuscin masking.

:func:`calibrate_session` pools events across all trials and both DMD paths
(since both excitation paths share one detection path), reports the DMD1 vs.
DMD2 consistency z-score as a built-in QC check, and returns a
:class:`~giant_python.calibration.unmixing.SessionMeasurement`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import h5py
import numpy as np
from scipy import ndimage, signal

from ..extraction.raster.annotations import read_annotations
from ..extraction.raster.trial import _read_tiff_pages, discard_frames
from ..io.registered_movie import current_movie
from .unmixing import SessionMeasurement

_DMD_RE = re.compile(r"DMD(\d+)", re.IGNORECASE)
_REGISTERED_RE = re.compile(r"_REGISTERED_DOWNSAMPLED-\d+Hz$", re.IGNORECASE)
_MAD_TO_SD = 1.4826


@dataclass(frozen=True)
class SomaCalibrationParams:
    """Parameters for soma-based calcium-to-green bleedthrough estimation.

    Attributes
    ----------
    erode_px : int
        Inward binary erosion of soma masks (pixels) to exclude perisomatic
        synapses and high-gradient edges.
    baseline_window_s : float
        Rolling low-quantile baseline window in seconds.
    baseline_quantile : float
        Quantile used for slow baseline estimation (0 to 1).
    tau_src_s : float
        Expected decay time constant of the source (calcium) indicator, in
        seconds.
    event_z_thresh : float
        Minimum matched-filter Z-score of a detected source-channel spike.
    min_event_sep_s : float
        Minimum separation between detected spike peaks, in seconds.
    decay_start_s : float
        Delay after spike peak before starting the decay-tail regression
        window, in seconds (isolates slow calcium from fast glutamate).
    decay_end_tau : float
        End of the decay-tail window in multiples of ``tau_src_s``.
    max_frame_step_px : float
        Frames with frame-to-frame motion exceeding this threshold are masked.
    motion_buffer_frames : int
        Number of frames masked on each side of a discarded/high-motion frame.
    lipofuscin_z : float
        Robust Z-score threshold on static channel ratio / brightness used to
        flag lipofuscin puncta.
    n_bootstrap : int
        Number of event-bootstrap draws for standard error estimation.
    min_events : int
        Minimum number of events required to pass QC.
    """

    erode_px: int = 2
    baseline_window_s: float = 20.0
    baseline_quantile: float = 0.15
    tau_src_s: float = 0.35
    event_z_thresh: float = 5.0
    min_event_sep_s: float = 0.5
    decay_start_s: float = 0.05
    decay_end_tau: float = 2.0
    max_frame_step_px: float = 0.5
    motion_buffer_frames: int = 2
    lipofuscin_z: float = 6.0
    n_bootstrap: int = 200
    min_events: int = 5


@dataclass(frozen=True)
class SingleIndicatorParams:
    """Parameters for single-indicator (e.g., green-only) bleedthrough estimation.

    Attributes
    ----------
    baseline_window_s : float
        Rolling low-quantile baseline window in seconds.
    baseline_quantile : float
        Quantile used for slow baseline estimation.
    tau_src_s : float
        Expected decay time constant of the active indicator, in seconds.
    event_z_thresh : float
        Minimum matched-filter Z-score of a detected event peak.
    min_event_sep_s : float
        Minimum separation between events at the same active spot, in seconds.
    decay_frames : tuple of int
        Post-peak frame offsets ``(1, 2, ...)`` used for selection-bias-free
        ratio estimation.
    spot_radius_px : int
        Half-width (pixels) of each active spot's readout box.
    subtract_surround : bool
        Subtract a local annular surround trace (scaled by spot/surround mean)
        before event detection and regression to reject global Z-defocus and
        shared motion transients (default True).
    surround_inner_px, surround_outer_px : int
        Inner and outer Chebyshev radii (pixels) of the local surround annulus
        around each spot center.
    max_spots : int
        Maximum number of active spots extracted per trial.
    max_frame_step_px : float
        Frames with frame-to-frame motion exceeding this threshold are masked.
    motion_buffer_frames : int
        Number of frames masked on each side of a discarded/high-motion frame.
    lipofuscin_z : float
        Robust Z-score threshold for masking static bright target-channel
        lipofuscin puncta.
    n_bootstrap : int
        Number of event-bootstrap draws for standard error estimation.
    min_events : int
        Minimum number of events required to pass QC.
    """

    baseline_window_s: float = 5.0
    baseline_quantile: float = 0.20
    tau_src_s: float = 0.030
    event_z_thresh: float = 5.0
    min_event_sep_s: float = 0.15
    decay_frames: tuple[int, ...] = (1, 2)
    spot_radius_px: int = 1
    subtract_surround: bool = True
    surround_inner_px: int = 4
    surround_outer_px: int = 8
    max_spots: int = 60
    max_frame_step_px: float = 0.5
    motion_buffer_frames: int = 2
    lipofuscin_z: float = 6.0
    n_bootstrap: int = 200
    min_events: int = 10


@dataclass
class TrialBleedthroughEstimate:
    """Intermediate per-trial regression moments for pooling across trials/DMDs.

    Attributes
    ----------
    estimate : float
        Noise-corrected bleedthrough slope for this trial (NaN if no events).
    se : float
        Bootstrap standard error for this trial (NaN if < 2 events).
    n_events : int
        Number of qualifying events in this trial.
    num : float
        Numerator sum ``sum(d_tgt * d_src)`` over all qualifying event samples.
    den : float
        Noise-corrected denominator ``sum(d_src^2 - var_src)``.
    event_nums : np.ndarray
        Per-event numerators (for cross-trial event bootstrap).
    event_dens : np.ndarray
        Per-event noise-corrected denominators.
    rising_estimate : float
        Optional rising/peak-phase estimate (for soma glutamate contamination QC).
    quiet_corr : float
        Correlation between target and source on quiet non-event frames.
    lipofuscin_fraction : float
        Fraction of ROI/valid pixels masked as lipofuscin.
    diagnostics : dict
        Additional per-trial QC diagnostics.
    """

    estimate: float
    se: float
    n_events: int
    num: float
    den: float
    event_nums: np.ndarray
    event_dens: np.ndarray
    rising_estimate: float = math.nan
    quiet_corr: float = math.nan
    lipofuscin_fraction: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _robust_sd(x: np.ndarray) -> float:
    """Return the MAD-based robust standard deviation of finite values in ``x``.

    Parameters
    ----------
    x : np.ndarray
        Input samples.

    Returns
    -------
    float
        Robust standard deviation (NaN if fewer than 3 finite samples).
    """
    vals = x[np.isfinite(x)]
    if vals.size < 3:
        return math.nan
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    return _MAD_TO_SD * mad


def _quiet_noise_var(trace: np.ndarray, lag: int = 4) -> float:
    """Estimate the single-frame noise variance from separated-lag differences.

    Registered SLAP2 frames share raw samples across adjacent frames through
    overlapping exponential kernels, creating positive lag-1/lag-2 covariance
    that causes ``Var(diff(x, 1)) / 2`` to underestimate frame variance.
    Using a separated lag (default 4 frames, 50 ms at 80 Hz) avoids kernel
    overlap while remaining insensitive to slow drifts and sparse events.

    Parameters
    ----------
    trace : np.ndarray
        1-D trace (NaNs allowed).
    lag : int
        Frame separation between differenced samples (default 4).

    Returns
    -------
    float
        Estimated per-frame noise variance (>= 0.0).
    """
    x = np.asarray(trace, dtype=np.float64)
    step = max(1, min(int(lag), x.size - 1)) if x.size > 1 else 1
    d = x[step:] - x[:-step]
    sd = _robust_sd(d)
    if not math.isfinite(sd) or sd <= 0.0:
        return 0.0
    return 0.5 * sd * sd


def _short_lag_autocorr(trace: np.ndarray, max_lag: int = 3) -> np.ndarray:
    """Estimate non-negative short-lag autocorrelations on a detrended trace.

    Parameters
    ----------
    trace : np.ndarray
        1-D detrended trace (NaNs allowed).
    max_lag : int
        Number of positive lags to estimate (default 3).

    Returns
    -------
    np.ndarray
        Array of shape ``(max_lag,)`` with estimated correlations clipped to
        ``[0, 0.95]``.
    """
    x = np.asarray(trace, dtype=np.float64)
    out = np.zeros(max_lag, dtype=np.float64)
    ok = np.isfinite(x)
    if int(ok.sum()) < max_lag + 10:
        return out
    # Clip extreme positive spikes when estimating quiet noise autocorrelation
    med = float(np.median(x[ok]))
    sd = _robust_sd(x[ok])
    if not (math.isfinite(sd) and sd > 0.0):
        return out
    xc = np.where(ok & (np.abs(x - med) <= 3.0 * sd), x - med, np.nan)
    for k in range(1, max_lag + 1):
        a, b = xc[:-k], xc[k:]
        m = np.isfinite(a) & np.isfinite(b)
        if int(m.sum()) < 10:
            continue
        va = float(np.var(a[m]))
        vb = float(np.var(b[m]))
        if va > 0.0 and vb > 0.0:
            r = float(np.mean((a[m] - np.mean(a[m])) * (b[m] - np.mean(b[m]))) / math.sqrt(va * vb))
            out[k - 1] = float(np.clip(r, 0.0, 0.95))
    return out


def _pre_mean_var_factor(n_pre: int, acf: np.ndarray) -> float:
    """Return ``Var(mean(pre)) / var_src`` accounting for short-lag covariance.

    Parameters
    ----------
    n_pre : int
        Number of pre-event baseline frames averaged.
    acf : np.ndarray
        Non-negative short-lag autocorrelations ``[rho_1, rho_2, ...]``.

    Returns
    -------
    float
        Variance multiplier ``>= 1 / n_pre``.
    """
    n = max(1, int(n_pre))
    cov_sum = 0.0
    for k, rho in enumerate(acf, start=1):
        if k >= n:
            break
        cov_sum += (1.0 - k / float(n)) * float(rho)
    return (1.0 + 2.0 * cov_sum) / float(n)


def _common_support_mean(
    movie: np.ndarray,
    mask: np.ndarray,
    mean_im: np.ndarray,
    bad: np.ndarray,
    min_coverage: float = 0.75,
) -> np.ndarray:
    """Average ``movie`` over ``mask`` without static-background jumps on partial frames.

    Subtracts each pixel's static ``mean_im`` before averaging so transient
    per-pixel NaNs cannot turn spatially nonuniform static fluorescence into
    apparent dynamic transients, then adds back the mask's static mean and
    blanks frames with coverage below ``min_coverage``.

    Parameters
    ----------
    movie : np.ndarray
        Movie of shape ``(frames, rows, cols)``.
    mask : np.ndarray
        2-D boolean pixel mask.
    mean_im : np.ndarray
        2-D static mean image of ``movie``.
    bad : np.ndarray
        Boolean mask of discarded frames.
    min_coverage : float
        Minimum fraction of mask pixels required to be finite (default 0.75).

    Returns
    -------
    np.ndarray
        1-D float64 trace of shape ``(frames,)`` with NaN at unsupported/bad frames.
    """
    n_px = int(mask.sum())
    if n_px == 0:
        return np.full(movie.shape[0], np.nan, dtype=np.float64)
    vals = movie[:, mask].astype(np.float64)
    mu_px = mean_im[mask].astype(np.float64)
    finite = np.isfinite(vals) & np.isfinite(mu_px)[None, :]
    cov = finite.sum(axis=1) / float(n_px)
    centered = np.where(finite, vals - mu_px[None, :], 0.0)
    count = np.maximum(finite.sum(axis=1), 1)
    base_mean = float(np.nanmean(mu_px)) if np.isfinite(mu_px).any() else 0.0
    out = centered.sum(axis=1) / count + base_mean
    out[bad | (cov < min_coverage)] = np.nan
    return out


def _common_support_pair_mean(
    src_movie: np.ndarray,
    tgt_movie: np.ndarray,
    mask: np.ndarray,
    mean_src: np.ndarray,
    mean_tgt: np.ndarray,
    bad: np.ndarray,
    min_coverage: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``src_movie`` and ``tgt_movie`` over identical per-frame finite pixels.

    Uses the joint finite mask ``isfinite(src) & isfinite(tgt)`` so
    channel-specific NaNs never cause source and target traces to average
    different dynamic pixels, while subtracting static pixel means first.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        Paired 1-D float64 traces ``(y_src, y_tgt)`` of shape ``(frames,)``.
    """
    n_px = int(mask.sum())
    if n_px == 0:
        nan_v = np.full(src_movie.shape[0], np.nan, dtype=np.float64)
        return nan_v, nan_v.copy()
    vs = src_movie[:, mask].astype(np.float64)
    vt = tgt_movie[:, mask].astype(np.float64)
    ms = mean_src[mask].astype(np.float64)
    mt = mean_tgt[mask].astype(np.float64)
    finite = np.isfinite(vs) & np.isfinite(vt) & np.isfinite(ms)[None, :] & np.isfinite(mt)[None, :]
    cov = finite.sum(axis=1) / float(n_px)
    count = np.maximum(finite.sum(axis=1), 1)
    bs_mean = float(np.nanmean(ms)) if np.isfinite(ms).any() else 0.0
    bt_mean = float(np.nanmean(mt)) if np.isfinite(mt).any() else 0.0
    ys = np.where(finite, vs - ms[None, :], 0.0).sum(axis=1) / count + bs_mean
    yt = np.where(finite, vt - mt[None, :], 0.0).sum(axis=1) / count + bt_mean
    drop = bad | (cov < min_coverage)
    ys[drop] = np.nan
    yt[drop] = np.nan
    return ys, yt


def _brightness_scaled_var(
    y_seg: np.ndarray,
    loc_b: float,
    quiet_var: float,
) -> np.ndarray:
    """Scale quiet single-frame variance proportionally to instantaneous intensity.

    Registered SLAP2 photon noise scales linearly with intensity, so large
    events carry higher source shot noise than quiet baseline frames.

    Parameters
    ----------
    y_seg : np.ndarray
        Raw source intensities on the regression frames.
    loc_b : float
        Local pre-event baseline intensity.
    quiet_var : float
        Quiet-frame single-sample variance.

    Returns
    -------
    np.ndarray
        Per-sample intensity-scaled noise variance (>= ``quiet_var``).
    """
    if loc_b > 1e-6 and quiet_var > 0.0:
        scale = np.maximum(1.0, np.asarray(y_seg, dtype=np.float64) / float(loc_b))
    else:
        scale = np.ones_like(y_seg, dtype=np.float64)
    return quiet_var * scale


def _split_mask_separated(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Split a 2-D boolean mask into two halves separated by at least 2 pixels.

    Bilinear registration interpolation couples immediately adjacent output
    pixels (distance 1), so a 1-pixel guard band between the detection and
    regression halves keeps their pixel noise statistically independent.
    Stripes at ``row % 4 == 0`` vs ``row % 4 == 2`` (or ``col`` stripes if
    wider) guarantee >= 2 px separation; on compact masks (such as 3x3 spots)
    falls back to opposite edge rows/columns separated by >= 2 px. Returns
    ``None`` when no >= 2 px separated split exists (never returns overlapping
    detection and regression masks).

    Parameters
    ----------
    mask : np.ndarray
        2-D boolean pixel mask.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray) or None
        Disjoint boolean masks separated by >= 2 pixels, or ``None`` if the
        mask cannot be separated by >= 2 pixels.
    """
    rr, cc = np.indices(mask.shape)
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    best_min = 0

    for coord in (rr, cc):
        for offset in (0, 1):
            a = mask & ((coord % 4) == offset)
            b = mask & ((coord % 4) == (offset + 2))
            m = min(int(a.sum()), int(b.sum()))
            if m > best_min:
                best_min = m
                best_pair = (a, b)

    if best_pair is not None and best_min >= 2:
        return best_pair

    # Fallback for compact ROIs (e.g., 3x3 spot box): opposite boundary rows/cols
    nz_r, nz_c = np.nonzero(mask)
    if nz_r.size >= 4:
        r_min, r_max = int(nz_r.min()), int(nz_r.max())
        c_min, c_max = int(nz_c.min()), int(nz_c.max())
        if r_max - r_min >= 2:
            a = mask & (rr == r_min)
            b = mask & (rr == r_max)
            if int(a.sum()) >= 1 and int(b.sum()) >= 1:
                return a, b
        if c_max - c_min >= 2:
            a = mask & (cc == c_min)
            b = mask & (cc == c_max)
            if int(a.sum()) >= 1 and int(b.sum()) >= 1:
                return a, b
    return None


def slow_baseline_1d(
    trace: np.ndarray,
    window_frames: int,
    quantile: float = 0.15,
) -> np.ndarray:
    """Compute a NaN-aware rolling low-quantile baseline for a 1-D trace.

    Evaluates the rolling quantile at strided knots (every ``window // 8``
    frames) and linearly interpolates in between for speed and smoothness.

    Parameters
    ----------
    trace : np.ndarray
        1-D float array (NaNs allowed).
    window_frames : int
        Full window width in frames.
    quantile : float
        Quantile level in ``(0, 1)``.

    Returns
    -------
    np.ndarray
        Baseline array of the same shape as ``trace``.
    """
    x = np.asarray(trace, dtype=np.float64)
    n = x.size
    if n == 0:
        return x.copy()
    w = max(5, min(int(window_frames), n))
    half = w // 2
    step = max(1, w // 8)
    knots = np.unique(np.concatenate([np.arange(0, n, step), [n - 1]]))
    vals = np.full(knots.size, np.nan, dtype=np.float64)
    for i, k in enumerate(knots):
        lo = max(0, int(k) - half)
        hi = min(n, int(k) + half + 1)
        seg = x[lo:hi]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 3:
            vals[i] = float(np.quantile(seg, quantile))
    ok = np.isfinite(vals)
    if not np.any(ok):
        finite = x[np.isfinite(x)]
        fill = float(np.quantile(finite, quantile)) if finite.size else 0.0
        return np.full(n, fill, dtype=np.float64)
    return np.interp(np.arange(n, dtype=np.float64), knots[ok].astype(np.float64), vals[ok])


def _masked_row_quantile(values: np.ndarray, ok: np.ndarray, quantile: float) -> np.ndarray:
    """Return numpy's (linear) quantile of each row's values where ok, all rows at once.

    Each row's values are sorted with the others last (+inf); the order statistics are then
    combined as ``numpy.quantile`` combines them (virtual index ``(n - 1) * quantile``, its
    ``_lerp``), so each result is the same bits as ``np.quantile(row[ok_row], quantile)``.

    Parameters
    ----------
    values, ok : np.ndarray
        (rows, columns); every row has at least one True in ok.
    quantile : float
        Quantile level in [0, 1].

    Returns
    -------
    np.ndarray
        One value per row.
    """
    n = ok.sum(axis=1)
    a = np.where(ok, values, np.inf)
    a.sort(axis=1)
    v = (n - 1) * np.asanyarray(quantile, dtype=np.float64)
    prev = np.floor(v).astype(np.intp)
    above = v >= n - 1
    prev_g = np.where(above, -1, prev)  # numpy takes index -1 there, and its gamma from it
    prev = np.where(above, n - 1, prev)
    nxt = np.where(above, n - 1, np.minimum(prev + 1, n - 1))
    gamma = v - prev_g
    lo = np.take_along_axis(a, prev[:, None], axis=1)[:, 0]
    hi = np.take_along_axis(a, nxt[:, None], axis=1)[:, 0]
    with np.errstate(invalid="ignore"):
        diff = hi - lo
        res = lo + diff * gamma
        return np.where(gamma >= 0.5, hi - diff * (1 - gamma), res)


def slow_baseline_rows(x: np.ndarray, window_frames: int, quantile: float = 0.15) -> np.ndarray:
    """Return :func:`slow_baseline_1d` of every row of x (the same bits), all rows at once.

    Each knot's rolling quantile is formed for every row in one call instead of one call per row
    and knot (a soma ROI has thousands of pixel rows and ~40 knots each).

    Parameters
    ----------
    x : np.ndarray
        (rows, frames) float array (NaNs allowed).
    window_frames : int
        Full window width in frames.
    quantile : float
        Quantile level in ``(0, 1)``.

    Returns
    -------
    np.ndarray
        Baselines of the same shape as ``x``.

    Raises
    ------
    ValueError
        If x is not 2-D.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"x must be (rows, frames), not {x.shape}")
    n_rows, n = x.shape
    if n == 0 or n_rows == 0:
        return x.copy()
    w = max(5, min(int(window_frames), n))
    half = w // 2
    step = max(1, w // 8)
    knots = np.unique(np.concatenate([np.arange(0, n, step), [n - 1]]))
    finite = np.isfinite(x)
    vals = np.full((n_rows, knots.size), np.nan, dtype=np.float64)
    for i, k in enumerate(knots):
        lo = max(0, int(k) - half)
        hi = min(n, int(k) + half + 1)
        ok = finite[:, lo:hi]
        count = ok.sum(axis=1)
        whole = count == hi - lo
        if whole.any():  # rows without missing values: numpy's quantile along the rows
            vals[whole, i] = np.quantile(x[whole, lo:hi], quantile, axis=1)
        part = ~whole & (count >= 3)
        if part.any():
            vals[part, i] = _masked_row_quantile(x[part, lo:hi], ok[part], quantile)
    out = np.empty_like(x)
    grid = np.arange(n, dtype=np.float64)
    kf = knots.astype(np.float64)
    for r in range(n_rows):
        good = np.isfinite(vals[r])
        if good.any():
            out[r] = np.interp(grid, kf[good], vals[r, good])
        else:
            vals_r = x[r][finite[r]]
            out[r] = float(np.quantile(vals_r, quantile)) if vals_r.size else 0.0
    return out


def motion_bad_frames(
    discard: np.ndarray,
    motion_r: np.ndarray | None = None,
    motion_c: np.ndarray | None = None,
    max_step_px: float = 0.5,
    buffer_frames: int = 2,
) -> np.ndarray:
    """Build a boolean mask of motion-contaminated frames.

    Combines registration ``discard`` frames with frames exhibiting large
    frame-to-frame XY jumps, dilated by ``buffer_frames`` on each side so
    motion across static SHG/lipofuscin edges does not leak into calibration.

    Parameters
    ----------
    discard : np.ndarray
        Boolean array of registration-discarded frames.
    motion_r, motion_c : np.ndarray, optional
        Per-frame row and column motion (pixels).
    max_step_px : float
        Maximum allowed frame-to-frame step in pixels.
    buffer_frames : int
        Dilation radius in frames.

    Returns
    -------
    np.ndarray
        Boolean mask, True at frames to exclude from calibration.
    """
    bad = np.asarray(discard, dtype=bool).copy()
    if motion_r is not None and motion_c is not None and bad.size > 1:
        mr = np.asarray(motion_r, dtype=np.float64).ravel()[: bad.size]
        mc = np.asarray(motion_c, dtype=np.float64).ravel()[: bad.size]
        dr = np.abs(np.diff(mr, prepend=mr[0]))
        dc = np.abs(np.diff(mc, prepend=mc[0]))
        step = np.hypot(dr, dc)
        bad |= (~np.isfinite(step)) | (step > max_step_px)
    if buffer_frames > 0 and bad.any():
        struct = np.ones(2 * int(buffer_frames) + 1, dtype=bool)
        bad = ndimage.binary_dilation(bad, structure=struct)
    return bad


def mask_lipofuscin_pixels(
    mean_src: np.ndarray,
    mean_tgt: np.ndarray,
    roi_mask: np.ndarray,
    z_thresh: float = 6.0,
    fast_rel_src: np.ndarray | None = None,
    fast_rel_tgt: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Flag static lipofuscin puncta inside ``roi_mask``.

    Lipofuscin granules appear as compact, abnormally bright static spots
    (especially in the red channel) with little or no fast dynamic excess.
    Pixels exceeding ``z_thresh`` robust SDs above the local median in either
    channel's static intensity—without corresponding dynamic excess—are
    flagged.

    Parameters
    ----------
    mean_src, mean_tgt : np.ndarray
        2-D mean images of the source and target channels.
    roi_mask : np.ndarray
        2-D boolean mask of candidate pixels.
    z_thresh : float
        Robust Z-score threshold for flagging static bright outliers.
    fast_rel_src, fast_rel_tgt : np.ndarray, optional
        Optional ``REGSTATS`` ``fast_rel`` maps (near 0 for static granules).
    active_mask : np.ndarray, optional
        Boolean mask of pixels known to have strong dynamic activity; these
        are never flagged as static lipofuscin.

    Returns
    -------
    np.ndarray
        2-D boolean mask, True at flagged lipofuscin pixels.
    """
    mask = np.asarray(roi_mask, dtype=bool)
    flagged = np.zeros(mask.shape, dtype=bool)
    valid = mask & np.isfinite(mean_src) & np.isfinite(mean_tgt)
    if int(valid.sum()) < 16:
        return flagged

    for im, frel in ((mean_src, fast_rel_src), (mean_tgt, fast_rel_tgt)):
        vals = im[valid]
        med = float(np.median(vals))
        sd = _robust_sd(vals)
        if not (math.isfinite(sd) and sd > 0.0):
            continue
        bright = valid & (im > med + z_thresh * sd)
        if frel is not None:
            # Keep truly active pixels (high fast_rel); only mask static bright puncta
            static = (~np.isfinite(frel)) | (frel < 0.25)
            bright &= static
        if active_mask is not None:
            bright &= ~np.asarray(active_mask, dtype=bool)
        flagged |= bright

    return flagged


def _matched_filter_1d(trace: np.ndarray, tau_frames: float) -> np.ndarray:
    """Apply a normalized anticausal exponential matched filter to a 1-D trace.

    Parameters
    ----------
    trace : np.ndarray
        1-D baseline-subtracted trace (NaNs treated as 0).
    tau_frames : float
        Exponential decay time constant in frames.

    Returns
    -------
    np.ndarray
        Filtered trace peaking at event onsets.
    """
    n_k = max(2, int(math.ceil(4.0 * tau_frames)))
    k = np.exp(-np.arange(n_k, dtype=np.float64) / max(tau_frames, 0.5))
    k /= np.linalg.norm(k)
    clean = np.nan_to_num(trace, nan=0.0)
    # Anticausal matched filter: correlate with forward decay kernel
    return signal.correlate(clean, k, mode="full")[n_k - 1 : n_k - 1 + clean.size]


def _bootstrap_ratio_se(
    event_nums: np.ndarray,
    event_dens: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> float:
    """Compute event-level bootstrap standard error of ``sum(num) / sum(den)``.

    Parameters
    ----------
    event_nums, event_dens : np.ndarray
        Per-event numerator and noise-corrected denominator arrays.
    n_bootstrap : int
        Number of bootstrap resamples.
    seed : int
        RNG seed for deterministic reproducibility.

    Returns
    -------
    float
        Bootstrap standard error (NaN if fewer than 2 events).
    """
    n = int(event_nums.size)
    if n < 2:
        return math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    nums = event_nums[idx].sum(axis=1)
    dens = event_dens[idx].sum(axis=1)
    ok = dens > 0
    if int(ok.sum()) < 2:
        return math.nan
    ratios = nums[ok] / dens[ok]
    return float(np.std(ratios, ddof=1))


def estimate_soma_bleedthrough(
    src_movie: np.ndarray,
    tgt_movie: np.ndarray,
    soma_masks: Sequence[np.ndarray],
    bad_frames: np.ndarray,
    align_hz: float = 80.0,
    params: SomaCalibrationParams | None = None,
    fast_rel_src: np.ndarray | None = None,
    fast_rel_tgt: np.ndarray | None = None,
) -> TrialBleedthroughEstimate:
    """Estimate ``source -> target`` bleedthrough from somatic spikes in one trial.

    Typically ``src_movie`` is the red calcium channel and ``tgt_movie`` is
    the green glutamate channel. Each soma mask is eroded inward to avoid
    perisomatic synapses, lipofuscin pixels are masked, and the bleedthrough
    slope is estimated on the **post-peak decay tail** of detected high-SNR
    calcium spikes with errors-in-variables noise-variance correction.

    Parameters
    ----------
    src_movie, tgt_movie : np.ndarray
        Registered 80 Hz movies of shape ``(frames, rows, cols)`` for the
        source (bleeding) and target (contaminated) channels.
    soma_masks : sequence of np.ndarray
        2-D boolean soma masks in the registered frame.
    bad_frames : np.ndarray
        Boolean array of frames to exclude (motion/discards).
    align_hz : float
        Frame rate of the registered movies in Hz (default 80.0).
    params : SomaCalibrationParams, optional
        Estimator parameters.
    fast_rel_src, fast_rel_tgt : np.ndarray, optional
        Optional ``REGSTATS`` ``fast_rel`` maps for lipofuscin discrimination.

    Returns
    -------
    TrialBleedthroughEstimate
        Per-trial regression moments, estimate, SE, and QC diagnostics.
    """
    p = params or SomaCalibrationParams()
    n_frames = src_movie.shape[0]
    bad = np.asarray(bad_frames, dtype=bool)
    ok_f = ~bad if (~bad).any() else np.ones(bad.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        mean_src = np.nanmean(src_movie[ok_f], axis=0)
        mean_tgt = np.nanmean(tgt_movie[ok_f], axis=0)
    # Require pixels to be finite in both channels on >= 75% of good frames so
    # unimaged DMD margins and motion-swept edges inside drawn soma polygons
    # cannot dilute per-frame coverage below _common_support_mean's threshold.
    occ = (np.isfinite(src_movie[ok_f]) & np.isfinite(tgt_movie[ok_f])).mean(axis=0)
    consistently_imaged = occ >= 0.75

    event_nums: list[float] = []
    event_dens: list[float] = []
    rise_nums: list[float] = []
    rise_dens: list[float] = []
    quiet_src_all: list[np.ndarray] = []
    quiet_tgt_all: list[np.ndarray] = []
    total_roi_px = 0
    total_lipo_px = 0

    tau_frames = max(1.0, p.tau_src_s * align_hz)
    win_frames = max(16, int(round(p.baseline_window_s * align_hz)))
    min_dist = max(1, int(round(p.min_event_sep_s * align_hz)))
    lag_start = max(1, int(round(p.decay_start_s * align_hz)))
    lag_end = max(lag_start + 2, int(round(p.decay_end_tau * tau_frames)))
    rise_half = max(1, int(round(0.05 * align_hz)))

    lag_noise = max(4, int(round(0.05 * align_hz)))
    pre_lo_off = max(4, int(round(0.50 * align_hz)))
    pre_hi_off = max(2, int(round(0.10 * align_hz)))

    for raw_mask in soma_masks:
        mask = np.asarray(raw_mask, dtype=bool) & consistently_imaged
        if not mask.any():
            continue
        eroded = mask
        for rad in range(p.erode_px, 0, -1):
            cand = ndimage.binary_erosion(mask, iterations=rad)
            if int(cand.sum()) >= 9:
                eroded = cand
                break
        lipo = mask_lipofuscin_pixels(
            mean_src, mean_tgt, eroded, p.lipofuscin_z, fast_rel_src, fast_rel_tgt
        )
        total_roi_px += int(eroded.sum())
        total_lipo_px += int(lipo.sum())
        use = eroded & ~lipo
        if int(use.sum()) < 4:
            continue

        # Spatially separated (>= 2 px) cross-fit: detect spikes on det_mask
        # and regress once on the noise-independent reg_mask (skip masks too
        # small for a >= 2 px separation so noise is never shared).
        split = _split_mask_separated(use)
        if split is None:
            continue
        det_mask, reg_mask = split
        det_src = _common_support_mean(src_movie, det_mask, mean_src, bad)
        y_src, y_tgt = _common_support_pair_mean(
            src_movie, tgt_movie, reg_mask, mean_src, mean_tgt, bad
        )

        d_det = det_src - slow_baseline_1d(det_src, win_frames, p.baseline_quantile)
        b_src = slow_baseline_1d(y_src, win_frames, p.baseline_quantile)
        b_tgt = slow_baseline_1d(y_tgt, win_frames, p.baseline_quantile)
        d_src = y_src - b_src
        d_tgt = y_tgt - b_tgt

        var_src = _quiet_noise_var(d_src, lag=lag_noise)
        acf_src = _short_lag_autocorr(d_src, max_lag=3)
        mf = _matched_filter_1d(d_det, tau_frames)
        mf[bad] = np.nan
        mf_med = float(np.nanmedian(mf)) if np.isfinite(mf).any() else 0.0
        mf_sd = _robust_sd(mf)
        if not (math.isfinite(mf_sd) and mf_sd > 0.0):
            continue
        z = (mf - mf_med) / mf_sd
        z_clean = np.nan_to_num(z, nan=-np.inf)
        # Retain all resolvable spike onsets for tail truncation so a closely
        # following spike (< min_event_sep_s) still truncates the preceding tail.
        all_onsets, _ = signal.find_peaks(
            z_clean,
            height=p.event_z_thresh,
            prominence=max(2.0, 0.5 * p.event_z_thresh),
            distance=max(1, rise_half),
        )
        peaks, _ = signal.find_peaks(
            z_clean,
            height=p.event_z_thresh,
            distance=min_dist,
        )

        # Lightly smooth independent detection trace to locate each event's
        # fluorescence peak (after finite rise) without noise jitter.
        det_sm = np.convolve(np.nan_to_num(d_det, nan=0.0), np.ones(3) / 3.0, mode="same")
        det_sm[bad] = -np.inf
        rise_search = max(2, int(round(0.25 * align_hz)))

        event_mask = np.zeros(n_frames, dtype=bool)
        for pk in peaks:
            later = all_onsets[all_onsets > int(pk)]
            next_lim = int(later[0]) - rise_half if later.size > 0 else n_frames
            search_end = min(n_frames, next_lim, int(pk) + rise_search + 1)
            if search_end > int(pk):
                pk_fl = int(pk) + int(np.argmax(det_sm[int(pk) : search_end]))
            else:
                pk_fl = int(pk)
            t0 = pk_fl + lag_start
            t1 = min(n_frames, next_lim, pk_fl + lag_end + 1)
            if t1 - t0 < 2:
                continue

            p0 = max(0, int(pk) - pre_lo_off)
            earlier = all_onsets[all_onsets < int(pk)]
            if earlier.size > 0:
                p0 = max(p0, int(earlier[-1]) + lag_end)
            p1 = max(p0, int(pk) - pre_hi_off)
            pre_s = y_src[p0:p1]
            pre_t = y_tgt[p0:p1]
            pre_ok = np.isfinite(pre_s) & np.isfinite(pre_t)
            if int(pre_ok.sum()) < 3:
                # Require an unbiased local pre-event baseline; do not fall back
                # to the 15th-percentile detection baseline.
                continue
            loc_bs = float(np.mean(pre_s[pre_ok]))
            loc_bt = float(np.mean(pre_t[pre_ok]))
            seg_s = y_src[t0:t1] - loc_bs
            seg_t = y_tgt[t0:t1] - loc_bt
            pre_var = var_src * _pre_mean_var_factor(int(pre_ok.sum()), acf_src)
            sample_var = _brightness_scaled_var(y_src[t0:t1], loc_bs, var_src) + pre_var

            # Keep all finite decay samples qualified by independent detection
            # (retain signed moments; validate denominator only after pooling).
            ok = np.isfinite(seg_s) & np.isfinite(seg_t)
            if int(ok.sum()) < 2:
                continue
            num = float(np.sum(seg_t[ok] * seg_s[ok]))
            den = float(np.sum(seg_s[ok] ** 2 - sample_var[ok]))
            event_nums.append(num)
            event_dens.append(den)
            event_mask[max(0, int(pk) - rise_half) : t1] = True

            r0 = max(0, int(pk) - rise_half)
            r1 = min(n_frames, int(pk) + lag_start)
            rs = y_src[r0:r1] - loc_bs
            rt = y_tgt[r0:r1] - loc_bt
            r_svar = _brightness_scaled_var(y_src[r0:r1], loc_bs, var_src) + pre_var
            rok = np.isfinite(rs) & np.isfinite(rt)
            if int(rok.sum()) >= 1:
                rise_nums.append(float(np.sum(rt[rok] * rs[rok])))
                rise_dens.append(float(np.sum(rs[rok] ** 2 - r_svar[rok])))

        qok = (~bad) & (~event_mask) & np.isfinite(d_src) & np.isfinite(d_tgt)
        if int(qok.sum()) >= 20:
            quiet_src_all.append(d_src[qok])
            quiet_tgt_all.append(d_tgt[qok])

    nums_arr = np.array(event_nums, dtype=np.float64)
    dens_arr = np.array(event_dens, dtype=np.float64)
    tot_num = float(nums_arr.sum()) if nums_arr.size else 0.0
    tot_den = float(dens_arr.sum()) if dens_arr.size else 0.0
    est = tot_num / tot_den if tot_den > 0.0 else math.nan
    se = _bootstrap_ratio_se(nums_arr, dens_arr, p.n_bootstrap)
    rise_est = float(sum(rise_nums) / sum(rise_dens)) if sum(rise_dens) > 0.0 else math.nan
    q_corr = math.nan
    if quiet_src_all:
        qs = np.concatenate(quiet_src_all)
        qt = np.concatenate(quiet_tgt_all)
        if np.std(qs) > 0 and np.std(qt) > 0:
            q_corr = float(np.corrcoef(qs, qt)[0, 1])

    lipo_frac = float(total_lipo_px / total_roi_px) if total_roi_px > 0 else 0.0
    return TrialBleedthroughEstimate(
        estimate=est,
        se=se,
        n_events=int(nums_arr.size),
        num=tot_num,
        den=tot_den,
        event_nums=nums_arr,
        event_dens=dens_arr,
        rising_estimate=rise_est,
        quiet_corr=q_corr,
        lipofuscin_fraction=lipo_frac,
        diagnostics={"n_somas": len(soma_masks), "total_roi_px": total_roi_px},
    )


def _safe_surround_gain(
    spot_mean: float,
    sur_mean: float,
    spot_trace: np.ndarray,
    sur_trace: np.ndarray,
    lag: int,
    max_var_ratio: float = 2.0,
) -> float:
    """Return a noise-aware multiplicative surround gain ``spot_mean / sur_mean``.

    Uses the full brightness ratio when the surround trace is low-noise (so
    high-contrast shared defocus is rejected completely), while capping the
    gain so subtracted surround noise variance never exceeds
    ``max_var_ratio * var(spot_trace)`` on dim dark-background surrounds.

    Parameters
    ----------
    spot_mean, sur_mean : float
        Mean static intensities of the spot and surround traces.
    spot_trace, sur_trace : np.ndarray
        Detrended 1-D spot and surround traces.
    lag : int
        Lag in frames for :func:`_quiet_noise_var`.
    max_var_ratio : float
        Maximum allowed ratio ``g**2 * var_sur / var_spot`` (default 2.0).

    Returns
    -------
    float
        Non-negative surround subtraction gain.
    """
    if not (spot_mean > 0.0 and sur_mean > 0.0):
        return 0.0
    g_raw = spot_mean / sur_mean
    var_sur = _quiet_noise_var(sur_trace, lag=lag)
    if var_sur <= 0.0 and sur_trace.size > lag:
        d_s = np.abs(sur_trace[lag:] - sur_trace[:-lag])
        d_s = d_s[np.isfinite(d_s)]
        if d_s.size >= 10:
            trim_s = d_s[d_s <= float(np.percentile(d_s, 95.0))]
            if trim_s.size >= 5:
                var_sur = float(np.mean(trim_s * trim_s)) / 2.0
    var_spot = _quiet_noise_var(spot_trace, lag=lag)
    if var_sur > 0.0 and var_spot > 0.0:
        g_cap = math.sqrt(max_var_ratio * var_spot / var_sur)
        return min(g_raw, g_cap)
    return min(g_raw, 3.0)


def estimate_single_indicator_bleedthrough(
    src_movie: np.ndarray,
    tgt_movie: np.ndarray,
    bad_frames: np.ndarray,
    align_hz: float = 80.0,
    params: SingleIndicatorParams | None = None,
    spot_centers: Sequence[tuple[int, int]] | None = None,
    fast_rel_src: np.ndarray | None = None,
    fast_rel_tgt: np.ndarray | None = None,
) -> TrialBleedthroughEstimate:
    """Estimate ``source -> target`` bleedthrough from a single-indicator recording.

    Designed for recordings expressing only one dynamic fluorophore (e.g.,
    iGluSnFR4f with no red indicator, or the flipped Wisconsin rig). Active
    spots are found from high-frequency positive skewness / peak activity in
    ``src_movie`` (unless ``spot_centers`` are provided), lipofuscin puncta
    are masked in ``tgt_movie``, and bleedthrough is estimated on **post-peak
    decay frames** ``t0 + k`` (``k in params.decay_frames``) to eliminate
    peak-selection (winner's curse) bias, with noise-variance correction.

    Parameters
    ----------
    src_movie, tgt_movie : np.ndarray
        Registered 80 Hz movies of shape ``(frames, rows, cols)``.
    bad_frames : np.ndarray
        Boolean array of frames to exclude.
    align_hz : float
        Frame rate of the registered movies in Hz (default 80.0).
    params : SingleIndicatorParams, optional
        Estimator parameters.
    spot_centers : sequence of (row, col), optional
        Pre-identified active spot centers (0-based). When omitted, active
        spots are discovered automatically from ``src_movie``.
    fast_rel_src, fast_rel_tgt : np.ndarray, optional
        Optional ``REGSTATS`` ``fast_rel`` maps.

    Returns
    -------
    TrialBleedthroughEstimate
        Per-trial regression moments, estimate, SE, and QC diagnostics.
    """
    p = params or SingleIndicatorParams()
    n_frames, n_rows, n_cols = src_movie.shape
    bad = np.asarray(bad_frames, dtype=bool)
    ok_frames = ~bad
    if int(ok_frames.sum()) < 20:
        empty = np.zeros(0, dtype=np.float64)
        return TrialBleedthroughEstimate(math.nan, math.nan, 0, 0.0, 0.0, empty, empty)

    with np.errstate(invalid="ignore"):
        mean_src = np.nanmean(src_movie[ok_frames], axis=0)
        mean_tgt = np.nanmean(tgt_movie[ok_frames], axis=0)
    occ = (np.isfinite(src_movie[ok_frames]) & np.isfinite(tgt_movie[ok_frames])).mean(axis=0)
    valid_px = np.isfinite(mean_src) & np.isfinite(mean_tgt) & (mean_src > 0) & (occ >= 0.75)
    raw_score = np.full(mean_src.shape, -np.inf, dtype=np.float64)
    raw_amp = np.full(mean_src.shape, -np.inf, dtype=np.float64)
    if valid_px.any():
        with np.errstate(invalid="ignore"):
            # Select imaged pixels first (avoid copying >85% unimaged NaN canvas)
            hp_v = src_movie[:, valid_px][ok_frames] - mean_src[valid_px][None, :]
            q995, q50, q25 = np.nanpercentile(hp_v, [99.5, 50.0, 25.0], axis=0)
            raw_sp = q50 - q25
            pos_sp = raw_sp[np.isfinite(raw_sp) & (raw_sp > 0.0)]
            sp_floor = float(np.median(pos_sp)) if pos_sp.size else 1e-6
            spread = np.maximum(raw_sp, max(sp_floor, 1e-6))
            raw_score[valid_px] = (q995 - q50) / spread
            raw_amp[valid_px] = q995 - q50
    active_px = valid_px & np.isfinite(raw_score) & (raw_score > 4.0)
    lipo = mask_lipofuscin_pixels(
        mean_src,
        mean_tgt,
        valid_px,
        p.lipofuscin_z,
        fast_rel_src,
        fast_rel_tgt,
        active_mask=active_px,
    )
    usable_px = valid_px & ~lipo

    if spot_centers is None:
        # Rank active local maxima by box-averaged event amplitude (q995 - q50)
        # so bright active spine centers are chosen over dim zero-inflated pixels.
        amp_clean = np.where(usable_px & (raw_score > 4.0) & (raw_amp > 0.0), raw_amp, 0.0)
        box_w = 2 * p.spot_radius_px + 1
        amp_sm = ndimage.uniform_filter(amp_clean, size=box_w, mode="constant", cval=0.0)
        amp_map = np.where(usable_px & (raw_score > 4.0) & (raw_amp > 0.0), amp_sm, -np.inf)
        foot = np.ones((2 * p.spot_radius_px + 3, 2 * p.spot_radius_px + 3), dtype=bool)
        is_max = (amp_map == ndimage.maximum_filter(amp_map, footprint=foot)) & np.isfinite(amp_map)
        rr, cc = np.nonzero(is_max & (amp_map > 0.0))
        order = np.argsort(amp_map[rr, cc])[::-1]
        min_sep = 2 * p.spot_radius_px + 1
        centers = []
        for idx_c in order:
            r_c, c_c = int(rr[idx_c]), int(cc[idx_c])
            if any(abs(r_c - r0) <= min_sep and abs(c_c - c0) <= min_sep for r0, c0 in centers):
                continue
            centers.append((r_c, c_c))
            if len(centers) >= p.max_spots:
                break
    else:
        centers = [(int(r), int(c)) for r, c in spot_centers]

    tau_frames = max(0.5, p.tau_src_s * align_hz)
    win_frames = max(16, int(round(p.baseline_window_s * align_hz)))
    min_dist = max(1, int(round(p.min_event_sep_s * align_hz)))
    r_box = max(0, int(p.spot_radius_px))

    event_nums: list[float] = []
    event_dens: list[float] = []
    quiet_src_all: list[np.ndarray] = []
    quiet_tgt_all: list[np.ndarray] = []
    n_indep_tgt_events = 0
    tail_t_vals: list[float] = []
    tail_s_vals: list[float] = []
    spot_traces: list[tuple[np.ndarray, np.ndarray]] = []
    examined_px = np.zeros((n_rows, n_cols), dtype=bool)
    tau_slow_frames = max(2.0, 0.35 * align_hz)
    tail_lo = max(2, int(round(0.15 * align_hz)))
    tail_hi = max(tail_lo + 2, int(round(0.45 * align_hz)))
    tgt_z_thresh = max(5.5, p.event_z_thresh + 1.0)

    lag_noise = max(4, int(round(0.05 * align_hz)))
    pre_lo_off = max(4, int(round(0.20 * align_hz)))
    pre_hi_off = max(2, int(round(0.03 * align_hz)))

    for r0, c0 in centers:
        ra, rb = max(0, r0 - r_box), min(n_rows, r0 + r_box + 1)
        ca, cb = max(0, c0 - r_box), min(n_cols, c0 + r_box + 1)
        sub_mask = usable_px[ra:rb, ca:cb]
        if not sub_mask.any():
            continue

        split = _split_mask_separated(sub_mask)
        if split is None:
            continue
        det_mask, reg_mask = split

        # Exclude nearby active spots (and non-global high-score pixels when
        # enough quiet pixels exist) from the surround subsets.
        quiet_cand = usable_px & ~active_px
        quiet_px = quiet_cand if int(quiet_cand.sum()) >= 16 else usable_px.copy()
        for cr, cc in centers:
            if (cr, cc) == (r0, c0):
                continue
            qa, qb = max(0, cr - r_box - 1), min(n_rows, cr + r_box + 2)
            qca, qcb = max(0, cc - r_box - 1), min(n_cols, cc + r_box + 2)
            quiet_px[qa:qb, qca:qcb] = False
        sur_det_sm = sur_reg_sm = sur_reg_tm = 0.0
        sur_det_sd = sur_reg_sd = sur_reg_td = None
        if p.subtract_surround:
            r_out = max(r_box + 2, int(p.surround_outer_px))
            r_in = max(r_box + 2, int(p.surround_inner_px))
            sa, sb = max(0, r0 - r_out), min(n_rows, r0 + r_out + 1)
            sca, scb = max(0, c0 - r_out), min(n_cols, c0 + r_out + 1)
            rr_s, cc_s = np.ogrid[sa:sb, sca:scb]
            ann = (np.maximum(np.abs(rr_s - r0), np.abs(cc_s - c0)) >= r_in) & quiet_px[
                sa:sb, sca:scb
            ]
            ann_split = _split_mask_separated(ann) if int(ann.sum()) >= 4 else None
            if ann_split is not None:
                sd_m, sr_m = ann_split
                sur_ds = _common_support_mean(
                    src_movie[:, sa:sb, sca:scb], sd_m, mean_src[sa:sb, sca:scb], bad
                )
                sur_rs, sur_rt = _common_support_pair_mean(
                    src_movie[:, sa:sb, sca:scb],
                    tgt_movie[:, sa:sb, sca:scb],
                    sr_m,
                    mean_src[sa:sb, sca:scb],
                    mean_tgt[sa:sb, sca:scb],
                    bad,
                )
            else:
                bg_mask = quiet_px.copy()
                # Exclude the spot plus a 1-px guard band so bilinear interpolation
                # cannot couple fallback background pixels with the spot halves.
                ga, gb = max(0, ra - 1), min(n_rows, rb + 1)
                gca, gcb = max(0, ca - 1), min(n_cols, cb + 1)
                bg_mask[ga:gb, gca:gcb] = False
                bg_split = _split_mask_separated(bg_mask) if int(bg_mask.sum()) >= 4 else None
                if bg_split is not None:
                    sd_m, sr_m = bg_split
                    sur_ds = _common_support_mean(src_movie, sd_m, mean_src, bad)
                    sur_rs, sur_rt = _common_support_pair_mean(
                        src_movie, tgt_movie, sr_m, mean_src, mean_tgt, bad
                    )
                else:
                    sur_ds = sur_rs = sur_rt = None
            if sur_ds is not None and sur_rs is not None and sur_rt is not None:
                sur_ds[bad] = np.nan
                sur_rs[bad] = np.nan
                sur_rt[bad] = np.nan
                sur_det_sm = float(np.nanmean(sur_ds)) if np.isfinite(sur_ds).any() else 0.0
                sur_reg_sm = float(np.nanmean(sur_rs)) if np.isfinite(sur_rs).any() else 0.0
                sur_reg_tm = float(np.nanmean(sur_rt)) if np.isfinite(sur_rt).any() else 0.0
                sur_det_sd = sur_ds - slow_baseline_1d(sur_ds, win_frames, 0.5)
                sur_reg_sd = sur_rs - slow_baseline_1d(sur_rs, win_frames, 0.5)
                sur_reg_td = sur_rt - slow_baseline_1d(sur_rt, win_frames, 0.5)

        det_src = _common_support_mean(
            src_movie[:, ra:rb, ca:cb], det_mask, mean_src[ra:rb, ca:cb], bad
        )
        y_src, y_tgt = _common_support_pair_mean(
            src_movie[:, ra:rb, ca:cb],
            tgt_movie[:, ra:rb, ca:cb],
            reg_mask,
            mean_src[ra:rb, ca:cb],
            mean_tgt[ra:rb, ca:cb],
            bad,
        )

        y_src_raw = y_src.copy()
        var_sur_reg = 0.0
        if sur_det_sd is not None and sur_reg_sd is not None and sur_reg_td is not None:
            det_sm = float(np.nanmean(det_src)) if np.isfinite(det_src).any() else 0.0
            spot_sm = float(np.nanmean(y_src)) if np.isfinite(y_src).any() else 0.0
            spot_tm = float(np.nanmean(y_tgt)) if np.isfinite(y_tgt).any() else 0.0
            if sur_det_sm > 0.0 and det_sm > 0.0:
                g_det = _safe_surround_gain(
                    det_sm,
                    sur_det_sm,
                    det_src - slow_baseline_1d(det_src, win_frames, 0.5),
                    sur_det_sd,
                    lag_noise,
                )
                det_src = det_src - g_det * sur_det_sd
            if sur_reg_sm > 0.0 and spot_sm > 0.0:
                sur_gain = _safe_surround_gain(
                    spot_sm,
                    sur_reg_sm,
                    y_src - slow_baseline_1d(y_src, win_frames, 0.5),
                    sur_reg_sd,
                    lag_noise,
                )
                y_src = y_src - sur_gain * sur_reg_sd
                var_sur_reg = (sur_gain**2) * _quiet_noise_var(sur_reg_sd, lag=lag_noise)
            if sur_reg_tm > 0.0 and spot_tm > 0.0:
                g_tgt = _safe_surround_gain(
                    spot_tm,
                    sur_reg_tm,
                    y_tgt - slow_baseline_1d(y_tgt, win_frames, 0.5),
                    sur_reg_td,
                    lag_noise,
                )
                y_tgt = y_tgt - g_tgt * sur_reg_td

        d_det = det_src - slow_baseline_1d(det_src, win_frames, 0.5)
        b_src = slow_baseline_1d(y_src, win_frames, 0.5)
        b_tgt = slow_baseline_1d(y_tgt, win_frames, 0.5)
        d_src = y_src - b_src
        d_tgt = y_tgt - b_tgt

        var_src = _quiet_noise_var(d_src, lag=lag_noise)
        var_spot = max(0.0, var_src - var_sur_reg)
        acf_src = _short_lag_autocorr(d_src, max_lag=3)
        mf = _matched_filter_1d(d_det, tau_frames)
        mf[bad] = np.nan
        mf_med = float(np.nanmedian(mf)) if np.isfinite(mf).any() else 0.0
        mf_sd = _robust_sd(mf)
        if not (math.isfinite(mf_sd) and mf_sd > 0.0):
            continue
        z = (mf - mf_med) / mf_sd
        peaks, _ = signal.find_peaks(
            np.nan_to_num(z, nan=-np.inf),
            height=p.event_z_thresh,
            distance=min_dist,
        )

        event_mask = np.zeros(n_frames, dtype=bool)
        for pk_i, pk in enumerate(peaks):
            idxs = [int(pk) + off for off in p.decay_frames if 0 <= int(pk) + off < n_frames]
            if not idxs:
                continue
            p0 = max(0, int(pk) - pre_lo_off)
            p1 = max(0, int(pk) - pre_hi_off)
            pre_s = y_src[p0:p1]
            pre_t = y_tgt[p0:p1]
            pre_ok = np.isfinite(pre_s) & np.isfinite(pre_t)
            if int(pre_ok.sum()) < 3:
                continue
            loc_bs = float(np.mean(pre_s[pre_ok]))
            loc_bt = float(np.mean(pre_t[pre_ok]))
            seg_s = y_src[idxs] - loc_bs
            seg_t = y_tgt[idxs] - loc_bt
            pre_var = var_src * _pre_mean_var_factor(int(pre_ok.sum()), acf_src)
            # Brightness-scale only the spot's own noise variance; local events do
            # not brighten the surround.
            raw_pre = y_src_raw[p0:p1][pre_ok]
            loc_bs_raw = float(np.mean(raw_pre)) if np.isfinite(raw_pre).any() else loc_bs
            sample_var = (
                _brightness_scaled_var(y_src_raw[idxs], loc_bs_raw, var_spot)
                + var_sur_reg
                + pre_var
            )
            ok = np.isfinite(seg_s) & np.isfinite(seg_t)
            if not ok.any():
                continue
            # Retain signed per-event moments; validate denominator after pooling.
            num = float(np.sum(seg_t[ok] * seg_s[ok]))
            den = float(np.sum(seg_s[ok] ** 2 - sample_var[ok]))
            event_nums.append(num)
            event_dens.append(den)
            event_mask[max(0, int(pk) - 1) : min(n_frames, max(idxs) + 2)] = True

            # Record isolated post-event slow-tail means (0.15-0.45 s) on detrended
            # traces to detect an undeclared slow target indicator locked to source
            # spikes, guarding against both preceding and following bursts.
            prev_pk = int(peaks[pk_i - 1]) if pk_i > 0 else -n_frames
            next_pk = int(peaks[pk_i + 1]) if pk_i + 1 < peaks.size else n_frames
            t_a = int(pk) + tail_lo
            t_b = min(n_frames, int(pk) + tail_hi)
            if t_b - t_a >= 3 and next_pk >= t_b and (int(pk) - prev_pk) >= tail_hi + pre_lo_off:
                d_pre_s = d_src[p0:p1]
                d_pre_t = d_tgt[p0:p1]
                dp_ok = np.isfinite(d_pre_s) & np.isfinite(d_pre_t)
                if int(dp_ok.sum()) >= 3:
                    ts_seg = d_src[t_a:t_b] - float(np.mean(d_pre_s[dp_ok]))
                    tt_seg = d_tgt[t_a:t_b] - float(np.mean(d_pre_t[dp_ok]))
                    tok = np.isfinite(ts_seg) & np.isfinite(tt_seg)
                    if int(tok.sum()) >= 3:
                        tail_s_vals.append(float(np.mean(ts_seg[tok])))
                        tail_t_vals.append(float(np.mean(tt_seg[tok])))

        spot_traces.append((d_src, d_tgt))
        examined_px[ra:rb, ca:cb] |= reg_mask

        qok = (~bad) & (~event_mask) & np.isfinite(d_src) & np.isfinite(d_tgt)
        if int(qok.sum()) >= 20:
            quiet_src_all.append(d_src[qok])
            quiet_tgt_all.append(d_tgt[qok])

    nums_arr = np.array(event_nums, dtype=np.float64)
    dens_arr = np.array(event_dens, dtype=np.float64)
    tot_num = float(nums_arr.sum()) if nums_arr.size else 0.0
    tot_den = float(dens_arr.sum()) if dens_arr.size else 0.0
    est = tot_num / tot_den if tot_den > 0.0 else math.nan
    se = _bootstrap_ratio_se(nums_arr, dens_arr, p.n_bootstrap)

    # Check bleedthrough-subtracted target residuals on both source-selected spots
    # and target-driven spatial candidates (catches spatially separated target-only
    # somata and dense-activity target transients).
    slope_pos = max(0.0, est) if math.isfinite(est) else 0.0
    res_traces: list[np.ndarray] = [dt - slope_pos * ds for ds, dt in spot_traces]
    if valid_px.any() and int(ok_frames.sum()) >= 20:
        tgt_res_v = (
            tgt_movie[:, valid_px][ok_frames] - slope_pos * src_movie[:, valid_px][ok_frames]
        )
        with np.errstate(invalid="ignore"):
            m_res = np.nanmean(tgt_res_v, axis=0)
            q995_t, q50_t, q25_t = np.nanpercentile(
                tgt_res_v - m_res[None, :], [99.5, 50.0, 25.0], axis=0
            )
        tgt_score = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
        tgt_amp = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
        raw_sp_t = q50_t - q25_t
        pos_sp_t = raw_sp_t[np.isfinite(raw_sp_t) & (raw_sp_t > 0.0)]
        sp_floor_t = float(np.median(pos_sp_t)) if pos_sp_t.size else 1e-6
        tgt_score[valid_px] = (q995_t - q50_t) / np.maximum(raw_sp_t, max(sp_floor_t, 1e-6))
        tgt_amp[valid_px] = q995_t - q50_t
        tgt_active_px = valid_px & np.isfinite(tgt_score) & (tgt_score > 4.0)
        tgt_search_px = usable_px | tgt_active_px
        t_rank = np.where(tgt_active_px, tgt_amp, -np.inf)
        foot_t = np.ones((2 * r_box + 3, 2 * r_box + 3), dtype=bool)
        is_tmax = (t_rank == ndimage.maximum_filter(t_rank, footprint=foot_t)) & np.isfinite(t_rank)
        trr, tcc = np.nonzero(is_tmax & (t_rank > 0.0))
        t_order = np.argsort(t_rank[trr, tcc])[::-1]
        t_quiet_cand = usable_px & ~active_px & ~tgt_active_px
        t_quiet_px = t_quiet_cand if int(t_quiet_cand.sum()) >= 16 else usable_px
        added_t = 0
        for idx_t in t_order:
            rt, ct = int(trr[idx_t]), int(tcc[idx_t])
            ra, rb = max(0, rt - r_box), min(n_rows, rt + r_box + 1)
            ca, cb = max(0, ct - r_box), min(n_cols, ct + r_box + 1)
            sub_m = tgt_search_px[ra:rb, ca:cb] & ~examined_px[ra:rb, ca:cb]
            if not sub_m.any():
                continue
            examined_px[ra:rb, ca:cb] |= sub_m
            ys_c, yt_c = _common_support_pair_mean(
                src_movie[:, ra:rb, ca:cb],
                tgt_movie[:, ra:rb, ca:cb],
                sub_m,
                mean_src[ra:rb, ca:cb],
                mean_tgt[ra:rb, ca:cb],
                bad,
            )
            if p.subtract_surround:
                r_out = max(r_box + 2, int(p.surround_outer_px))
                r_in = max(r_box + 2, int(p.surround_inner_px))
                sa, sb = max(0, rt - r_out), min(n_rows, rt + r_out + 1)
                sca, scb = max(0, ct - r_out), min(n_cols, ct + r_out + 1)
                rr_s, cc_s = np.ogrid[sa:sb, sca:scb]
                ann_t = (np.maximum(np.abs(rr_s - rt), np.abs(cc_s - ct)) >= r_in) & t_quiet_px[
                    sa:sb, sca:scb
                ]
                if int(ann_t.sum()) >= 4:
                    sur_s, sur_t = _common_support_pair_mean(
                        src_movie[:, sa:sb, sca:scb],
                        tgt_movie[:, sa:sb, sca:scb],
                        ann_t,
                        mean_src[sa:sb, sca:scb],
                        mean_tgt[sa:sb, sca:scb],
                        bad,
                    )
                else:
                    bg_t = t_quiet_px.copy()
                    bg_t[
                        max(0, ra - 1) : min(n_rows, rb + 1), max(0, ca - 1) : min(n_cols, cb + 1)
                    ] = False
                    if int(bg_t.sum()) >= 4:
                        sur_s, sur_t = _common_support_pair_mean(
                            src_movie, tgt_movie, bg_t, mean_src, mean_tgt, bad
                        )
                    else:
                        sur_s = sur_t = None
                if sur_s is not None and sur_t is not None:
                    sur_s[bad] = np.nan
                    sur_t[bad] = np.nan
                    sur_sm = float(np.nanmean(sur_s)) if np.isfinite(sur_s).any() else 0.0
                    sur_tm = float(np.nanmean(sur_t)) if np.isfinite(sur_t).any() else 0.0
                    sp_sm = float(np.nanmean(ys_c)) if np.isfinite(ys_c).any() else 0.0
                    sp_tm = float(np.nanmean(yt_c)) if np.isfinite(yt_c).any() else 0.0
                    if sur_sm > 0.0 and sp_sm > 0.0:
                        sur_s_d = sur_s - slow_baseline_1d(sur_s, win_frames, 0.5)
                        g_cs = _safe_surround_gain(
                            sp_sm,
                            sur_sm,
                            ys_c - slow_baseline_1d(ys_c, win_frames, 0.5),
                            sur_s_d,
                            lag_noise,
                        )
                        ys_c = ys_c - g_cs * sur_s_d
                    if sur_tm > 0.0 and sp_tm > 0.0:
                        sur_t_d = sur_t - slow_baseline_1d(sur_t, win_frames, 0.5)
                        g_ct = _safe_surround_gain(
                            sp_tm,
                            sur_tm,
                            yt_c - slow_baseline_1d(yt_c, win_frames, 0.5),
                            sur_t_d,
                            lag_noise,
                        )
                        yt_c = yt_c - g_ct * sur_t_d
            ds_c = ys_c - slow_baseline_1d(ys_c, win_frames, 0.5)
            dt_c = yt_c - slow_baseline_1d(yt_c, win_frames, 0.5)
            res_traces.append(dt_c - slope_pos * ds_c)
            added_t += 1
            if added_t >= 8:
                break

    trial_indep_pks: list[int] = []
    for d_tgt_res in res_traces:
        # Unit-norm matched-filter noise SD floor from lag-separated quiet
        # differences: immune to slow indicator spikes AND MAD collapse on
        # pure photon-only zero-inflated dark channels.
        q_sd_t = math.sqrt(max(0.0, _quiet_noise_var(d_tgt_res, lag=lag_noise)))
        if d_tgt_res.size > lag_noise:
            diffs_t = np.abs(d_tgt_res[lag_noise:] - d_tgt_res[:-lag_noise])
            diffs_t = diffs_t[np.isfinite(diffs_t)]
            if diffs_t.size >= 20:
                hi_cut = float(np.percentile(diffs_t, 95.0))
                trim = diffs_t[diffs_t <= hi_cut]
                if trim.size >= 10:
                    q_sd_t = max(q_sd_t, math.sqrt(float(np.mean(trim * trim)) / 2.0))
        for tau_t in (tau_frames, tau_slow_frames):
            mf_t = _matched_filter_1d(d_tgt_res, tau_t)
            mf_t[bad] = np.nan
            mt_med = float(np.nanmedian(mf_t)) if np.isfinite(mf_t).any() else 0.0
            mt_sd = _robust_sd(mf_t)
            scale_t = max(mt_sd if math.isfinite(mt_sd) else 0.0, q_sd_t)
            if not (math.isfinite(scale_t) and scale_t > 0.0):
                continue
            zt = np.nan_to_num((mf_t - mt_med) / scale_t, nan=-np.inf)
            tpks, _ = signal.find_peaks(
                zt,
                height=tgt_z_thresh,
                prominence=3.0,
                distance=min_dist,
            )
            for tpk in tpks:
                itpk = int(tpk)
                if any(abs(itpk - prev) < min_dist for prev in trial_indep_pks):
                    continue
                trial_indep_pks.append(itpk)
    n_indep_tgt_events = len(trial_indep_pks)
    q_corr = math.nan
    if quiet_src_all:
        qs = np.concatenate(quiet_src_all)
        qt = np.concatenate(quiet_tgt_all)
        if np.std(qs) > 0 and np.std(qt) > 0:
            q_corr = float(np.corrcoef(qs, qt)[0, 1])

    tgt_slow_tail_z = math.nan
    if len(tail_t_vals) >= 5:
        slope_pos = max(0.0, est) if math.isfinite(est) else 0.0
        t_res = np.asarray(tail_t_vals, dtype=np.float64) - slope_pos * np.asarray(
            tail_s_vals, dtype=np.float64
        )
        t_sd = float(np.std(t_res, ddof=1))
        if t_sd > 0.0:
            tgt_slow_tail_z = float(np.mean(t_res) / (t_sd / math.sqrt(t_res.size)))

    lipo_frac = float(lipo.sum() / valid_px.sum()) if valid_px.any() else 0.0
    return TrialBleedthroughEstimate(
        estimate=est,
        se=se,
        n_events=int(nums_arr.size),
        num=tot_num,
        den=tot_den,
        event_nums=nums_arr,
        event_dens=dens_arr,
        quiet_corr=q_corr,
        lipofuscin_fraction=lipo_frac,
        diagnostics={
            "n_spots": len(centers),
            "n_valid_px": int(valid_px.sum()),
            "n_indep_tgt_events": int(n_indep_tgt_events),
            "tgt_slow_tail_z": None if math.isnan(tgt_slow_tail_z) else tgt_slow_tail_z,
            "tail_t_vals": tail_t_vals,
            "tail_s_vals": tail_s_vals,
        },
    )


def _stream_mean_and_bbox(
    path: str | Path,
    bad: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Compute a 2-D channel-summed mean image and tight imaged bbox blockwise.

    Reads HDF5 movies in 256-frame blocks without materializing the full
    dense 2-channel canvas, dramatically reducing peak RAM on sparse SLAP2
    multi-ROI recordings.

    Parameters
    ----------
    path : str or Path
        Registered 2-channel movie (``.h5`` or ``.tif``).
    bad : np.ndarray, optional
        Boolean mask of frames to exclude from the mean image.

    Returns
    -------
    mean_sum : np.ndarray
        Float64 2-D channel-summed mean image ``(rows, cols)``.
    bbox : tuple of (int, int, int, int)
        Tight imaged bounding box ``(r0, r1, c0, c1)``.

    Raises
    ------
    ValueError
        If a TIFF movie does not have an even non-zero number of pages.
    """
    src = Path(path)
    if src.suffix.lower() == ".h5":
        with h5py.File(src, "r") as f:
            ds = f[next(iter(f.keys()))]
            n_pages, n_cols, n_rows = ds.shape
            n_frames = n_pages // 2
            sums = np.zeros((2, n_rows, n_cols), dtype=np.float64)
            cnts = np.zeros((2, n_rows, n_cols), dtype=np.int64)
            imaged = np.zeros((n_rows, n_cols), dtype=bool)
            block = 256
            for a in range(0, n_frames, block):
                b = min(n_frames, a + block)
                chunk = np.asarray(ds[a * 2 : b * 2], dtype=np.float32)
                st = np.transpose(chunk.reshape(b - a, 2, n_cols, n_rows), (0, 1, 3, 2))
                if bad is not None:
                    ok = ~bad[a:b]
                    st = st[ok]
                if st.shape[0] == 0:
                    continue
                fin = np.isfinite(st)
                imaged |= fin.any(axis=(0, 1))
                sums += np.where(fin, st, 0.0).sum(axis=0)
                cnts += fin.sum(axis=0)
    else:
        import tifffile

        with tifffile.TiffFile(src) as tf:
            pages = tf.pages
            n_pages = len(pages)
            if n_pages % 2 != 0:
                raise ValueError(
                    f"Expected 2-channel interleaved movie in {src}, got {n_pages} pages"
                )
            n_frames = n_pages // 2
            if n_frames == 0:
                raise ValueError(f"Empty TIFF movie in {src}")
            first = np.asarray(pages[0].asarray(), dtype=np.float32).T
            n_rows, n_cols = first.shape
            sums = np.zeros((2, n_rows, n_cols), dtype=np.float64)
            cnts = np.zeros((2, n_rows, n_cols), dtype=np.int64)
            imaged = np.zeros((n_rows, n_cols), dtype=bool)
            for t in range(n_frames):
                if bad is not None and t < bad.size and bool(bad[t]):
                    continue
                for ch in (0, 1):
                    pg = (
                        first
                        if (t == 0 and ch == 0)
                        else np.asarray(pages[2 * t + ch].asarray(), dtype=np.float32).T
                    )
                    fin = np.isfinite(pg)
                    imaged |= fin
                    sums[ch] += np.where(fin, pg, 0.0)
                    cnts[ch] += fin

    with np.errstate(divide="ignore", invalid="ignore"):
        ch_mean = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)
    mean_sum = ch_mean.sum(axis=0)
    if imaged.any():
        rr, cc = np.nonzero(imaged)
        bbox = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)
    else:
        bbox = (0, n_rows, 0, n_cols)
    return mean_sum, bbox


def _read_two_channel_movie(
    path: str | Path,
    crop: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Read a 2-channel registered 80 Hz movie as ``(frames, 2, rows, cols)`` float32.

    Matches MATLAB row/col orientation (transposing stored HDF5/TIFF pages).
    When ``crop=(r0, r1, c0, c1)`` is supplied for an HDF5 file, reads only
    that spatial sub-box per 256-frame block so unimaged canvas margins are
    never allocated in RAM.

    Parameters
    ----------
    path : str or Path
        Registered movie path (``.h5`` or ``.tif``).
    crop : tuple of (int, int, int, int), optional
        Optional ``(r0, r1, c0, c1)`` spatial crop in MATLAB ``(row, col)``
        coordinates.

    Returns
    -------
    np.ndarray
        Float32 array of shape ``(frames, 2, rows, cols)``.

    Raises
    ------
    ValueError
        If the movie does not have an even number of pages (2 channels).
    """
    src = Path(path)
    if src.suffix.lower() == ".h5":
        with h5py.File(src, "r") as f:
            ds = f[next(iter(f.keys()))]
            n_pages, n_cols, n_rows = ds.shape
            if n_pages % 2 != 0:
                raise ValueError(
                    f"Expected 2-channel interleaved movie in {src}, got {n_pages} pages"
                )
            r0, r1, c0, c1 = crop if crop is not None else (0, n_rows, 0, n_cols)
            n_frames = n_pages // 2
            out = np.empty((n_frames, 2, r1 - r0, c1 - c0), dtype=np.float32)
            block = 256
            for a in range(0, n_frames, block):
                b = min(n_frames, a + block)
                chunk = np.asarray(ds[a * 2 : b * 2, c0:c1, r0:r1], dtype=np.float32)
                out[a:b] = np.transpose(chunk.reshape(b - a, 2, c1 - c0, r1 - r0), (0, 1, 3, 2))
            return out
    if crop is not None:
        import tifffile

        with tifffile.TiffFile(src) as tf:
            pages = tf.pages
            n_pages = len(pages)
            if n_pages % 2 != 0:
                raise ValueError(
                    f"Expected 2-channel interleaved movie in {src}, got {n_pages} pages"
                )
            n_frames = n_pages // 2
            r0, r1, c0, c1 = crop
            out = np.empty((n_frames, 2, max(0, r1 - r0), max(0, c1 - c0)), dtype=np.float32)
            for t in range(n_frames):
                for ch in (0, 1):
                    pg = np.asarray(pages[2 * t + ch].asarray(), dtype=np.float32).T
                    out[t, ch] = pg[r0:r1, c0:c1]
            return out
    raw = np.asarray(_read_tiff_pages(src), dtype=np.float32)
    if raw.shape[0] % 2 != 0:
        raise ValueError(f"Expected 2-channel interleaved movie in {src}, got {raw.shape[0]} pages")
    n_frames = raw.shape[0] // 2
    return np.transpose(raw.reshape(n_frames, 2, raw.shape[1], raw.shape[2]), (0, 1, 3, 2))


def _load_trial_movie(
    path: str | Path,
    bad: np.ndarray | None = None,
    crop_hint: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray]:
    """Load a cropped 2-channel movie and full-FOV channel-summed mean in one pass.

    For HDF5 movies, uses chunked blockwise reads; for TIFF movies, streams
    pages once via ``tifffile.TiffFile`` without materializing the full dense
    canvas in RAM or reading the file twice.

    Parameters
    ----------
    path : str or Path
        Registered 2-channel movie (``.h5`` or ``.tif``).
    bad : np.ndarray, optional
        Boolean mask of discarded frames excluded from the mean image.
    crop_hint : tuple of (int, int, int, int), optional
        Optional ``(r0, r1, c0, c1)`` spatial crop in MATLAB ``(row, col)``
        coordinates (e.g., padded soma bounding box).

    Returns
    -------
    mean_sum : np.ndarray
        Float64 2-D channel-summed mean image ``(rows, cols)``.
    bbox : tuple of (int, int, int, int)
        Spatial crop ``(r0, r1, c0, c1)`` applied to ``stack``.
    stack : np.ndarray
        Float32 array of shape ``(frames, 2, r1 - r0, c1 - c0)``.

    Raises
    ------
    ValueError
        If the movie does not have an even non-zero number of pages.
    """
    src = Path(path)
    if src.suffix.lower() == ".h5":
        mean_sum, bbox = _stream_mean_and_bbox(src, bad)
        if crop_hint is not None:
            n_rows, n_cols = mean_sum.shape
            r0, r1, c0, c1 = crop_hint
            r0 = min(max(0, r0), n_rows)
            r1 = min(max(r0, r1), n_rows)
            c0 = min(max(0, c0), n_cols)
            c1 = min(max(c0, c1), n_cols)
            bbox = (r0, r1, c0, c1)
        stack = _read_two_channel_movie(src, crop=bbox)
        return mean_sum, bbox, stack

    import tifffile

    with tifffile.TiffFile(src) as tf:
        pages = tf.pages
        n_pages = len(pages)
        if n_pages % 2 != 0:
            raise ValueError(f"Expected 2-channel interleaved movie in {src}, got {n_pages} pages")
        n_frames = n_pages // 2
        if n_frames == 0:
            raise ValueError(f"Empty TIFF movie in {src}")
        first = np.asarray(pages[0].asarray(), dtype=np.float32).T
        n_rows, n_cols = first.shape

        if crop_hint is not None:
            r0, r1, c0, c1 = crop_hint
            r0 = min(max(0, r0), n_rows)
            r1 = min(max(r0, r1), n_rows)
            c0 = min(max(0, c0), n_cols)
            c1 = min(max(c0, c1), n_cols)
        else:
            r0, r1, c0, c1 = 0, n_rows, 0, n_cols

        sums = np.zeros((2, n_rows, n_cols), dtype=np.float64)
        cnts = np.zeros((2, n_rows, n_cols), dtype=np.int64)
        imaged = np.zeros((n_rows, n_cols), dtype=bool)
        out = np.empty((n_frames, 2, r1 - r0, c1 - c0), dtype=np.float32)
        for t in range(n_frames):
            use_mean = bad is None or t >= bad.size or not bool(bad[t])
            for ch in (0, 1):
                pg = (
                    first
                    if (t == 0 and ch == 0)
                    else np.asarray(pages[2 * t + ch].asarray(), dtype=np.float32).T
                )
                out[t, ch] = pg[r0:r1, c0:c1]
                fin = np.isfinite(pg)
                if crop_hint is None:
                    imaged |= fin
                if use_mean:
                    sums[ch] += np.where(fin, pg, 0.0)
                    cnts[ch] += fin

    if crop_hint is None and imaged.any():
        rr, cc = np.nonzero(imaged)
        r0, r1 = int(rr.min()), int(rr.max()) + 1
        c0, c1 = int(cc.min()), int(cc.max()) + 1
        if (r0, r1, c0, c1) != (0, n_rows, 0, n_cols):
            out = np.ascontiguousarray(out[:, :, r0:r1, c0:c1])

    with np.errstate(divide="ignore", invalid="ignore"):
        ch_mean = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)
    return ch_mean.sum(axis=0), (r0, r1, c0, c1), out


def _read_alignment(path: str | Path) -> dict[str, Any]:
    """Read alignment fields needed for calibration from ``*_ALIGNMENTDATA.h5``.

    Parameters
    ----------
    path : str or Path
        Path to ``*_ALIGNMENTDATA.h5``.

    Returns
    -------
    dict
        Keys ``align_hz``, ``num_channels``, ``rec_neg_err``, ``motion_r``,
        ``motion_c``.
    """
    with h5py.File(path, "r") as f:
        align_hz = float(np.asarray(f["alignHz"][()]).ravel()[0]) if "alignHz" in f else 80.0
        n_ch = int(np.asarray(f["numChannels"][()]).ravel()[0]) if "numChannels" in f else 2
        rne = np.asarray(f["recNegErr"][()], dtype=np.float64).ravel() if "recNegErr" in f else None
        mr = np.asarray(f["motionDSr"][()], dtype=np.float64).ravel() if "motionDSr" in f else None
        mc = np.asarray(f["motionDSc"][()], dtype=np.float64).ravel() if "motionDSc" in f else None
        reg_failed = (
            bool(np.asarray(f["registrationFailed"][()]).ravel()[0])
            if "registrationFailed" in f
            else False
        )
    return {
        "align_hz": align_hz,
        "num_channels": n_ch,
        "rec_neg_err": rne,
        "motion_r": mr,
        "motion_c": mc,
        "registration_failed": reg_failed,
    }


def _discover_registered_trials(
    moco_dir: Path,
    target_hz: int = 80,
) -> list[tuple[str, Path, Path]]:
    """Find ``(dmd_key, movie_path, alignment_path)`` pairs at ``target_hz`` in ``moco_dir``.

    Of a TIFF and an HDF5 movie of the same stem, takes the alignment file's
    (:func:`giant_python.io.registered_movie.current_movie`), and selects only
    movies matching ``target_hz`` so other downsampling rates (e.g. 40 Hz or
    100 Hz) cannot be paired with mismatched alignment metadata.

    Parameters
    ----------
    moco_dir : Path
        Motion-correction directory containing registered movies and alignment
        files.
    target_hz : int
        Target registered movie frame rate in Hz (default 80).

    Returns
    -------
    list of (str, Path, Path)
        Sorted list of ``(dmd_label, movie_path, alignment_path)``.
    """
    movies = sorted(moco_dir.glob(f"*_REGISTERED_DOWNSAMPLED-{int(target_hz)}Hz.h5")) + sorted(
        moco_dir.glob(f"*_REGISTERED_DOWNSAMPLED-{int(target_hz)}Hz.tif")
    )
    seen_stems: set[str] = set()
    out: list[tuple[str, Path, Path]] = []
    for mov in movies:
        stem = _REGISTERED_RE.sub("", mov.stem)
        if stem in seen_stems:
            continue
        adata = moco_dir / f"{stem}_ALIGNMENTDATA.h5"
        if not adata.exists():
            continue
        seen_stems.add(stem)
        mov = current_movie(moco_dir, mov.stem, adata)
        m = _DMD_RE.search(stem)
        dmd = f"DMD{m.group(1)}" if m else "DMD1"
        out.append((dmd, mov, adata))
    return out


def _read_regstats_optional(
    moco_dir: Path,
    stem: str,
    target_hz: int = 80,
    expected_shape: tuple[int, int] | None = None,
    alignment_path: Path | None = None,
) -> tuple[np.ndarray | None, float | None]:
    """Read ``fast_rel`` maps and Ch1/Ch2 gain ratio from ``REGSTATS`` if present.

    Matches the exact ``target_hz`` sidecar (``{stem}_REGSTATS-{target_hz}Hz.h5``),
    verifies its ``alignment_digest`` against ``alignment_path`` when provided,
    and checks its spatial shape against ``expected_shape``.

    Parameters
    ----------
    moco_dir : Path
        Motion-correction directory.
    stem : str
        Trial stem (before ``_REGISTERED_DOWNSAMPLED``).
    target_hz : int
        Sampling rate of the registered movie in Hz (default 80).
    expected_shape : tuple of (int, int), optional
        Expected ``(rows, cols)`` of ``fast_rel`` maps.
    alignment_path : Path, optional
        Corresponding ``*_ALIGNMENTDATA.h5`` used to verify ``alignment_digest``.

    Returns
    -------
    fast_rel : np.ndarray or None
        Array of shape ``(channels, rows, cols)`` when available and verified.
    gain_ratio : float or None
        Median ``g2_ch1 / g2_ch2`` ratio when both channels have gain curves.
    """
    sidecar = moco_dir / f"{stem}_REGSTATS-{int(target_hz)}Hz.h5"
    if not sidecar.exists():
        return None, None
    try:
        with h5py.File(sidecar, "r") as f:
            if alignment_path is not None:
                from ..extraction.raster.trial_data import _verify_regstats_digest

                if not _verify_regstats_digest(f, alignment_path):
                    return None, None
            frel = None
            if "maps/fast_rel" in f:
                raw = np.asarray(f["maps/fast_rel"][()], dtype=np.float32)
                if raw.ndim == 3:
                    frel = np.transpose(raw, (0, 2, 1))
                    if expected_shape is not None and frel.shape[1:] != expected_shape:
                        frel = None
            gratio = None
            if "gain/g2" in f:
                g2 = np.asarray(f["gain/g2"][()], dtype=np.float64)
                if g2.ndim == 2 and g2.shape[0] >= 2:
                    g1_med = float(np.nanmedian(g2[0]))
                    g2_med = float(np.nanmedian(g2[1]))
                    if math.isfinite(g1_med) and math.isfinite(g2_med) and g2_med > 0:
                        gratio = g1_med / g2_med
            return frel, gratio
    except OSError:
        return None, None


def _trial_mean_sum(stack: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Compute a 2-D channel-summed mean image over non-bad frames for rigid alignment.

    Parameters
    ----------
    stack : np.ndarray
        Movie of shape ``(frames, channels, rows, cols)``.
    bad : np.ndarray
        Boolean mask of excluded frames.

    Returns
    -------
    np.ndarray
        Float64 2-D image ``(rows, cols)`` with NaN replaced by 0.
    """
    ok = ~bad
    with np.errstate(invalid="ignore"):
        ch_mean = np.nanmean(stack[ok], axis=0) if ok.any() else np.nanmean(stack, axis=0)
    im = np.nansum(ch_mean, axis=0).astype(np.float64)
    return np.nan_to_num(im, nan=0.0)


def _estimate_rigid_shift(ref_im: np.ndarray, mov_im: np.ndarray) -> tuple[int, int]:
    """Estimate integer ``(d_row, d_col)`` shift mapping ``ref_im`` into ``mov_im``.

    Uses normalized phase cross-correlation on the common zero-padded canvas.

    Parameters
    ----------
    ref_im, mov_im : np.ndarray
        2-D mean images of the annotation trial and target trial.

    Returns
    -------
    tuple of (int, int)
        Integer ``(d_row, d_col)`` shift to apply to masks in ``ref_im``
        coordinates so they align with ``mov_im``.
    """
    from skimage.registration import phase_cross_correlation

    h = max(ref_im.shape[0], mov_im.shape[0])
    w = max(ref_im.shape[1], mov_im.shape[1])
    a = np.zeros((h, w), dtype=np.float64)
    b = np.zeros((h, w), dtype=np.float64)
    a[: ref_im.shape[0], : ref_im.shape[1]] = ref_im
    b[: mov_im.shape[0], : mov_im.shape[1]] = mov_im
    shift, _, _ = phase_cross_correlation(b, a, normalization=None)
    return int(round(float(shift[0]))), int(round(float(shift[1])))


def _shift_mask(
    mask: np.ndarray,
    d_row: int,
    d_col: int,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Shift a boolean 2-D mask by ``(d_row, d_col)`` onto ``target_shape``.

    Parameters
    ----------
    mask : np.ndarray
        2-D boolean mask in the annotation trial's frame.
    d_row, d_col : int
        Row and column shift into the target trial's frame.
    target_shape : tuple of (int, int)
        ``(rows, cols)`` of the target trial's frame.

    Returns
    -------
    np.ndarray
        Shifted boolean mask of shape ``target_shape``.
    """
    rr, cc = np.nonzero(mask)
    rr_s = rr + int(d_row)
    cc_s = cc + int(d_col)
    in_b = (rr_s >= 0) & (rr_s < target_shape[0]) & (cc_s >= 0) & (cc_s < target_shape[1])
    out = np.zeros(target_shape, dtype=bool)
    out[rr_s[in_b], cc_s[in_b]] = True
    return out


def calibrate_session(
    moco_dir: str | Path,
    mode: str,
    *,
    session_id: str | None = None,
    activity_channel: int = 1,
    annotations_path: str | Path | None = None,
    max_trials: int | None = None,
    asset_uri: str = "",
    codeocean_asset_id: str = "",
    soma_params: SomaCalibrationParams | None = None,
    single_params: SingleIndicatorParams | None = None,
) -> tuple[SessionMeasurement, dict[str, Any]]:
    """Measure bleedthrough across all registered trials and DMD paths of a session.

    Events from both DMD paths are pooled (both paths share the same detection
    optics and SiPMs), and the DMD1 vs. DMD2 difference z-score is reported as
    a consistency QC check.

    Parameters
    ----------
    moco_dir : str or Path
        Directory containing registered 80 Hz movies and ``*_ALIGNMENTDATA.h5``.
    mode : {'soma', 'single-indicator'}
        ``'soma'`` measures ``secondary -> activity`` (e.g., red calcium into
        green) from annotated somata. ``'single-indicator'`` measures
        ``activity -> secondary`` (e.g., green-only iGluSnFR into red).
    session_id : str, optional
        Session label for provenance (default: parent folder name).
    activity_channel : int
        One-based physical channel of the primary activity signal (1 for
        standard Allen rigs, 2 for flipped rigs such as Wisconsin).
    annotations_path : str or Path, optional
        Path to ``annotations.h5`` containing soma ROIs (required for
        ``mode='soma'``).
    max_trials : int, optional
        Optional cap on the number of trial-paths processed (for quick runs).
    asset_uri : str, optional
        Open-data S3 URI (e.g. ``'s3://aind-open-data/<session>'``) recorded
        in provenance.
    codeocean_asset_id : str, optional
        Code Ocean data asset UUID recorded in provenance.
    soma_params : SomaCalibrationParams, optional
        Parameters for ``mode='soma'``.
    single_params : SingleIndicatorParams, optional
        Parameters for ``mode='single-indicator'``.

    Returns
    -------
    measurement : SessionMeasurement
        Pooled session measurement with DMD consistency and QC flags.
    report : dict
        Detailed per-trial and per-DMD diagnostic dictionary.

    Raises
    ------
    ValueError
        If ``mode`` is invalid, ``activity_channel`` is not 1 or 2, or no
        registered 2-channel trials are found.
    """
    if mode not in ("soma", "single-indicator"):
        raise ValueError(f"mode must be 'soma' or 'single-indicator', not {mode!r}")
    if activity_channel not in (1, 2):
        raise ValueError(f"activity_channel must be 1 or 2, not {activity_channel!r}")

    moco = Path(moco_dir)
    sid = session_id or moco.parent.name
    target_hz = 80
    all_trials = _discover_registered_trials(moco, target_hz=target_hz)
    if not all_trials:
        raise ValueError(f"No registered {target_hz} Hz movies with ALIGNMENTDATA found in {moco}")
    trials = all_trials[: int(max_trials)] if max_trials is not None else all_trials

    act_idx = activity_channel - 1
    sec_idx = 1 - act_idx
    if mode == "soma":
        # Source is secondary (red calcium), target is activity (green)
        src_idx, tgt_idx = sec_idx, act_idx
        direction = "ch2_to_ch1" if src_idx == 1 else "ch1_to_ch2"
        method = "soma_decay_tail"
        min_events = (soma_params or SomaCalibrationParams()).min_events
        n_boot = (soma_params or SomaCalibrationParams()).n_bootstrap
    else:
        # Source is activity (green-only), target is secondary (red)
        src_idx, tgt_idx = act_idx, sec_idx
        direction = "ch1_to_ch2" if src_idx == 0 else "ch2_to_ch1"
        method = "single_indicator_decay"
        min_events = (single_params or SingleIndicatorParams()).min_events
        n_boot = (single_params or SingleIndicatorParams()).n_bootstrap

    soma_by_dmd: dict[str, list[np.ndarray]] = {}
    ann_ref_stem: dict[str, str] = {}
    ann_ref_im: dict[str, np.ndarray] = {}
    trials_by_stem = {
        _REGISTERED_RE.sub("", mov.stem): (mov, adata) for _, mov, adata in all_trials
    }
    if mode == "soma":
        if annotations_path is None:
            raise ValueError("annotations_path is required for mode='soma'")
        ann_list = read_annotations(annotations_path)
        for idx, path_ann in enumerate(ann_list, start=1):
            path_num = path_ann.path if getattr(path_ann, "path", 0) else idx
            somas = [r.mask for r in path_ann.rois if r.is_soma and r.mask.size]
            if somas:
                dmd_key = f"DMD{path_num}"
                soma_by_dmd[dmd_key] = somas
                ref_stem = (
                    _REGISTERED_RE.sub("", PurePosixPath(path_ann.fn.replace("\\", "/")).stem)
                    if path_ann.fn
                    else ""
                )
                if ref_stem and ref_stem in trials_by_stem:
                    ann_ref_stem[dmd_key] = ref_stem
                    ref_mov, ref_ad = trials_by_stem[ref_stem]
                    ref_align = _read_alignment(ref_ad)
                    if (
                        not ref_align["registration_failed"]
                        and round(ref_align["align_hz"]) == target_hz
                        and ref_align["num_channels"] == 2
                    ):
                        ref_disc = (
                            discard_frames(ref_align["rec_neg_err"], ref_align["align_hz"])
                            if ref_align["rec_neg_err"] is not None
                            else None
                        )
                        ann_ref_im[dmd_key], _ = _stream_mean_and_bbox(ref_mov, ref_disc)

    all_nums: list[np.ndarray] = []
    all_dens: list[np.ndarray] = []
    dmd_nums: dict[str, list[np.ndarray]] = {}
    dmd_dens: dict[str, list[np.ndarray]] = {}
    gain_ratios: list[float] = []
    trial_reports: list[dict[str, Any]] = []
    qc_notes: list[str] = []
    total_indep_tgt_events = 0
    pooled_tail_t: list[float] = []
    pooled_tail_s: list[float] = []

    for dmd, mov_path, adata_path in trials:
        align = _read_alignment(adata_path)
        stem = _REGISTERED_RE.sub("", mov_path.stem)
        if align["registration_failed"]:
            qc_notes.append(f"Excluded {stem}: registrationFailed")
            continue
        if align["num_channels"] != 2 or round(align["align_hz"]) != target_hz:
            continue
        if mode == "soma" and dmd not in soma_by_dmd:
            continue
        disc_full = (
            discard_frames(align["rec_neg_err"], align["align_hz"])
            if align["rec_neg_err"] is not None
            else None
        )
        crop_hint: tuple[int, int, int, int] | None = None
        if mode == "soma" and dmd in soma_by_dmd:
            union_m = np.zeros_like(soma_by_dmd[dmd][0], dtype=bool)
            for sm in soma_by_dmd[dmd]:
                union_m |= sm
            if union_m.any():
                sr, sc = np.nonzero(union_m)
                pad = 40
                crop_hint = (
                    int(sr.min()) - pad,
                    int(sr.max()) + 1 + pad,
                    int(sc.min()) - pad,
                    int(sc.max()) + 1 + pad,
                )
        mov_im, bbox, stack = _load_trial_movie(mov_path, disc_full, crop_hint=crop_hint)
        r0, r1, c0, c1 = bbox
        full_shape = mov_im.shape
        n_f = stack.shape[0]
        disc = disc_full[:n_f] if disc_full is not None else np.zeros(n_f, dtype=bool)
        max_step = (
            (soma_params or SomaCalibrationParams()).max_frame_step_px
            if mode == "soma"
            else (single_params or SingleIndicatorParams()).max_frame_step_px
        )
        buf = (
            (soma_params or SomaCalibrationParams()).motion_buffer_frames
            if mode == "soma"
            else (single_params or SingleIndicatorParams()).motion_buffer_frames
        )
        bad = motion_bad_frames(disc, align["motion_r"], align["motion_c"], max_step, buf)
        frel, gratio = _read_regstats_optional(
            moco,
            stem,
            target_hz=target_hz,
            expected_shape=full_shape,
            alignment_path=adata_path,
        )
        if gratio is not None:
            gain_ratios.append(gratio)
        frel_src = (
            frel[src_idx, r0:r1, c0:c1] if frel is not None and frel.shape[0] > src_idx else None
        )
        frel_tgt = (
            frel[tgt_idx, r0:r1, c0:c1] if frel is not None and frel.shape[0] > tgt_idx else None
        )

        src_mov = stack[:, src_idx]
        tgt_mov = stack[:, tgt_idx]
        if mode == "soma":
            somas = soma_by_dmd.get(dmd, [])
            if not somas:
                continue
            ref_stem = ann_ref_stem.get(dmd, "")
            if stem == ref_stem:
                d_row, d_col = 0, 0
            elif dmd in ann_ref_im:
                d_row, d_col = _estimate_rigid_shift(ann_ref_im[dmd], mov_im)
            else:
                # Without the annotation reference trial, we cannot safely align
                # soma masks across independently registered trial frames.
                qc_notes.append(
                    f"Skipped {stem}: annotation reference trial for {dmd} not found in {moco}"
                )
                continue
            shifted_full = [_shift_mask(m, d_row, d_col, full_shape) for m in somas]
            aligned_union = np.zeros(full_shape, dtype=bool)
            for sm in shifted_full:
                aligned_union |= sm
            if aligned_union.any():
                ar, ac = np.nonzero(aligned_union)
                ar0, ar1 = int(ar.min()), int(ar.max()) + 1
                ac0, ac1 = int(ac.min()), int(ac.max()) + 1
                if ar0 < r0 or ar1 > r1 or ac0 < c0 or ac1 > c1:
                    r0, r1 = min(r0, ar0), max(r1, ar1)
                    c0, c1 = min(c0, ac0), max(c1, ac1)
                    bbox = (r0, r1, c0, c1)
                    stack = _read_two_channel_movie(mov_path, crop=bbox)
                    src_mov = stack[:, src_idx]
                    tgt_mov = stack[:, tgt_idx]
                    frel_src = (
                        frel[src_idx, r0:r1, c0:c1]
                        if frel is not None and frel.shape[0] > src_idx
                        else None
                    )
                    frel_tgt = (
                        frel[tgt_idx, r0:r1, c0:c1]
                        if frel is not None and frel.shape[0] > tgt_idx
                        else None
                    )
            fitted_somas = [m[r0:r1, c0:c1] for m in shifted_full]
            res = estimate_soma_bleedthrough(
                src_mov,
                tgt_mov,
                fitted_somas,
                bad,
                align_hz=align["align_hz"],
                params=soma_params,
                fast_rel_src=frel_src,
                fast_rel_tgt=frel_tgt,
            )
        else:
            res = estimate_single_indicator_bleedthrough(
                src_mov,
                tgt_mov,
                bad,
                align_hz=align["align_hz"],
                params=single_params,
                fast_rel_src=frel_src,
                fast_rel_tgt=frel_tgt,
            )

        trial_reports.append({
            "trial": stem,
            "dmd": dmd,
            "estimate": None if math.isnan(res.estimate) else res.estimate,
            "se": None if math.isnan(res.se) else res.se,
            "n_events": res.n_events,
            "rising_estimate": None if math.isnan(res.rising_estimate) else res.rising_estimate,
            "quiet_corr": None if math.isnan(res.quiet_corr) else res.quiet_corr,
            "lipofuscin_fraction": res.lipofuscin_fraction,
            "n_indep_tgt_events": res.diagnostics.get("n_indep_tgt_events"),
            "tgt_slow_tail_z": res.diagnostics.get("tgt_slow_tail_z"),
        })
        if mode == "single-indicator":
            total_indep_tgt_events += int(res.diagnostics.get("n_indep_tgt_events") or 0)
            pooled_tail_t.extend(res.diagnostics.get("tail_t_vals") or ())
            pooled_tail_s.extend(res.diagnostics.get("tail_s_vals") or ())
        if res.n_events > 0:
            all_nums.append(res.event_nums)
            all_dens.append(res.event_dens)
            dmd_nums.setdefault(dmd, []).append(res.event_nums)
            dmd_dens.setdefault(dmd, []).append(res.event_dens)

    den_valid = False
    se_valid = False
    if all_nums:
        ev_n = np.concatenate(all_nums)
        ev_d = np.concatenate(all_dens)
        tot_den = float(ev_d.sum())
        den_valid = math.isfinite(tot_den) and tot_den > 0.0
        est = float(ev_n.sum() / tot_den) if den_valid else 0.0
        raw_se = _bootstrap_ratio_se(ev_n, ev_d, n_boot)
        se_valid = math.isfinite(raw_se) and raw_se >= 0.0
        se = float(raw_se) if se_valid else 0.0
        n_events = int(ev_n.size)
        if not den_valid:
            qc_notes.append("Non-positive pooled noise-corrected denominator (unidentifiable fit)")
        if not se_valid:
            qc_notes.append("Bootstrap standard error could not be estimated")
    else:
        est, se, n_events = 0.0, 0.0, 0
        qc_notes.append("No qualifying active events found")

    dmd_est: dict[str, float] = {}
    dmd_se: dict[str, float] = {}
    for dmd, nlist in sorted(dmd_nums.items()):
        dn = np.concatenate(nlist)
        dd = np.concatenate(dmd_dens[dmd])
        if float(dd.sum()) > 0.0:
            dmd_est[dmd] = float(dn.sum() / dd.sum())
            dmd_se[dmd] = _bootstrap_ratio_se(dn, dd, n_boot)

    dmd_diff_z: float | None = None
    if len(dmd_est) >= 2:
        keys = sorted(dmd_est)
        k1, k2 = keys[0], keys[1]
        se1, se2 = dmd_se.get(k1, math.nan), dmd_se.get(k2, math.nan)
        comb = math.hypot(se1, se2) if math.isfinite(se1) and math.isfinite(se2) else math.nan
        if math.isfinite(comb) and comb > 0.0:
            dmd_diff_z = abs(dmd_est[k1] - dmd_est[k2]) / comb
            if dmd_diff_z > 3.5:
                qc_notes.append(
                    f"DMD consistency warning: {k1}={dmd_est[k1]:.4f} vs "
                    f"{k2}={dmd_est[k2]:.4f} (z={dmd_diff_z:.2f})"
                )

    undeclared_target = False
    if mode == "single-indicator":
        indep_thresh = min(5, max(3, int(round(0.2 * max(n_events, 1)))))
        if total_indep_tgt_events >= indep_thresh:
            undeclared_target = True
            qc_notes.append(
                f"Possible undeclared target-channel indicator: detected "
                f"{total_indep_tgt_events} independent target-channel events"
            )
        if len(pooled_tail_t) >= 5:
            slope_pos = max(0.0, est) if den_valid else 0.0
            t_res = np.asarray(pooled_tail_t, dtype=np.float64) - slope_pos * np.asarray(
                pooled_tail_s, dtype=np.float64
            )
            t_sd = float(np.std(t_res, ddof=1))
            if t_sd > 0.0:
                tail_z = float(np.mean(t_res) / (t_sd / math.sqrt(t_res.size)))
                if tail_z > 5.0:
                    undeclared_target = True
                    qc_notes.append(
                        f"Possible undeclared slow target-channel indicator: "
                        f"post-event target tail excess z={tail_z:.2f}"
                    )

    if n_events < min_events:
        qc_notes.append(f"Only {n_events} events found (minimum {min_events})")
    if not (-0.05 <= est <= 0.5):
        qc_notes.append(f"Estimate {est:.4f} outside physically plausible range [-0.05, 0.5]")

    qc_pass = (
        den_valid
        and se_valid
        and n_events >= min_events
        and (-0.05 <= est <= 0.5)
        and not undeclared_target
    )
    med_gain = float(np.median(gain_ratios)) if gain_ratios else None
    meas = SessionMeasurement(
        session_id=sid,
        direction=direction,
        method=method,
        estimate=est,
        se=se,
        n_events=n_events,
        n_trials=len(trial_reports),
        dmd_estimates=dmd_est,
        dmd_diff_z=dmd_diff_z,
        gain_ratio=med_gain,
        qc_pass=qc_pass,
        qc_notes=tuple(qc_notes),
        asset_uri=asset_uri,
        codeocean_asset_id=codeocean_asset_id,
    )
    report = {
        "measurement": meas.to_dict(),
        "trials": trial_reports,
    }
    return meas, report
