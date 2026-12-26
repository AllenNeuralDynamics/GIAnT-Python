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
import warnings

import numpy as np
from scipy.ndimage import uniform_filter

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


def _quiet_bins(pooled: np.ndarray, passes: int = 8, z: float = 2.5) -> np.ndarray:
    """Mark the time bins without a transient in locally pooled traces.

    Per column, bins above the quiet level (the median of the bins still
    marked) by ``z`` SDs, the SD taken from the bins below that level, are
    dropped, with the bin after each, until nothing changes. The first round
    takes level and SD from the 25th and 10th percentiles, so that transients
    may fill up to about two thirds of the window.

    Parameters
    ----------
    pooled : np.ndarray
        Traces of shape ``(bins, pixels)``, NaN where not measured.
    passes : int
        Most rounds.
    z : float
        Threshold in SDs.

    Returns
    -------
    np.ndarray
        Bool of the same shape, True at quiet bins.
    """
    quiet = np.isfinite(pooled)
    for k in range(passes):
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            if k == 0:
                q10, q25 = np.nanpercentile(pooled, [10, 25], axis=0)
                sd = (q25 - q10) / (1.2815515655446004 - 0.6744897501960817)
                mid = q25 + 0.6744897501960817 * sd
            else:
                mid = np.nanmedian(np.where(quiet, pooled, np.nan), axis=0)
                low = np.where(pooled < mid, mid - pooled, np.nan)
                sd = np.nanmedian(low, axis=0) / 0.6744897501960817
        high = pooled > mid + z * np.nan_to_num(sd)
        high[1:] |= high[:-1].copy()
        new = np.isfinite(pooled) & ~high
        # a column without a quiet bin keeps the last round's
        new = np.where(new.any(axis=0), new, quiet)
        if np.array_equal(new, quiet):
            break
        quiet = new
    return quiet


def quiet_level_80hz(
    movie: np.ndarray,
    bad_frames: np.ndarray | None = None,
    align_hz: float = 80.0,
    window_s: float = 20.0,
    bin_s: float = 0.25,
    pool_px: int = 5,
    skip_px: int = 3,
    min_neighbors: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate each pixel's slow level between transients in an 80 Hz movie.

    The level is a plain mean of the pixel's samples over the quiet time bins
    of a sliding window. Which bins are quiet is decided on the traces of the
    ring around it, ``pool_px`` x ``pool_px`` pixels without the inner
    ``skip_px`` x ``skip_px``: registration spreads each count over adjacent
    pixels, so the direct neighbours hold counts of the pixel itself. At a
    fraction of a photon per sample a quantile or a clipped mean of the
    pixel's own samples lies far below their mean, while a mean over bins
    chosen from other counts is right at any count. A pixel with too few
    measured pixels in its ring takes the mean of all its samples in the
    window. A signal that does not reach the ring, narrower than the
    microscope's focus, is not recognized as a transient.

    Parameters
    ----------
    movie : np.ndarray
        Movie of shape ``(frames, rows, cols)``, NaN where not imaged.
    bad_frames : np.ndarray, optional
        Boolean mask of frames to leave out.
    align_hz : float
        Frame rate in Hz.
    window_s, bin_s : float
        Sliding window and time bin in seconds.
    pool_px : int
        Side of the pooling square (odd).
    skip_px : int
        Side of the square left out around the pixel (odd, below ``pool_px``).
    min_neighbors : float
        Least number of the ring's pixels measured in the window's bins, on average
        and in units of the pixel's own samples, to choose quiet bins.

    Returns
    -------
    knots : np.ndarray
        Frames (float) at which the level is given, ``(k,)``.
    imaged : np.ndarray
        Bool ``(rows, cols)``: the pixels with a sample in a kept frame.
    level : np.ndarray
        The level at the knots, ``(k, imaged pixels)``.
    """
    n_f, n_r, n_c = movie.shape
    good = np.ones(n_f, dtype=bool) if bad_frames is None else ~np.asarray(bad_frames, dtype=bool)
    nb = max(1, int(round(bin_s * align_hz)))
    n_bin = max(1, n_f // nb)
    w = max(4, min(int(round(window_s / bin_s)), n_bin))
    half, step = w // 2, max(1, w // 4)
    centers = np.unique(np.concatenate([np.arange(0, n_bin, step), [n_bin - 1]]))
    halo, strip = int(pool_px) // 2, 64
    size, n_pool = (1, int(pool_px), int(pool_px)), float(int(pool_px) ** 2)
    core, n_core = (1, int(skip_px), int(skip_px)), float(int(skip_px) ** 2)
    imaged = np.zeros((n_r, n_c), dtype=bool)
    levels = []
    # strips of rows, with the rings' rows, bound the memory
    for r0 in range(0, n_r, strip):
        r1 = min(n_r, r0 + strip)
        a0, a1 = max(0, r0 - halo), min(n_r, r1 + halo)
        total = np.zeros((n_bin, a1 - a0, n_c), dtype=np.float64)
        count = np.zeros_like(total)
        for k in range(n_bin):
            stop = n_f if k == n_bin - 1 else (k + 1) * nb  # the last bin takes the rest
            block = movie[k * nb : stop, a0:a1][good[k * nb : stop]]
            fin = np.isfinite(block)
            total[k] = np.where(fin, block, 0.0).sum(axis=0, dtype=np.float64)
            count[k] = fin.sum(axis=0)
        n_all = count.sum(axis=0)
        px = n_all > 0
        px[: r0 - a0] = px[r1 - a0 :] = False
        imaged[r0:r1] = px[r0 - a0 : r1 - a0]
        if not px.any():
            continue
        # each pixel relative to its own mean, so that a pixel missing in some
        # bins does not move the pooled trace
        mean = total.sum(axis=0) / np.maximum(n_all, 1.0)
        excess = total - count * mean
        tot_v, cnt_v = total[:, px], count[:, px]
        # the ring alone (rounding leaves no exact zeros)
        pool_n = uniform_filter(count, size=size, mode="constant")[:, px] * n_pool
        pool_n -= uniform_filter(count, size=core, mode="constant")[:, px] * n_core
        pool_y = uniform_filter(excess, size=size, mode="constant")[:, px] * n_pool
        pool_y -= uniform_filter(excess, size=core, mode="constant")[:, px] * n_core
        seen = pool_n > 0.5
        pool_v = np.where(seen, pool_y / np.where(seen, pool_n, 1.0), np.nan)
        level = np.empty((centers.size, tot_v.shape[1]))
        for i, c in enumerate(centers):
            # a full window at the movie's ends too
            lo = int(np.clip(c - half, 0, max(0, n_bin - w)))
            sl = slice(lo, min(n_bin, lo + w))
            own = cnt_v[sl].sum(axis=0)
            enough = pool_n[sl].sum(axis=0) >= min_neighbors * np.maximum(own, 1.0)
            # a bin without a sample in the ring cannot be judged: left out
            quiet = np.where(enough, _quiet_bins(pool_v[sl]), True)
            quiet |= ((cnt_v[sl] * quiet).sum(axis=0) == 0) & (own > 0)
            n = (cnt_v[sl] * quiet).sum(axis=0)
            q = (tot_v[sl] * quiet).sum(axis=0)
            level[i] = np.where(n > 0, q / np.maximum(n, 1.0), mean[px])
        levels.append(level)
    level_v = np.concatenate(levels, axis=1) if levels else np.empty((centers.size, 0))
    return (centers + 0.5) * nb - 0.5, imaged, level_v


def preclean_activity_movie_80hz(
    act_movie: np.ndarray,
    sec_movie: np.ndarray,
    alpha_sec_to_act: float,
    bad_frames: np.ndarray | None = None,
    align_hz: float = 80.0,
    sec_baseline_window_s: float = 20.0,
) -> np.ndarray:
    """Subtract dynamic secondary-channel bleedthrough from an 80 Hz activity movie.

    Designed to run **before** ``slap2-f0`` and localization when
    ``secondary_role == 'calcium'``. The F0 network reads channel 1 as
    recorded; red transients outlast its +/-100 ms blind window, so it takes
    part of them into its baseline, and unmixing around that baseline then
    subtracts this part a second time. Without the red transients the
    baseline is the activity channel's own.

    Only the secondary channel's excess over its level between transients
    (:func:`quiet_level_80hz`) is subtracted, so the activity channel's static
    level is kept. The secondary channel's noise is subtracted with it: see
    :func:`subtracted_noise_var_80hz` before a network's ``/sd`` of the
    cleaned movie is used by an extraction that unmixes the raw samples.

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
        Sliding window for ``sec_movie``'s level in seconds.

    Returns
    -------
    np.ndarray
        Cleaned activity movie (float32, same shape and NaN mask as
        ``act_movie``).
    """
    out = np.array(act_movie, dtype=np.float32)
    alpha = float(alpha_sec_to_act)
    if not math.isfinite(alpha) or alpha == 0.0 or out.shape[0] == 0:
        return out
    sec = np.asarray(sec_movie, dtype=np.float32)
    knots, imaged, level = quiet_level_80hz(sec, bad_frames, align_hz, sec_baseline_window_s)
    n_f, block = out.shape[0], 256
    for t0 in range(0, n_f, block):
        t = np.arange(t0, min(n_f, t0 + block), dtype=np.float64)
        x = np.interp(t, knots, np.arange(knots.size, dtype=np.float64))
        i0 = np.minimum(x.astype(np.int64), max(0, knots.size - 2))
        i1 = np.minimum(i0 + 1, knots.size - 1)
        frac = (x - i0)[:, None]
        # at the imaged pixels only, and only where both channels are finite
        sec_v = sec[t0 : t0 + t.size][:, imaged]
        excess = sec_v - ((1.0 - frac) * level[i0] + frac * level[i1])
        act = out[t0 : t0 + t.size]
        act[:, imaged] -= np.where(np.isfinite(excess), alpha * excess, 0.0).astype(np.float32)
    return out


def subtracted_noise_var_80hz(
    sec_movie: np.ndarray,
    alpha_sec_to_act: float,
    bad_frames: np.ndarray | None = None,
    align_hz: float = 80.0,
    lag_s: float = 0.125,
    act_movie: np.ndarray | None = None,
) -> np.ndarray:
    """Return the noise variance that the pre-cleaning adds to each pixel.

    :func:`preclean_activity_movie_80hz` subtracts ``alpha`` times the
    secondary channel, and with it that channel's own noise. An F0 network
    that reads the cleaned movie counts this noise in its ``/sd``; an
    extraction that unmixes the raw samples adds it by itself
    (:func:`propagate_unmixed_variance`), so it must be taken out of ``/sd``
    before (:func:`deflate_sd_80hz`).

    The secondary channel's noise per frame is a constant times its
    brightness (photon counts). The constant is one for the whole movie, the
    median over pixels of half the mean squared difference of frames
    ``lag_s`` apart over the mean: neighbouring 80 Hz frames share samples,
    frames 0.1 s apart no longer do. The median ignores pixels with
    transients. For transients of the whole field, the movie's 0.25 s blocks
    whose squared differences, pooled over all pixels, stand out are left out
    (longer blocks where few pixels are measured).

    Parameters
    ----------
    sec_movie : np.ndarray
        Secondary-channel movie of shape ``(frames, rows, cols)``.
    alpha_sec_to_act : float
        Bleedthrough coefficient subtracted from the activity channel.
    bad_frames : np.ndarray, optional
        Boolean mask of frames to leave out.
    align_hz : float
        Frame rate in Hz.
    lag_s : float
        Distance of the compared frames in seconds.
    act_movie : np.ndarray, optional
        The activity channel's movie. The variance is then the mean over the
        frames where it is measured, 0 in those without the secondary channel.

    Returns
    -------
    np.ndarray
        Variance per frame, ``(rows, cols)``, float32; NaN at pixels never
        imaged, 0 where the secondary channel's mean is not positive.

    Warns
    -----
    RuntimeWarning
        If no pixel is measured in two frames ``lag_s`` apart; the variance is
        then 0.
    """
    n_f, n_r, n_c = sec_movie.shape
    good = np.ones(n_f, dtype=bool) if bad_frames is None else ~np.asarray(bad_frames, dtype=bool)
    lag = max(1, int(round(lag_s * align_hz)))
    pairs = np.flatnonzero(good[lag:] & good[:-lag]) if n_f > lag else np.empty(0, dtype=np.int64)
    blocks = pairs // max(1, int(round(0.25 * align_hz)))
    n_block = int(blocks[-1]) + 1 if pairs.size else 0
    mean, added = np.full((n_r, n_c), np.nan), np.full((n_r, n_c), np.nan)
    strips = [slice(r0, r0 + 64) for r0 in range(0, n_r, 64)]

    def half_squares(rows: slice, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the pixels' half squared differences (0 where missing) and what is measured.

        Returns
        -------
        tuple of np.ndarray
            Two arrays ``(pairs, rows, cols)``.
        """
        d = np.asarray(sec_movie[at + lag, rows], dtype=np.float32) - sec_movie[at, rows]
        fin = np.isfinite(d)
        return 0.5 * np.square(np.where(fin, d, 0.0), dtype=np.float32), fin

    # the squared differences of the whole field, by time block
    num, den = np.zeros(n_block), np.zeros(n_block)
    n_cmp = np.zeros(n_block, dtype=np.int64)
    for rows in strips:
        v = np.asarray(sec_movie[good, rows], dtype=np.float32)
        fin = np.isfinite(v)
        n = fin.sum(axis=0)
        total = np.where(fin, v, 0.0).sum(axis=0, dtype=np.float64)
        mean[rows] = np.where(n > 0, total / np.maximum(n, 1), np.nan)
        if act_movie is None:
            added[rows] = mean[rows]
        else:
            seen = np.isfinite(act_movie[good, rows])
            total = np.where(fin & seen, v, 0.0).sum(axis=0, dtype=np.float64)
            added[rows] = np.where(n > 0, total / np.maximum(seen.sum(axis=0), 1), np.nan)
        if pairs.size:
            level = np.maximum(np.nan_to_num(mean[rows]), 0.0)
            sq, fin = half_squares(rows, pairs)
            num += np.bincount(blocks, sq.sum(axis=(1, 2), dtype=np.float64), n_block)
            den += np.bincount(blocks, (fin * level).sum(axis=(1, 2)), n_block)
            n_cmp += np.bincount(blocks, fin.sum(axis=(1, 2)), n_block).astype(np.int64)
    ratios, counts = [], []
    if np.any(den > 0):
        # blocks joined until each holds 256 comparisons: with fewer, most blocks of a
        # dim movie hold no photon, and the others would stand out
        group, held = np.zeros(n_block, dtype=np.int64), 0
        for k in range(1, n_block):
            held += n_cmp[k - 1]
            group[k] = group[k - 1] + (held >= 256)
            held *= held < 256
        if n_cmp[group == group[-1]].sum() < 256:  # the rest joins the block before it
            group = np.minimum(group, max(0, group[-1] - 1))
        num, den, blocks = np.bincount(group, num), np.bincount(group, den), group[blocks]
        pooled = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        still = pairs[_quiet_bins(pooled[:, None])[blocks, 0]]
        for rows in strips:
            sq, fin = half_squares(rows, still)
            v = 0.5 * (np.asarray(sec_movie[still + lag, rows]) + sec_movie[still, rows])
            level = np.where(fin, v, 0.0).sum(axis=0, dtype=np.float64)
            use = level > 0
            ratios.append(sq.sum(axis=0, dtype=np.float64)[use] / level[use])
            counts.append(fin.sum(axis=0)[use])
    per_count = 0.0
    if sum(map(len, ratios)):
        # pixels measured less often than half the best one have uncertain ratios
        n = np.concatenate(counts)
        per_count = float(np.median(np.concatenate(ratios)[n >= 0.5 * n.max()]))
    elif np.any(mean > 0):
        warnings.warn(
            f"no pixel of the secondary channel is measured in two frames {lag} apart: "
            "its noise is not estimated",
            RuntimeWarning,
            stacklevel=2,
        )
    var = float(alpha_sec_to_act) ** 2 * per_count * np.maximum(added, 0.0)
    return var.astype(np.float32)


def deflate_sd_80hz(sd_clean: np.ndarray, added_var: np.ndarray) -> np.ndarray:
    """Take the pre-cleaning's added noise out of an 80 Hz ``/sd`` stack.

    Every pixel's SD is scaled by one factor, so that its variance, averaged
    over the frames, falls by ``added_var``. At most three quarters of the
    variance are taken out.

    Parameters
    ----------
    sd_clean : np.ndarray
        ``/sd`` of a network that read the cleaned movie, frames first.
    added_var : np.ndarray
        :func:`subtracted_noise_var_80hz`'s map, in the frames' axis order.

    Returns
    -------
    np.ndarray
        The activity channel's own noise SD (float32, same shape).
    """
    sd = np.asarray(sd_clean, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_var = np.nanmean(np.square(sd, dtype=np.float64), axis=0)
    return sd * _deflation(mean_var, added_var)


def _deflation(mean_var: np.ndarray, added_var: np.ndarray) -> np.ndarray:
    """Return the factor on the SD that lowers mean_var by added_var (0.5 to 1).

    Returns
    -------
    np.ndarray
        The factor per pixel (float32); 1 where either map is not usable.
    """
    var = np.asarray(added_var, dtype=np.float64)
    usable = np.isfinite(mean_var) & (mean_var > 0) & np.isfinite(var) & (var > 0)
    share = np.where(usable, var / np.where(usable, mean_var, 1.0), 0.0)
    return np.sqrt(np.clip(1.0 - share, 0.25, 1.0)).astype(np.float32)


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
