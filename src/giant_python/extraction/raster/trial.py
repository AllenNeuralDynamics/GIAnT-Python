"""Load and localize one registered SLAP2 trial as SiLo does.

Port of GIAnT-MATLAB's loadAndProcessTrialAsync.m: the registered 80 Hz
movie (``*_REGISTERED_DOWNSAMPLED-80Hz.h5`` or .tif, channels
interleaved by frame) and its ``*_ALIGNMENTDATA.h5`` give the activity
channel, NaN at the frames discarded for motion (from recNegErr) and at
the first discardInitial_s, the variance factor slap2.varFacDS and
the trial's mean image; :func:`localize_trial` then runs
:func:`~giant_python.extraction.raster.localization.localize_sources`, with
the F0 network's <trial>_BASELINE-80Hz.h5 when a baseline folder is
given (GIAnT-MATLAB branch localization-network-baseline).

Arrays are (frames, rows, cols) in MATLAB's row and column orientation
(the TIFF pages are transposed, as MATLAB's reader returns them).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np

from .localization import (
    RasterLocalization,
    RasterLocalizationParams,
    check_inputs,
    localize_sources,
    matlab_prctile,
)


def _medfilt1_zeropad(x: np.ndarray, n: int) -> np.ndarray:
    """MATLAB medfilt1(x, n): zero padding.

    For even n, the median of x(k - n/2 : k + n/2 - 1).

    Returns
    -------
    np.ndarray
        Running median of x over a window of n samples, same length as x.
    """
    lo = n // 2 if n % 2 == 0 else (n - 1) // 2
    hi = n - 1 - lo
    xp = np.concatenate([np.zeros(lo), x, np.zeros(hi)])
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, n), axis=1)


def _dilate(b: np.ndarray, w: int) -> np.ndarray:
    """1-D binary dilation with a window of w (outside counts as false).

    Returns
    -------
    np.ndarray
        Boolean array, same length as b, true where any sample in the window is true.
    """
    h = w // 2
    p = np.concatenate([np.zeros(h, bool), b, np.zeros(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).any(1)


def _erode(b: np.ndarray, w: int) -> np.ndarray:
    """1-D binary erosion with a window of w (outside counts as true).

    Returns
    -------
    np.ndarray
        Boolean array, same length as b, true where every sample in the window is true.
    """
    h = w // 2
    p = np.concatenate([np.ones(h, bool), b, np.ones(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).all(1)


def discard_frames(
    rec_neg_err: np.ndarray,
    align_hz: float,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> np.ndarray:
    """SiLo's motion discards from the alignment's recNegErr.

    recNegErr minus its 4 s median, normalized by the larger of its 5th
    percentile's magnitude and 0.005, above motion_thresh (dilated by
    about 50 ms, kept where above half the threshold, then closed); plus the
    first discard_initial_s.

    Returns
    -------
    np.ndarray
        Boolean array with one entry per frame, true for discarded frames.
    """
    rne = np.asarray(rec_neg_err, dtype=np.float64).ravel()
    tmp = rne - _medfilt1_zeropad(rne, int(math.floor(4 * align_hz + 0.5)))
    tmp = -tmp / min(-0.005, matlab_prctile(tmp, 5))
    window = 2 * math.ceil(0.025 * align_hz) + 1
    over = _dilate(tmp > motion_thresh, window) & (tmp > motion_thresh / 2)
    d = _erode(_dilate(over, window), window)
    d[: math.ceil(discard_initial_s * align_hz)] = True
    return d


@dataclass
class RegisteredTrial:
    """One trial prepared for localization.

    Attributes
    ----------
    movie : ndarray of shape (frames, rows, cols)
        The activity channel, NaN at discarded frames.
    var_factor : ndarray of the same shape, or None
        slap2.varFacDS (None for raster imaging).
    mean_im : ndarray of shape (rows, cols, channels)
        Mean over all frames, NaN where more than nan_thresh is missing.
    discard : ndarray of bool
        Discarded frames.
    align_hz : float
        Frame rate of the registered movie.
    half_ims : ndarray of shape (2, rows, cols, channels), or None
        Mean images of two independent halves of the frames (MATLAB's
        halfIMs, for the patchwise across-trial alignment); only when
        asked for.
    """

    movie: np.ndarray
    var_factor: np.ndarray | None
    mean_im: np.ndarray
    discard: np.ndarray
    align_hz: float
    half_ims: np.ndarray | None = None


def trial_halves(n_frames: int, block_len: int) -> np.ndarray:
    """Split a trial's frames into two halves of equal size.

    Port of trialHalves.m: alternating blocks of block_len frames
    (neighbouring frames share noise); the larger half's last frames move to
    the other half until the two are equal to a frame.

    Returns
    -------
    ndarray of int, shape (n_frames,)
        0 or 1 for each frame (MATLAB's 1 and 2).
    """
    half = (np.arange(n_frames) // max(1, int(block_len))) % 2
    n_first = int((half == 0).sum())
    n_move = abs(2 * n_first - n_frames) // 2
    if n_move > 0:
        big = int(2 * n_first < n_frames)
        half[np.flatnonzero(half == big)[-n_move:]] = 1 - big
    return half


def half_mean_images(stack: np.ndarray, half: np.ndarray, nan_thresh: float) -> np.ndarray:
    """Mean images of the two halves of a trial (MATLAB's halfIMs).

    Parameters
    ----------
    stack : ndarray of shape (frames, channels, rows, cols)
        The registered movie, all frames.
    half : ndarray of int, shape (frames,)
        0 or 1 for each frame (:func:`trial_halves`).
    nan_thresh : float
        A pixel missing in more than this fraction of a half's frames
        (averaged over channels) is NaN in that half.

    Returns
    -------
    ndarray of float32, shape (2, rows, cols, channels)
    """
    n_ch, rows, cols = stack.shape[1:]
    total = np.zeros((2, n_ch, rows, cols))
    count = np.zeros((2, n_ch, rows, cols))
    block = 256  # frames at a time: a half's frames are not copied at once
    for a in range(0, stack.shape[0], block):
        chunk = stack[a : a + block]
        for h in (0, 1):
            x = chunk[half[a : a + block] == h]
            ok = ~np.isnan(x)
            total[h] += np.where(ok, x, 0.0).sum(axis=0, dtype=np.float64)
            count[h] += ok.sum(axis=0)
    out = np.empty((2, rows, cols, n_ch), np.float32)
    for h in (0, 1):
        with np.errstate(invalid="ignore", divide="ignore"):
            m = total[h] / count[h]
            seen = count[h].mean(axis=0) / np.float64((half == h).sum())
            missing = 1 - seen > nan_thresh
        m[:, missing] = np.nan
        out[h] = m.transpose(1, 2, 0)
    return out


def _channel_means(stack: np.ndarray, nan_thresh: float) -> tuple:
    """Compute the mean image of each channel (NaN ignored) and the pixels missing.

    The pixels missing are those missing in more than nan_thresh of the
    frames, averaged over channels.

    np.nanmean(stack, axis=0) and np.isnan(stack).mean(axis=(0, 1))
    one channel at a time: the same values (the frames are summed in the
    same order per pixel; the missing samples are counted exactly), with a
    copy of one channel at a time instead of all of them.

    Parameters
    ----------
    stack : ndarray of shape (frames, channels, rows, cols)

    Returns
    -------
    mean_im : ndarray of shape (rows, cols, channels)
    missing : ndarray of bool, shape (rows, cols)
    """
    n_frames, n_ch, rows, cols = stack.shape
    means = np.empty((rows, cols, n_ch), dtype=stack.dtype)
    gaps = np.zeros((rows, cols), dtype=np.int64)
    for ch in range(n_ch):
        plane = stack[:, ch]
        with np.errstate(invalid="ignore"):
            means[:, :, ch] = np.nanmean(plane, axis=0)
        gaps += np.isnan(plane).sum(axis=0)
    total = np.float64(n_frames * n_ch)
    with np.errstate(invalid="ignore", divide="ignore"):
        missing = gaps / total > nan_thresh
    return means, missing


def _check_channels(num_channels: int, activity_channel: int) -> None:
    """Reject channel arguments that would deinterleave or select wrongly.

    Raises
    ------
    ValueError
        If a channel argument is not an integer, num_channels is below 1, or
        activity_channel is not within the num_channels channels (1-based).
    """
    for name, v in (
        ("num_channels", num_channels),
        ("activity_channel", activity_channel),
    ):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, not {v!r}")
    if num_channels < 1:
        raise ValueError(f"num_channels must be at least 1, not {num_channels}")
    if not 1 <= activity_channel <= num_channels:
        raise ValueError(
            f"activity_channel {activity_channel} is not one of the "
            f"{num_channels} channels (1-based)"
        )


def _read_tiff_pages(path: str | Path) -> np.ndarray:
    """All pages of a registered TIFF as one (pages, rows, cols) array.

    MATLAB's Fast_BigTiff_Write gives one series of all pages, but
    GIAnT-Python's registration writes one page per TiffWriter.write, a
    series each; tifffile.imread would return only the first.

    Returns
    -------
    np.ndarray
        All pages stacked as (pages, rows, cols).
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        if len(tf.series) == 1 and len(tf.series[0].shape) == 3:
            return tf.series[0].asarray()
        pages = tf.pages
        first = pages[0].asarray()
        out = np.empty((len(pages),) + first.shape, first.dtype)
        out[0] = first
        for k in range(1, len(pages)):
            out[k] = pages[k].asarray()
        return out


def load_registered_trial(
    moco_dir: str | Path,
    fn: str,
    num_channels: int,
    activity_channel: int = 1,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
    nan_thresh: float = 0.33,
    half_ims: bool = False,
) -> RegisteredTrial:
    """Read a registered trial as loadAndProcessTrialAsync does.

    Parameters
    ----------
    moco_dir : str or Path
        GIAnT's motion-correction folder.
    fn : str
        The registered movie's file name (..._REGISTERED_DOWNSAMPLED-80Hz
        .tif or .h5).
    num_channels : int
        Channels interleaved in the movie.
    activity_channel : int
        1-based channel of the activity signal (activityChannel).
    motion_thresh, discard_initial_s, nan_thresh : float
        SiLo's motionThresh, discardInitial_s and nanThresh.
    half_ims : bool
        Also return the mean images of two halves of the frames
        (alternating 0.5 s blocks), which the patchwise across-trial
        alignment weights its patches with.

    Returns
    -------
    RegisteredTrial

    Warns
    -----
    UserWarning
        If the page count is not a multiple of num_channels (the pages
        after the last full frame are left out).
    """
    _check_channels(num_channels, activity_channel)
    moco_dir = Path(moco_dir)
    path = moco_dir / fn
    if path.suffix == ".h5":
        with h5py.File(path, "r") as f:
            name = next(iter(f.keys()))
            raw = f[name][()]  # (pages, cols, rows): MATLAB's rows x cols x pages
    else:
        raw = _read_tiff_pages(path)  # (pages, MATLAB col, MATLAB row)
    raw = np.asarray(raw, dtype=np.float32).transpose(0, 2, 1)
    n_frames = raw.shape[0] // num_channels
    if raw.shape[0] != n_frames * num_channels:
        warnings.warn(
            f"{fn}: {raw.shape[0]} pages are not a multiple of "
            f"{num_channels} channels; the last "
            f"{raw.shape[0] - n_frames * num_channels} are left out"
        )
    stack = raw[: n_frames * num_channels].reshape(
        n_frames, num_channels, raw.shape[1], raw.shape[2]
    )
    mean_im, missing = _channel_means(stack, nan_thresh)
    mean_im[missing] = np.nan
    stem = fn[: fn.index("_REGISTERED")]
    halves = None
    if half_ims:
        with h5py.File(moco_dir / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
            hz = float(np.asarray(f["alignHz"]).ravel()[0])
        halves = half_mean_images(
            stack,
            trial_halves(n_frames, int(math.floor(0.5 * hz + 0.5))),
            nan_thresh,
        )
    movie = np.ascontiguousarray(stack[:, activity_channel - 1])
    del stack, raw

    with h5py.File(moco_dir / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
        align_hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
        vf = None
        if "slap2" in f and "varFacDS" in f["slap2"]:
            # HDF5 holds MATLAB's rows x cols x frames as (frames, cols, rows)
            vf = np.asarray(f["slap2/varFacDS"][()], np.float32)
            vf = np.ascontiguousarray(vf.transpose(0, 2, 1))
    discard = discard_frames(rne[:n_frames], align_hz, motion_thresh, discard_initial_s)
    movie[discard] = np.nan
    return RegisteredTrial(movie, vf, mean_im, discard, align_hz, halves)


def localize_trial(
    moco_dir: str | Path,
    fn: str,
    num_channels: int,
    params: RasterLocalizationParams | None = None,
    baseline_dir: str | Path | None = None,
    activity_channel: int = 1,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
    half_ims: bool = False,
    find_peaks: bool = True,
) -> tuple[RasterLocalization, RegisteredTrial]:
    """Load one registered trial and localize it (SiLo's per-trial step).

    With baseline_dir, <trial>_BASELINE-80Hz.h5 (slap2-f0
    predict-registered) replaces the moving median. As in MATLAB, a failed
    localization is retried with the first and last rows and columns set to
    NaN (invalid inputs, such as a wrong baseline size, are not retried).
    With half_ims the trial also carries the mean images of two halves
    of its frames (MATLAB's hIM, for the patchwise alignment). Without
    find_peaks the per-trial Gaussian peak fit is left out
    (localization.peaks is None); :func:`~giant_python.extraction.
    raster.peaks.get_act_im_peaks` on localization.summary gives them
    later.

    Against MATLAB's loadAndProcessTrialAsync: mIM is
    trial.mean_im, aIM is localization.act_im, peaks is
    localization.peaks ([amplitude, row, col, sigma], zero-based),
    discardFrames is trial.discard and hIM is
    trial.half_ims. The alignment data (aData) is not returned;
    extraction reads what it needs from the file.

    Returns
    -------
    localization : RasterLocalization
        The trial's localization result.
    trial : RegisteredTrial
        The loaded registered trial.
    """
    p = params or RasterLocalizationParams()
    trial = load_registered_trial(
        moco_dir,
        fn,
        num_channels,
        activity_channel,
        motion_thresh,
        discard_initial_s,
        p.nan_thresh,
        half_ims,
    )
    p = replace(p, align_hz=trial.align_hz)
    baseline = None
    if baseline_dir:
        stem = fn[: fn.index("_REGISTERED")]
        with h5py.File(Path(baseline_dir) / f"{stem}_BASELINE-80Hz.h5") as f:
            # (frame, MATLAB col, MATLAB row) as written by slap2-f0
            baseline = np.ascontiguousarray(
                np.asarray(f["baseline"][()], np.float32).transpose(0, 2, 1)
            )
    check_inputs(trial.movie.shape, p, baseline, trial.var_factor)
    try:
        loc = localize_sources(trial.movie, trial.var_factor, p, baseline, find_peaks=find_peaks)
    except Exception:  # MATLAB's catch: retry without the outer pixels
        movie = trial.movie.copy()
        movie[:, [0, -1], :] = np.nan
        movie[:, :, [0, -1]] = np.nan
        loc = localize_sources(movie, trial.var_factor, p, baseline, find_peaks=find_peaks)
    return loc, trial
