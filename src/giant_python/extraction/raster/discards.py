"""Motion discards from the loss of in-focus structure (focal shifts).

A frame is discarded when it has lost at least :attr:`FocusRule.loss_thresh`
(10%) of the in-focus structure of its 10 s template, and that loss is
:attr:`FocusRule.z_thresh` (4) robust SDs above the trial's noise. The loss
(:mod:`giant_python.registration.focus`) is measured per frame and channel;
each channel's series has its 4 s running median (truncated at the trial's
ends) subtracted, the channels of a path are averaged with inverse-variance
weights, and so are the trial's paths (DMDs), which image at the same times
and share the brain's motion. Neighbouring frames whose loss exceeds half
the threshold join a discarded frame (within about 25 ms), and gaps of up
to about 50 ms between discarded frames are closed, as in recNegErr's rule
(:func:`giant_python.extraction.raster.trial.discard_frames`).

The rule ignores frame-wide changes of brightness, which recNegErr's
mostly responds to, and finds focal shifts that recNegErr misses
(pr_descriptions/GIAnT_motion-censoring-evaluation_2026-12.md: on injected
focal shifts that dim the in-focus structure by 10%, 96-100% of the frames
against 1-2% at the same share of discarded frames; on the GFP control
with injected focal shifts, 9 false sources against recNegErr's 44).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...registration.focus import trial_path_focus
from .trial import _dilate, _erode, discard_frames

SD_FLOOR = 1e-6
"""Least noise SD of a loss series: a series without noise (MAD of its
differences 0) is judged against this instead of being left out."""


@dataclass(frozen=True)
class FocusRule:
    """Thresholds of the focal-shift discards.

    Attributes
    ----------
    loss_thresh : float
        Least share of the in-focus structure a discarded frame has lost
        (0.1: 10%).
    z_thresh : float
        Least loss, in robust SDs of the trial's pooled series, of a frame
        that starts a discarded run.
    """

    loss_thresh: float = 0.1
    z_thresh: float = 4.0


def robust_diff_sd(x: np.ndarray) -> float:
    """Noise SD of a series from its successive differences (MAD-based).

    Insensitive to slow trends and to brief excursions.

    Returns
    -------
    float
        1.4826 MAD(diff(x)) / sqrt(2) over the finite samples; NaN with
        fewer than three.
    """
    x = np.asarray(x, np.float64)
    d = np.diff(x[np.isfinite(x)])
    if d.size < 2:
        return math.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def nan_medfilt_truncate(x: np.ndarray, n: int) -> np.ndarray:
    """Return the running median over n samples, ignoring NaN, truncated at the ends.

    The window is that of MATLAB's medfilt1(x, n, 'truncate') (for even
    n, x(k - n/2 : k + n/2 - 1)); NaN samples are left out of it, and a
    window without finite samples gives NaN.

    Returns
    -------
    np.ndarray
        The running median, as long as x.
    """
    x = np.asarray(x, np.float64)
    size = x.size
    lo = n // 2 if n % 2 == 0 else (n - 1) // 2
    hi = n - 1 - lo
    padded = np.concatenate([np.full(lo, np.nan), x, np.full(hi, np.nan)])
    if size == 0:
        return x.copy()
    windows = np.lib.stride_tricks.sliding_window_view(padded, n)
    out = np.full(size, np.nan)
    any_ok = np.isfinite(windows).any(axis=1)
    if any_ok.any():
        out[any_ok] = np.nanmedian(windows[any_ok], axis=1)
    return out


def _pool(series: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Inverse-variance average of series of equal length (NaN left out).

    A series without a noise estimate (fewer than three finite samples) is
    left out; one whose estimate is 0 counts with :data:`SD_FLOOR`.

    Returns
    -------
    pooled : np.ndarray
        The average (NaN where no series is finite).
    sd : float
        :func:`robust_diff_sd` of the average.
    """
    num = np.zeros(series[0].size)
    den = np.zeros(series[0].size)
    for s in series:
        sd = robust_diff_sd(s)
        if not np.isfinite(sd):
            continue
        sd = max(sd, SD_FLOOR)
        ok = np.isfinite(s)
        num[ok] += s[ok] / sd**2
        den[ok] += 1.0 / sd**2
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = np.where(den > 0, num / den, np.nan)
    return pooled, robust_diff_sd(pooled)


def path_series(loss: np.ndarray, align_hz: float) -> np.ndarray:
    """Detrend each channel's loss by its 4 s running median and pool the channels.

    Returns
    -------
    np.ndarray
        The path's pooled, detrended loss per frame.
    """
    loss = np.asarray(loss, np.float64)
    if loss.ndim == 1:
        loss = loss[:, None]
    n = math.floor(4 * align_hz + 0.5)
    det = [loss[:, c] - nan_medfilt_truncate(loss[:, c], n) for c in range(loss.shape[1])]
    return _pool(det)[0]


def focus_discards(
    losses: Sequence[np.ndarray | None],
    align_hz: float,
    rule: FocusRule | None = None,
    discard_initial_s: float = 0.0,
) -> list[np.ndarray | None]:
    """Return the discards of each path of a trial from their loss of fine structure.

    Parameters
    ----------
    losses : sequence of np.ndarray or None
        Each path's (frames, channels) loss (None for a path without one).
    align_hz : float
        Frame rate.
    rule : FocusRule, optional
        Thresholds (default :class:`FocusRule`).
    discard_initial_s : float
        Seconds at the start that are discarded.

    Returns
    -------
    list of np.ndarray or None
        Per path, True at its discarded frames (None where losses is).
        The paths' series are pooled over the frames they share, and judged
        against the pooled series' noise; a path's frames beyond the
        shortest are judged on its own series and its noise.
    """
    rule = rule or FocusRule()
    own = [None if x is None else path_series(x, align_hz) for x in losses]
    present = [s for s in own if s is not None]
    out: list[np.ndarray | None] = []
    if not present:
        return [None] * len(losses)
    n = min(s.size for s in present)
    both = _pool([s[:n] for s in present])[0] if len(present) > 1 else present[0][:n]
    z_both = both / max(robust_diff_sd(both), SD_FLOOR)
    window = 2 * math.ceil(0.025 * align_hz) + 1
    for s in own:
        if s is None:
            out.append(None)
            continue
        # shared frames by the shared series' noise, a longer path's own
        # frames by its own
        series = np.concatenate([both, s[n:]])
        z = np.concatenate([z_both, s[n:] / max(robust_diff_sd(s), SD_FLOOR)])
        with np.errstate(invalid="ignore"):
            seeds = (series > rule.loss_thresh) & (z > rule.z_thresh)
            over = _dilate(seeds, window) & (series > rule.loss_thresh / 2)
        d = _erode(_dilate(over, window), window)
        d[: math.ceil(discard_initial_s * align_hz)] = True
        out.append(d)
    return out


_PATH = re.compile(r"(.*DMD)(\d+)")


def trial_paths(moco_dir: str | Path, stem: str) -> tuple[list[str], int]:
    """Return the stems of a trial's paths in moco_dir and the index of stem.

    E1T5DMD2 gives every E1T5DMD<n> with an alignment file, in order of n;
    a stem without DMD<n> stands alone.

    Returns
    -------
    stems : list of str
        The trial's trial-path stems.
    index : int
        Position of stem among them.
    """
    m = _PATH.fullmatch(stem)
    if m is None:
        return [stem], 0
    found = []
    for p in Path(moco_dir).glob(f"{m.group(1)}*_ALIGNMENTDATA.h5"):
        other = p.name[: -len("_ALIGNMENTDATA.h5")]
        mo = _PATH.fullmatch(other)
        if mo is not None and mo.group(1) == m.group(1):
            found.append((int(mo.group(2)), other))
    stems = [s for _, s in sorted(found)]
    if stem not in stems:
        stems.append(stem)
    return stems, stems.index(stem)


def trial_focus_discards(
    moco_dir: str | Path,
    stem: str,
    n_frames: int,
    rule: FocusRule | None = None,
    discard_initial_s: float = 0.0,
) -> np.ndarray:
    """Return a trial-path's focal-shift discards, its trial's paths pooled.

    Returns
    -------
    np.ndarray
        Boolean, n_frames long, True at the discarded frames.

    Raises
    ------
    FileNotFoundError
        If the trial-path has neither saved statistics nor a movie.
    """
    stems, me = trial_paths(moco_dir, stem)
    got = [trial_path_focus(moco_dir, s) for s in stems]
    if got[me] is None:
        raise FileNotFoundError(f"{stem}: no loss of fine structure and no registered movie")
    hz = got[me][1]
    losses = [g[0] if g is not None and g[1] == hz else None for g in got]
    d = focus_discards(losses, hz, rule, discard_initial_s)[me]
    out = np.zeros(int(n_frames), bool)
    m = min(out.size, d.size)
    out[:m] = d[:m]
    out[: math.ceil(discard_initial_s * hz)] = True
    return out


def motion_discards(
    moco_dir: str | Path,
    stem: str,
    n_frames: int,
    align_hz: float,
    rec_neg_err: np.ndarray,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
    focus: FocusRule | None = None,
) -> np.ndarray:
    """Return a trial-path's motion discards by the run's rule.

    With focus, the focal-shift rule (:func:`trial_focus_discards`);
    without, recNegErr's (:func:`~giant_python.extraction.raster.trial.discard_frames`).

    Returns
    -------
    np.ndarray
        Boolean, n_frames long, True at the discarded frames.
    """
    if focus is None:
        rne = np.asarray(rec_neg_err, np.float64).ravel()[: int(n_frames)]
        return discard_frames(rne, align_hz, motion_thresh, discard_initial_s)
    return trial_focus_discards(moco_dir, stem, n_frames, focus, discard_initial_s)


def recorded_settings(param: Callable[[str, object], object]) -> dict:
    """Return the motion discards' rule that a SILo run recorded in its params.

    Parameters
    ----------
    param : callable
        param(name, default) reads the run's params by their MATLAB
        names (as SiloRun.param).

    Returns
    -------
    dict
        motion_discards ('recnegerr' when the run recorded none, as runs
        before December 2026 and MATLAB's), focus_loss_thresh and
        focus_z_thresh.
    """
    return {
        "motion_discards": str(param("motionDiscards", "recnegerr") or "recnegerr"),
        "focus_loss_thresh": float(param("focusLossThresh", FocusRule.loss_thresh)),
        "focus_z_thresh": float(param("focusZThresh", FocusRule.z_thresh)),
    }


def settings_rule(settings: dict) -> FocusRule | None:
    """Return the focal-shift rule of :func:`recorded_settings`, or None for recNegErr's.

    Returns
    -------
    FocusRule or None
        The thresholds when settings['motion_discards'] is 'focus'.
    """
    if settings.get("motion_discards", "recnegerr") != "focus":
        return None
    return FocusRule(float(settings["focus_loss_thresh"]), float(settings["focus_z_thresh"]))
