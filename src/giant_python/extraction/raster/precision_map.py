"""Seeding at the maxima of a precision map of the recorded events.

``peak_method="precision_map"`` (the default with the network baseline) seeds where the
recording's localized events pile up, each counted by how well it is localized:

1. The events are the recorded maxima that the recording-scope censor keeps
   (:mod:`~giant_python.extraction.raster.censor_recording`), from the censor's strength cut
   on, of the trials the plan combines, at their consensus centroids.
2. Each event is an isotropic Gaussian whose variance is its localization error,
   ``STRENGTH_LAW[0]**2 + (STRENGTH_LAW[1] / u)**2`` px² (at least ``VARIANCE_FLOOR``),
   counted only on the pixels that its own trial imaged. The sum, divided by each pixel's
   imaging time (the kept frames of the trials that imaged it), is the map: events per px²
   per minute on a grid of ``GRID_STEP`` px.
3. The seeds are the map's maxima whose prominence is at least ``PROMINENCE_SHARE`` of their
   height and whose height reaches ``threshold * (REFERENCE_TRIALS / trials) **
   TRIAL_EXPONENT`` (with the default threshold 1.1: 1.1 events / px² / min at 5 trials,
   0.59 at 40). Each moves ``MEAN_SHIFT_STEPS`` mean-shift steps toward its events; a seed on
   a pixel outside the combined activity image (one that a combined trial did not image, as
   for the Gaussian seeding) or in the soma is dropped, and so is one closer than
   ``MERGE_PX`` to a higher seed.

The threshold falls with the number of trials so that the seeds follow the evidence: a
fixed rate threshold keeps the seed count of short sessions but loses rare real sources as
sessions grow. Counting each event only where its trial imaged keeps the map's rate right at
the edge of the imaged area, where pixels imaged by a few trials would otherwise divide the
tails of other trials' events by a small imaging time.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import h_maxima

GRID_STEP = 0.25
"""Grid of the map, px (four cells per pixel and axis)."""
GRID = int(round(1 / GRID_STEP))
STRENGTH_LAW = (0.162, 4.83)
"""Localization error of an event of strength u: floor (px) and c (px times u), SD
``sqrt(floor**2 + (c / u)**2)``, measured on injected sources."""
VARIANCE_FLOOR = 0.25**2
"""Smallest event variance, px² (the grid's cell)."""
KERNEL_RADIUS_SD = 3.5
"""An event's Gaussian is drawn out to this many SDs."""
MAP_FLOOR = 0.05
"""Map value (events / px² / min) at or below which the map is background: a maximum's
prominence is measured down to it at most."""
PROMINENCE_SHARE = 0.03
"""Smallest prominence of a seed, as a share of its height. A source on the flank of a
brighter one 2-4 px away dips only a few percent below the saddle between them: at 0.1, such
shoulders (on 780125, clusters of over 100 events) got no seed."""
REFERENCE_TRIALS = 5
"""Number of trials at which the threshold is its stated value."""
TRIAL_EXPONENT = 0.3
"""How the threshold falls with the number of trials."""
MEAN_SHIFT_STEPS = 3
MEAN_SHIFT_RADIUS_PX = 3.0
MERGE_PX = 1.5
"""A seed closer than this to a higher one is dropped."""
DEFAULT_THRESHOLD = 1.1
"""Default threshold, events / px² / min at ``REFERENCE_TRIALS`` trials."""
_CHUNK = 4096  # events rendered at once


def event_variance(u: np.ndarray) -> np.ndarray:
    """Return the events' localization variances.

    Parameters
    ----------
    u : ndarray
        The events' strengths (robust SDs of the filtered movie).

    Returns
    -------
    ndarray
        Variance of each event's centroid, px², at least ``VARIANCE_FLOOR``.
    """
    floor, c = STRENGTH_LAW
    u = np.asarray(u, dtype=np.float64)
    return np.maximum(floor**2 + (c / u) ** 2, VARIANCE_FLOOR)


def threshold_at(threshold: float, n_trials: int) -> float:
    """Return the seed threshold of a session of ``n_trials`` trials.

    Parameters
    ----------
    threshold : float
        The threshold at ``REFERENCE_TRIALS`` trials, events / px² / min.
    n_trials : int
        Trials the plan combines.

    Returns
    -------
    float
        ``threshold * (REFERENCE_TRIALS / n_trials) ** TRIAL_EXPONENT``.

    Raises
    ------
    ValueError
        If ``n_trials`` is not positive.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    return float(threshold) * (REFERENCE_TRIALS / n_trials) ** TRIAL_EXPONENT


def _cell_centre(i: np.ndarray) -> np.ndarray:
    """Return the pixel coordinate of grid cells ``i`` (pixel centres at integers).

    Returns
    -------
    ndarray
        ``-0.5 + (i + 0.5) * GRID_STEP``.
    """
    return -0.5 + (np.asarray(i, dtype=np.float64) + 0.5) * GRID_STEP


def render_events(
    shape: tuple[int, int],
    pos: np.ndarray,
    var: np.ndarray,
    coverage: np.ndarray | None = None,
    trial: np.ndarray | None = None,
) -> np.ndarray:
    """Return the sum of the events' Gaussians on the map's grid.

    Parameters
    ----------
    shape : tuple of int
        (rows, cols) of the consensus frame.
    pos : ndarray of shape (n, 2)
        The events' (row, col), px, pixel centres at integers.
    var : ndarray of shape (n,)
        The events' variances, px².
    coverage : ndarray of bool, shape (trials, rows, cols), optional
        The pixels each trial imaged; with ``trial``, an event adds only on the pixels its
        own trial imaged.
    trial : ndarray of int, shape (n,), optional
        Each event's trial (an index into ``coverage``).

    Returns
    -------
    ndarray of shape (rows * GRID, cols * GRID)
        Density per px² at the grid cells' centres.
    """
    gh, gw = shape[0] * GRID, shape[1] * GRID
    out = np.zeros(gh * gw)
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    var = np.asarray(var, dtype=np.float64).ravel()
    ok = np.isfinite(pos).all(1) & np.isfinite(var) & (var > 0)
    if not ok.any():
        return out.reshape(gh, gw)
    rad_max = KERNEL_RADIUS_SD * np.sqrt(var[ok].max())
    width = int(np.ceil(2 * rad_max / GRID_STEP)) + 2
    steps = np.arange(width)
    for a in range(0, pos.shape[0], _CHUNK):
        sel = np.flatnonzero(ok[a : a + _CHUNK]) + a
        if sel.size == 0:
            continue
        r, c, v = pos[sel, 0], pos[sel, 1], var[sel]
        rad = KERNEL_RADIUS_SD * np.sqrt(v)
        i0 = np.maximum(np.trunc((r - rad + 0.5) / GRID_STEP).astype(np.int64), 0)
        i1 = np.minimum(np.trunc((r + rad + 0.5) / GRID_STEP).astype(np.int64) + 1, gh)
        j0 = np.maximum(np.trunc((c - rad + 0.5) / GRID_STEP).astype(np.int64), 0)
        j1 = np.minimum(np.trunc((c + rad + 0.5) / GRID_STEP).astype(np.int64) + 1, gw)
        ii = i0[:, None] + steps[None, :]  # (n, width)
        jj = j0[:, None] + steps[None, :]
        dy = _cell_centre(ii) - r[:, None]
        dx = _cell_centre(jj) - c[:, None]
        q = (dy[:, :, None] ** 2 + dx[:, None, :] ** 2) / v[:, None, None]
        keep = (ii < i1[:, None])[:, :, None] & (jj < j1[:, None])[:, None, :] & (q < 12.25)
        val = np.exp(-0.5 * q) / (2.0 * np.pi * v[:, None, None])
        if coverage is not None and trial is not None:
            tt = np.broadcast_to(np.asarray(trial)[sel][:, None, None], q.shape)
            pr = np.broadcast_to(np.minimum(ii, gh - 1)[:, :, None] // GRID, q.shape)
            pc = np.broadcast_to(np.minimum(jj, gw - 1)[:, None, :] // GRID, q.shape)
            keep &= coverage[tt, pr, pc]
        flat = (
            np.broadcast_to(ii[:, :, None], q.shape)[keep] * gw
            + np.broadcast_to(jj[:, None, :], q.shape)[keep]
        )
        out += np.bincount(flat, weights=val[keep], minlength=gh * gw)
    return out.reshape(gh, gw)


def precision_map(
    shape: tuple[int, int],
    pos: np.ndarray,
    u: np.ndarray,
    trial: np.ndarray,
    coverage: np.ndarray,
    minutes: np.ndarray,
    trials: np.ndarray,
) -> np.ndarray:
    """Return the precision map of the events (events / px² / min).

    Parameters
    ----------
    shape : tuple of int
        (rows, cols) of the consensus frame.
    pos : ndarray of shape (n, 2)
        The events' consensus centroids (row, col), px.
    u : ndarray of shape (n,)
        The events' strengths.
    trial : ndarray of int, shape (n,)
        Each event's trial.
    coverage : ndarray of bool, shape (all trials, rows, cols)
        The consensus pixels each trial imaged.
    minutes : ndarray of shape (all trials,)
        Each trial's imaging time (its kept frames), minutes.
    trials : ndarray of int
        The trials the map combines (``trial`` holds only these).

    Returns
    -------
    ndarray of shape (rows * GRID, cols * GRID)
        The events' Gaussians, each on the pixels its trial imaged, over each pixel's imaging
        time (0 where no trial imaged it).
    """
    num = render_events(shape, pos, event_variance(u), coverage, trial)
    expo = np.zeros(shape)
    for t in np.asarray(trials, dtype=np.int64).ravel():
        expo += coverage[t] * float(minutes[t])
    expo = np.repeat(np.repeat(expo, GRID, axis=0), GRID, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(expo > 0, num / expo, 0.0)


def map_maxima(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the map's maxima whose prominence is at least ``PROMINENCE_SHARE`` of their height.

    A maximum's prominence is its height minus the highest level at which it joins higher
    ground (8-connected), measured down to ``MAP_FLOOR`` at most. Prominence at least the
    share ``s`` of the height is a dynamic of at least ``-log(1 - s)`` in the log of the map,
    which the h-maxima transform finds.

    Parameters
    ----------
    L : ndarray
        The map.

    Returns
    -------
    rc : ndarray of shape (n, 2)
        The maxima's (row, col), px.
    height : ndarray of shape (n,)
        The map's value there.
    """
    if L.size == 0 or not (L > MAP_FLOOR).any():
        return np.zeros((0, 2)), np.zeros(0)
    log_l = np.log(np.maximum(L, MAP_FLOOR))
    tops = h_maxima(log_l, -np.log(1.0 - PROMINENCE_SHARE))
    labels, n = ndimage.label(tops, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0)
    cells = np.asarray(ndimage.maximum_position(L, labels, np.arange(1, n + 1)), np.float64)
    cells = cells.reshape(-1, 2)
    height = L[cells[:, 0].astype(np.int64), cells[:, 1].astype(np.int64)]
    keep = height > MAP_FLOOR
    return _cell_centre(cells[keep]), height[keep]


def mean_shift(
    rc: np.ndarray, pos: np.ndarray, var: np.ndarray, steps: int = MEAN_SHIFT_STEPS
) -> np.ndarray:
    """Move seeds up the precision map's gradient (fixed-point steps toward its mode).

    Parameters
    ----------
    rc : ndarray of shape (n, 2)
        The seeds, px.
    pos : ndarray of shape (m, 2)
        The events, px.
    var : ndarray of shape (m,)
        The events' variances, px².
    steps : int
        Mean-shift steps; each moves every seed to the mean of the events within
        ``MEAN_SHIFT_RADIUS_PX``, each weighted by its Gaussian's density at the seed times
        its precision (1 / variance), the weights whose mean is the map's gradient fixed
        point: a seed stays on its own maximum beside a stronger but broader one.

    Returns
    -------
    ndarray of shape (n, 2)
        The moved seeds.
    """
    out = np.array(rc, dtype=np.float64).reshape(-1, 2)
    if out.shape[0] == 0 or len(pos) == 0:
        return out
    tree = cKDTree(pos)
    for _ in range(steps):
        for s, idx in enumerate(tree.query_ball_point(out, MEAN_SHIFT_RADIUS_PX)):
            if not idx:
                continue
            idx = np.asarray(idx)
            d2 = ((out[s] - pos[idx]) ** 2).sum(1)
            w = np.exp(-0.5 * d2 / var[idx]) / var[idx] ** 2
            if w.sum() > 0:
                out[s] = (w[:, None] * pos[idx]).sum(0) / w.sum()
    return out


def place_ok(rc: np.ndarray, act_im: np.ndarray, soma: np.ndarray | None) -> np.ndarray:
    """Return which seeds lie on an imaged pixel outside the soma.

    Parameters
    ----------
    rc : ndarray of shape (n, 2)
        The seeds, px.
    act_im : ndarray
        The combined activity image (NaN where a combined trial did not image the pixel).
    soma : ndarray of bool, optional
        Pixels where no source is seeded.

    Returns
    -------
    ndarray of bool, shape (n,)
        True for a seed whose nearest pixel is in the image, imaged by every combined trial
        (as the Gaussian seeding requires) and outside the soma.
    """
    rr = np.floor(np.asarray(rc)[:, 0] + 0.5).astype(np.int64)
    cc = np.floor(np.asarray(rc)[:, 1] + 0.5).astype(np.int64)
    h, w = act_im.shape
    ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    ok[ok] &= np.isfinite(act_im[rr[ok], cc[ok]])
    if soma is not None:
        ok[ok] &= ~np.asarray(soma, bool)[rr[ok], cc[ok]]
    return ok


def merge_seeds(rc: np.ndarray, height: np.ndarray, merge_px: float = MERGE_PX) -> np.ndarray:
    """Return the seeds that are not closer than ``merge_px`` to a higher one.

    Parameters
    ----------
    rc : ndarray of shape (n, 2)
        The seeds, px.
    height : ndarray of shape (n,)
        Their heights.
    merge_px : float
        Smallest distance between seeds, px.

    Returns
    -------
    ndarray of int
        Indices of the kept seeds, highest first.
    """
    order = np.argsort(-np.asarray(height), kind="stable")
    keep: list[int] = []
    for k in order:
        if keep and np.min(np.hypot(*(rc[keep] - rc[k]).T)) < merge_px:
            continue
        keep.append(int(k))
    return np.asarray(keep, dtype=np.int64)


def recorded_events(table: dict, valid: np.ndarray, cut: float) -> dict:
    """Return the events of the map: the censor's kept maxima of the combined trials.

    Parameters
    ----------
    table : dict
        The recording-scope censor's decisions on the path
        (:func:`~giant_python.extraction.raster.censor_recording.decide_path`'s table).
    valid : ndarray of int
        The trials the plan combines.
    cut : float
        The censor's strength cut (a record made with a lower cut gives the same events).

    Returns
    -------
    dict
        ``pos`` (n, 2), ``u`` and ``trial`` of the kept maxima with a consensus centroid.
    """
    n = len(table.get("u", ()))
    if n == 0:
        return {"pos": np.zeros((0, 2)), "u": np.zeros(0), "trial": np.zeros(0, np.int64)}
    pos = np.column_stack([table["cons_row"], table["cons_col"]]).astype(np.float64)
    u = np.asarray(table["u"], dtype=np.float64)
    trial = np.asarray(table["trial"], dtype=np.int64)
    use = np.isin(trial, np.asarray(valid, dtype=np.int64).ravel())
    use &= (np.asarray(table["censored"]) == 0) & np.isfinite(pos).all(1) & (u >= cut)
    return {"pos": pos[use], "u": u[use], "trial": trial[use]}


def precision_map_seeds(
    table: dict,
    cut: float,
    act_aligned: np.ndarray,
    valid: np.ndarray,
    discard: list,
    frame_hz: float,
    act_im: np.ndarray,
    soma: np.ndarray | None,
    threshold: float = DEFAULT_THRESHOLD,
    info: dict | None = None,
) -> np.ndarray:
    """Return the seeds of a path from the precision map of its recorded events.

    Parameters
    ----------
    table : dict
        The recording-scope censor's decisions on the path.
    cut : float
        The censor's strength cut.
    act_aligned : ndarray of shape (trials, rows, cols)
        Each trial's activity image in the consensus frame (NaN where it did not image).
    valid : ndarray of int
        The trials the plan combines.
    discard : list of (ndarray of bool or None)
        Each trial's discarded frames.
    frame_hz : float
        Frame rate of the registered movies.
    act_im : ndarray
        The combined activity image (NaN where not imaged).
    soma : ndarray of bool, optional
        Pixels where no source is seeded.
    threshold : float
        The map threshold at ``REFERENCE_TRIALS`` trials, events / px² / min.
    info : dict, optional
        Receives the seeding's numbers: ``events``, ``threshold`` (at this session's
        number of trials), ``maxima`` (prominent maxima above it) and ``seeds``.

    Returns
    -------
    ndarray of shape (n, 4)
        [height, row, col, NaN] (zero-based), highest first; the height is the map's value,
        events / px² / min.

    Raises
    ------
    ValueError
        If a combined trial's discarded frames are unknown.
    """
    valid = np.asarray(valid, dtype=np.int64).ravel()
    shape = act_im.shape
    if valid.size == 0:
        return np.zeros((0, 4))
    minutes = np.zeros(act_aligned.shape[0])
    for t in valid:
        if discard[t] is None:
            raise ValueError(
                f"trial {t + 1}: the precision map needs each combined trial's discarded frames"
            )
        minutes[t] = np.count_nonzero(~np.asarray(discard[t], bool)) / float(frame_hz) / 60.0
    coverage = np.isfinite(act_aligned)
    ev = recorded_events(table, valid, cut)
    L = precision_map(shape, ev["pos"], ev["u"], ev["trial"], coverage, minutes, valid)
    thr = threshold_at(threshold, valid.size)
    rc, height = map_maxima(L)
    above = height >= thr
    rc, height = rc[above], height[above]
    rc = mean_shift(rc, ev["pos"], event_variance(ev["u"]))
    ok = place_ok(rc, act_im, soma)
    rc, height = rc[ok], height[ok]
    keep = merge_seeds(rc, height)
    seeds = np.column_stack([height[keep], rc[keep], np.full(keep.size, np.nan)])
    if info is not None:
        info.update(
            events=int(ev["u"].size),
            threshold=thr,
            maxima=int(above.sum()),
            seeds=int(keep.size),
        )
    return seeds.reshape(-1, 4)
