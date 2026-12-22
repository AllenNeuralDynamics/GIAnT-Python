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
4. Shoulders, the other maxima above the threshold (on the flank of a brighter seed, their drop
   to the saddle is less than ``PROMINENCE_SHARE`` of their height), are tested by their events,
   highest first: the events within ``SHOULDER_RADIUS_PX`` of the shoulder or of the seeds
   within ``SHOULDER_NEIGHBOUR_PX`` of it are fitted by EM with those seeds and a uniform
   background, and again with a source at the shoulder as well. Each source is an isotropic
   Gaussian of its own spread, which each event's localization variance widens. The shoulder
   is a seed when the log-likelihood gains at least ``SHOULDER_GAIN`` and its source takes at
   least ``SHOULDER_MIN_EVENTS`` events. Because each event must be explained by some source,
   a bright source explains away its own events, where the map's sum lets its tail hide a
   neighbour.

With ``seed_min_own_rate`` a maximum counts in steps 3 and 4 when it has at least that many
events / px² / min beyond its surroundings (:func:`own_rate`), not when its height reaches the
threshold. A shoulder must still pass its test as well, and everything else stays.

The threshold falls with the number of trials so that the seeds follow the evidence: a
fixed rate threshold keeps the seed count of short sessions but loses rare real sources as
sessions grow. Counting each event only where its trial imaged keeps the map's rate right at
the edge of the imaged area, where pixels imaged by a few trials would otherwise divide the
tails of other trials' events by a small imaging time.

``TRIAL_EXPONENT``, ``SHOULDER_GAIN``, ``MERGE_PX`` and ``PROMINENCE_SHARE`` are the defaults of
the plan's ``seed_trial_exponent``, ``seed_shoulder_gain``, ``seed_map_merge_px`` and
``seed_prominence_share`` (SiloParams), which :func:`precision_map_seeds` takes, so that their
effect on false and split sources can be tested.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import h_maxima, local_maxima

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
PROMINENCE_SHARE = 0.1
"""Smallest prominence of a seed without a likelihood test, as a share of its height (default of
``seed_prominence_share``). Maxima with less (shoulders) are tested by their events
(``SHOULDER_GAIN``). A source wider than the events' localization error (a larger release region)
gives a lumpy map whose lumps clear a small share; a larger share sends them to the test, whose
null model has a source up to ``SHOULDER_SPREAD_MAX_PX`` wide."""
SHOULDER_GAIN = 40.0
"""Log-likelihood gain of the events at which a shoulder is a seed (default of
``seed_shoulder_gain``). The maximum of a source on
the flank of a brighter one 2-4 px away stands only a few percent of its height above the
saddle between them; on 780125 (40 trials) three such clusters of 120-280 events gain 48-285."""
SHOULDER_RADIUS_PX = 3.0
"""Events within this distance of a shoulder or of its neighbouring seeds enter its test."""
SHOULDER_NEIGHBOUR_PX = 5.0
"""Seeds within this distance of a shoulder are the sources of its test's null model."""
SHOULDER_MIN_EVENTS = 5.0
"""Events (summed responsibilities) a shoulder's source must take."""
SHOULDER_SHIFT_PX = 1.0
"""How far the fit may move the shoulder's source from the maximum."""
SHOULDER_SPREAD_MAX_PX = 3.0
"""Largest spread (SD) of a source in the test, px."""
REFERENCE_TRIALS = 5
"""Number of trials at which the threshold is its stated value."""
TRIAL_EXPONENT = 0.3
"""How the threshold falls with the number of trials (default of ``seed_trial_exponent``)."""
MEAN_SHIFT_STEPS = 3
MEAN_SHIFT_RADIUS_PX = 3.0
MERGE_PX = 1.25
"""A seed closer than this to a higher one is dropped. 1.25 px separates sources 1.5 px apart
(GFP pairs: 15 of 16 with both members, 1 of 16 at 1.5 px) and splits wide sources somewhat
more often (default of ``seed_map_merge_px``)."""
DEFAULT_THRESHOLD = 1.1
"""Default threshold, events / px² / min at ``REFERENCE_TRIALS`` trials."""
SEED_TEST_RADIUS_PX = 2.0
"""The narrow test (:func:`narrow_seeds`) judges each seed by the recorded maxima within this
distance whose nearest seed it is, px."""
SHOULDER_PARALLEL_MIN = 64
"""Fewest shoulders to test for :func:`keep_shoulders` to test them in worker processes (fewer
take less time than the workers take to start)."""
NARROW_SHARE = 0.5
"""Default of ``seed_max_narrow_share``: a seed is removed when more than this share of the
recorded maxima around it were censored as narrow. At 0.5 the test removed 926 of the 1079 seeds
that the kinetics test rejected after the solve in eight V1 sessions (48 of 2918 kept sources,
1.6%), and none of the 1633 injected sources' seeds in 19 ground-truth sets (2026-12-20)."""
SIDES_PX = (1.5, 3.5)
"""The surroundings of a maximum are the map between these distances from it, px
(:func:`own_rate`). A synapse itself keeps little of its height that far away (8% in the median
of 77 strong, isolated seeds of two V1 paths); a wider source keeps more and is judged more
strictly."""
SIDE_LINES = 8
"""Lines through a maximum along which it is compared with both of its sides."""
OWN_RATE_SE = 2.0
"""Standard errors taken off a maximum's height. The error is that of counting its events; the
heights of two random halves of a session's trials differ by 1.3 to 1.4 times as much (30 V1
paths), so 2 of these errors are 1.4 to 1.5 real ones."""
SIDES_MIN_TIME = 0.5
"""Pixels imaged for a smaller share of the recording than this do not count as surroundings:
their rate rests on few minutes."""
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


def threshold_at(threshold: float, n_trials: int, exponent: float = TRIAL_EXPONENT) -> float:
    """Return the seed threshold of a session of ``n_trials`` trials.

    Parameters
    ----------
    threshold : float
        The threshold at ``REFERENCE_TRIALS`` trials, events / px² / min.
    n_trials : int
        Trials the plan combines.
    exponent : float
        How the threshold falls with the trials (0: the same rate at any length).

    Returns
    -------
    float
        ``threshold * (REFERENCE_TRIALS / n_trials) ** exponent``.

    Raises
    ------
    ValueError
        If ``n_trials`` is not positive.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    return float(threshold) * (REFERENCE_TRIALS / n_trials) ** float(exponent)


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


def map_maxima(
    L: np.ndarray, shoulders: bool = False, share: float = PROMINENCE_SHARE
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the map's maxima whose prominence is at least ``share`` of their height.

    A maximum's prominence is its height minus the highest level at which it joins higher
    ground (8-connected), measured down to ``MAP_FLOOR`` at most. Prominence at least the
    share ``s`` of the height is a dynamic of at least ``-log(1 - s)`` in the log of the map,
    which the h-maxima transform finds.

    Parameters
    ----------
    L : ndarray
        The map.
    shoulders : bool
        Also return the other maxima above ``MAP_FLOOR`` (shoulders), and which are prominent.
    share : float
        The smallest prominence of a returned (prominent) maximum, as a share of its height,
        between 0 and 1 (``PROMINENCE_SHARE``).

    Returns
    -------
    rc : ndarray of shape (n, 2)
        The maxima's (row, col), px.
    height : ndarray of shape (n,)
        The map's value there.
    prominent : ndarray of bool, shape (n,)
        With ``shoulders``: True for the prominent maxima.
    """
    empty = (np.zeros((0, 2)), np.zeros(0)) + ((np.zeros(0, bool),) if shoulders else ())
    if L.size == 0 or not (L > MAP_FLOOR).any():
        return empty
    log_l = np.log(np.maximum(L, MAP_FLOOR))
    dynamic = -np.log(1.0 - share)
    if dynamic <= 0:  # a share below the float spacing near 1: 1 - share rounds to 1
        dynamic = -np.log1p(-share)
    tops = h_maxima(log_l, dynamic)
    structure = np.ones((3, 3), bool)
    labels, n = ndimage.label(tops, structure=structure)
    cells = np.zeros((0, 2), np.int64)
    if n:
        cells = np.asarray(ndimage.maximum_position(L, labels, np.arange(1, n + 1)), np.int64)
        cells = cells.reshape(-1, 2)
    prominent = np.ones(cells.shape[0], bool)
    if shoulders:
        regional, m = ndimage.label(local_maxima(log_l, connectivity=2), structure=structure)
        if m:
            other = np.asarray(ndimage.maximum_position(L, regional, np.arange(1, m + 1)), np.int64)
            other = other.reshape(-1, 2)
            known = {tuple(c) for c in cells}
            other = np.array([c for c in other if tuple(c) not in known], np.int64).reshape(-1, 2)
            cells = np.vstack([cells, other])
            prominent = np.r_[prominent, np.zeros(other.shape[0], bool)]
    if cells.shape[0] == 0:
        return empty
    height = L[cells[:, 0], cells[:, 1]]
    keep = height > MAP_FLOOR
    out = (_cell_centre(cells[keep]), height[keep])
    return out + ((prominent[keep],) if shoulders else ())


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


SHOULDER_VARIANCE_CLASSES = 8
"""Event variances in a shoulder's test are grouped into this many classes (quantiles), each
at its median: the Gaussians are normalized over the test's window once per class."""
_CELL = 0.25  # grid of a test's window, px


def _window_cells(centres: np.ndarray, imaged: np.ndarray) -> np.ndarray:
    """Return the grid cells of a test's window: within ``SHOULDER_RADIUS_PX`` of a centre, imaged.

    Parameters
    ----------
    centres : ndarray of shape (k, 2)
        The window's centres (the shoulder and its neighbours), px.
    imaged : ndarray of bool
        The pixels the window may cover.

    Returns
    -------
    ndarray of shape (m, 2)
        The cells' centres, px, on a ``_CELL`` px grid (each cell ``_CELL**2`` px²).
    """
    lo = np.floor(centres.min(0) - SHOULDER_RADIUS_PX - 1).astype(np.int64)
    hi = np.ceil(centres.max(0) + SHOULDER_RADIUS_PX + 1).astype(np.int64)
    rr = np.arange(lo[0], hi[0], _CELL) + _CELL / 2
    cc = np.arange(lo[1], hi[1], _CELL) + _CELL / 2
    grid = np.stack(np.meshgrid(rr, cc, indexing="ij"), -1).reshape(-1, 2)
    keep = cKDTree(centres).query(grid)[0] <= SHOULDER_RADIUS_PX
    keep &= _on_imaged(grid, imaged)
    return _Window.of(grid[keep], rr, cc, keep.reshape(rr.size, cc.size))


class _Window(np.ndarray):
    """A test window's cells (an (m, 2) array of their centres) with the grid they lie on.

    ``rows`` and ``cols`` are the grid's cell centres along each axis and ``keep`` the
    (rows, cols) mask of the cells in the window, in the order of the array's rows. A
    Gaussian's mass on the window then factors into one sum along each axis
    (:func:`_window_mass`).
    """

    rows: np.ndarray
    cols: np.ndarray
    keep: np.ndarray

    @classmethod
    def of(
        cls, points: np.ndarray, rows: np.ndarray, cols: np.ndarray, keep: np.ndarray
    ) -> "_Window":
        """Return the cells as a window with their grid.

        Returns
        -------
        _Window
            The (m, 2) cells, with rows, cols and keep set.
        """
        w = np.asarray(points, dtype=np.float64).view(cls)
        w.rows, w.cols, w.keep = rows, cols, keep.astype(np.float64)
        return w


def _window_mass(
    mu: np.ndarray, V: np.ndarray, cells: np.ndarray, weight_axis: int | None = None
) -> np.ndarray:
    """Return the sum over a window's cells of an isotropic Gaussian's unnormalized density.

    ``sum_cells exp(-|cell - mu|^2 / (2 V))`` for each variance in V (any shape), and with
    weight_axis 0 or 1 the same sum weighted by the cell's offset from mu along that axis.
    On a :class:`_Window` the sum factors into row and column terms; on plain cells it is
    taken cell by cell.

    Returns
    -------
    ndarray
        The sums, of the shape of V.
    """
    V = np.asarray(V, dtype=np.float64)
    v = V.reshape(-1, 1)
    keep = getattr(cells, "keep", None)
    if keep is None:
        diff = np.asarray(cells, dtype=np.float64) - mu
        e = np.exp(-(diff**2).sum(1)[None, :] / (2.0 * v))
        if weight_axis is not None:
            e = e * diff[None, :, weight_axis]
        return e.sum(1).reshape(V.shape)
    dr = cells.rows - mu[0]
    dc = cells.cols - mu[1]
    a = np.exp(-(dr * dr)[None, :] / (2.0 * v))  # (n, rows)
    c = np.exp(-(dc * dc)[None, :] / (2.0 * v))  # (n, cols)
    if weight_axis == 0:
        a = a * dr[None, :]
    elif weight_axis == 1:
        c = c * dc[None, :]
    return ((a @ keep) * c).sum(1).reshape(V.shape)


def _on_imaged(x: np.ndarray, imaged: np.ndarray) -> np.ndarray:
    """Return which points lie on an imaged pixel (nearest pixel, centres at integers).

    Parameters
    ----------
    x : ndarray of shape (n, 2)
        The points, px.
    imaged : ndarray of bool
        The imaged pixels.

    Returns
    -------
    ndarray of bool, shape (n,)
        True on an imaged pixel inside the image.
    """
    pr = np.floor(x[:, 0] + 0.5).astype(np.int64)
    pc = np.floor(x[:, 1] + 0.5).astype(np.int64)
    h, w = imaged.shape
    ok = (pr >= 0) & (pr < h) & (pc >= 0) & (pc < w)
    ok[ok] &= imaged[pr[ok], pc[ok]]
    return ok


def _log_gauss(d2: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Return the log density of an isotropic 2-D Gaussian of variance V at squared distance d2.

    Returns
    -------
    ndarray
        ``-log(2 pi V) - d2 / (2 V)``.
    """
    return -np.log(2.0 * np.pi * V) - d2 / (2.0 * V)


def _log_mass(mu: np.ndarray, s2: np.ndarray, vb: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Return the log of a source's Gaussian mass on the window, per variance class.

    Parameters
    ----------
    mu : ndarray of shape (2,)
        The source's centre, px.
    s2 : ndarray of shape (t,)
        Trial values of its own variance, px².
    vb : ndarray of shape (b,)
        The variance classes, px².
    cells : ndarray of shape (m, 2)
        The window's cells.

    Returns
    -------
    ndarray of shape (t, b)
        log of the integral over the window of the Gaussian of variance ``s2 + vb``.
    """
    V = np.asarray(s2, dtype=np.float64).reshape(-1, 1) + vb[None, :]  # (t, b)
    mass = _window_mass(mu, V, cells) / (2.0 * np.pi * V) * _CELL**2
    return np.log(np.maximum(mass, 1e-300))


def _log_mass_grad(mu: np.ndarray, s2: float, vb: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Return the gradient in the centre of the log of a source's mass on the window, per class.

    Parameters
    ----------
    mu : ndarray of shape (2,)
        The source's centre, px.
    s2 : float
        Its own variance, px².
    vb : ndarray of shape (b,)
        The variance classes, px².
    cells : ndarray of shape (m, 2)
        The window's cells.

    Returns
    -------
    ndarray of shape (b, 2)
        d log(mass) / d centre: the mass-weighted mean of ``(cell - mu) / V`` on the window.
    """
    V = s2 + vb  # (b,)
    # the Gaussian's normalization cancels in the mass-weighted mean
    mass = np.maximum(_window_mass(mu, V, cells) / (2.0 * np.pi * V), 1e-300)
    first = (
        np.stack([_window_mass(mu, V, cells, axis) for axis in (0, 1)], 1)
        / (2.0 * np.pi * V)[:, None]
    )
    return first / mass[:, None] / V[:, None]


def _source_objective(
    mu: np.ndarray,
    s2: np.ndarray,
    x: np.ndarray,
    cls: np.ndarray,
    vb: np.ndarray,
    r: np.ndarray,
    cells: np.ndarray,
) -> np.ndarray:
    """Return a source's expected log-likelihood (its events' densities normalized on the window).

    Parameters
    ----------
    mu : ndarray of shape (2,)
        The source's centre, px.
    s2 : ndarray of shape (t,)
        Trial values of its own variance, px².
    x : ndarray of shape (n, 2)
        The events, px.
    cls : ndarray of int, shape (n,)
        Each event's variance class.
    vb : ndarray of shape (b,)
        The classes' variances, px².
    r : ndarray of shape (n,)
        The events' responsibilities for the source.
    cells : ndarray of shape (m, 2)
        The window's cells.

    Returns
    -------
    ndarray of shape (t,)
        ``sum(r * log(N(x; mu, s2 + v) / mass on the window))`` for each trial variance.
    """
    s2 = np.asarray(s2, dtype=np.float64).reshape(-1)
    d2 = ((x - mu) ** 2).sum(1)
    # group the events by class: sum over classes of r-weighted terms
    nb = vb.size
    rc = np.bincount(cls, weights=r, minlength=nb)  # (b,)
    rd = np.bincount(cls, weights=r * d2, minlength=nb)  # (b,)
    V = s2[:, None] + vb[None, :]  # (t, b)
    events = (-rc[None, :] * np.log(2.0 * np.pi * V) - rd[None, :] / (2.0 * V)).sum(1)
    return events - (_log_mass(mu, s2, vb, cells) * rc[None, :]).sum(1)


def _best_spread(
    mu: np.ndarray,
    s2: float,
    x: np.ndarray,
    cls: np.ndarray,
    vb: np.ndarray,
    r: np.ndarray,
    cells: np.ndarray,
) -> float:
    """Return the source variance in [0, ``SHOULDER_SPREAD_MAX_PX**2``] maximizing its objective.

    A coarse grid finds the best bracket and golden-section search refines it; the current
    value is kept unless the new one is at least as good, so no EM step lowers the
    likelihood.

    Parameters
    ----------
    mu, x, cls, vb, r, cells
        As :func:`_source_objective`.
    s2 : float
        The source's current variance.

    Returns
    -------
    float
        The new variance, px².
    """
    grid = np.r_[0.0, np.geomspace(1e-3, SHOULDER_SPREAD_MAX_PX**2, 12), s2]
    vals = _source_objective(mu, grid, x, cls, vb, r, cells)
    k = int(np.argmax(vals[:-1]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 2)]
    g = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(4):  # golden-section in batches of 4 points
        pts = np.r_[hi - g * (hi - lo), lo + g * (hi - lo)]
        fa, fb = _source_objective(mu, pts, x, cls, vb, r, cells)
        if fa >= fb:
            hi = pts[1]
        else:
            lo = pts[0]
        inner = np.linspace(lo, hi, 4)
        fi = _source_objective(mu, inner, x, cls, vb, r, cells)
        j = int(np.argmax(fi))
        lo, hi = inner[max(j - 1, 0)], inner[min(j + 1, 3)]
    mid = np.r_[0.5 * (lo + hi)]
    cand = np.r_[grid[k], mid]
    fc = _source_objective(mu, cand, x, cls, vb, r, cells)
    best = int(np.argmax(fc))
    return float(cand[best]) if fc[best] >= vals[-1] else float(s2)


def _climb_centre(
    mu: np.ndarray,
    s2: float,
    start: np.ndarray,
    bound: bool,
    x: np.ndarray,
    cls: np.ndarray,
    vb: np.ndarray,
    r: np.ndarray,
    cells: np.ndarray,
    steps: int = 3,
) -> np.ndarray:
    """Return a source's centre moved up its window-normalized objective.

    Each step follows the objective's gradient, which includes the window mass's (a source
    clipped by the window moves outward of its events' mean), scaled by the events'
    precision (for a source well inside the window, the step to their weighted mean), with
    a backtracking line search that keeps a step only if the objective does not fall. A
    bound source stays within ``SHOULDER_SHIFT_PX`` of its start.

    Parameters
    ----------
    mu : ndarray of shape (2,)
        The current centre, px.
    s2 : float
        The source's variance, px².
    start : ndarray of shape (2,)
        Its starting centre, px.
    bound : bool
        Whether the centre is bound to its start.
    x, cls, vb, r, cells
        As :func:`_source_objective`.
    steps : int
        Gradient steps.

    Returns
    -------
    ndarray of shape (2,)
        The new centre, px.
    """
    rc = np.bincount(cls, weights=r, minlength=vb.size)
    V = s2 + vb[cls]
    prec = float((r / V).sum())
    if prec <= 0:
        return mu
    best = _source_objective(mu, np.r_[s2], x, cls, vb, r, cells)[0]
    for _ in range(steps):
        grad = ((r / V)[:, None] * (x - mu)).sum(0) - rc @ _log_mass_grad(mu, s2, vb, cells)
        move = grad / prec
        moved = False
        for t in (1.0, 0.5, 0.25, 0.125):
            cand = mu + t * move
            if bound:
                step = cand - start
                dist = np.hypot(*step)
                if dist > SHOULDER_SHIFT_PX:
                    cand = start + step * SHOULDER_SHIFT_PX / dist
            val = _source_objective(cand, np.r_[s2], x, cls, vb, r, cells)[0]
            if val >= best:
                mu, best, moved = cand, val, True
                break
        if not moved or np.hypot(*move) < 1e-4:
            break
    return mu


def _variance_classes(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each event's variance class and the classes' variances.

    Parameters
    ----------
    v : ndarray of shape (n,)
        The events' localization variances, px².

    Returns
    -------
    cls : ndarray of int, shape (n,)
        Each event's class: ``SHOULDER_VARIANCE_CLASSES`` quantile bins.
    vb : ndarray of shape (SHOULDER_VARIANCE_CLASSES,)
        Each class's median variance, px².
    """
    q = np.quantile(v, np.linspace(0.0, 1.0, SHOULDER_VARIANCE_CLASSES + 1))
    cls = np.clip(np.searchsorted(q[1:-1], v, side="right"), 0, SHOULDER_VARIANCE_CLASSES - 1)
    vb = np.array([
        np.median(v[cls == c]) if np.any(cls == c) else np.median(v) for c in range(q.size - 1)
    ])
    return cls, vb


def _mixture_fit(
    x: np.ndarray,
    v: np.ndarray,
    centres: np.ndarray,
    cells: np.ndarray,
    bound: np.ndarray,
    trace: list | None = None,
    init: tuple | None = None,
) -> tuple[float, np.ndarray, tuple]:
    """Fit a uniform background and isotropic Gaussian sources to the events of a window by EM.

    Every density is normalized on the window (the background over its area, each source's
    Gaussian over its mass there), so a source clipped by the window or by the imaged area
    loses nothing to the outside. The event variances are grouped into
    ``SHOULDER_VARIANCE_CLASSES`` classes. Each step maximizes the expected log-likelihood
    in the weights, then improves each source's centre (a line search toward the
    untruncated weighted mean, projected onto the disk of a bound source) and variance
    (:func:`_best_spread`), keeping a change only if it is no worse, so the likelihood never
    decreases.

    Parameters
    ----------
    x : ndarray of shape (n, 2)
        The events, px.
    v : ndarray of shape (n,)
        Their localization variances, px²: an event's density is its source's Gaussian with
        this variance added to the source's own.
    centres : ndarray of shape (k, 2)
        The sources' starting centres, px.
    cells : ndarray of shape (m, 2)
        The window's grid cells (:func:`_window_cells`).
    bound : ndarray of bool, shape (k,)
        Sources whose centre stays within ``SHOULDER_SHIFT_PX`` of its start.
    trace : list, optional
        Receives the log-likelihood of every step.
    init : tuple, optional
        Starting (weights with the background first, variances) instead of equal weights
        and 0.25 px².

    Returns
    -------
    loglik : float
        The fitted log-likelihood.
    taken : ndarray of shape (k,)
        The events each source takes (summed responsibilities).
    params : tuple
        The fitted (weights, centres, variances).
    """
    n, k = x.shape[0], centres.shape[0]
    cls, vb = _variance_classes(v)
    area = cells.shape[0] * _CELL**2
    start = centres.astype(np.float64)
    mu = start.copy()
    s2 = np.full(k, 0.25)
    w = np.full(k + 1, 1.0 / (k + 1))
    if init is not None:
        w = np.asarray(init[0], dtype=np.float64).copy()
        s2 = np.asarray(init[1], dtype=np.float64).copy()
    last = -np.inf
    loglik, r = last, np.zeros((n, k + 1))
    for _ in range(200):
        logp = np.empty((n, k + 1))
        logp[:, 0] = np.log(w[0] / area)
        for j in range(k):
            d2 = ((x - mu[j]) ** 2).sum(1)
            logp[:, j + 1] = (
                np.log(w[j + 1])
                + _log_gauss(d2, s2[j] + vb[cls])
                - _log_mass(mu[j], np.r_[s2[j]], vb, cells)[0][cls]
            )
        top = logp.max(1)
        tot = top + np.log(np.exp(logp - top[:, None]).sum(1))
        loglik = float(tot.sum())
        r = np.exp(logp - tot[:, None])
        if trace is not None:
            trace.append(loglik)
        if abs(loglik - last) < 1e-5 * max(n, 1):
            break
        last = loglik
        w = np.maximum(r.mean(0), 1e-12)
        for j in range(k):
            rj = r[:, j + 1]
            if rj.sum() < 1e-9:
                continue
            mu[j] = _climb_centre(mu[j], s2[j], start[j], bool(bound[j]), x, cls, vb, rj, cells)
            s2[j] = _best_spread(mu[j], s2[j], x, cls, vb, rj, cells)
    return loglik, r[:, 1:].sum(0), (w, mu, s2)


def shoulder_gain(
    pos: np.ndarray,
    var: np.ndarray,
    neighbours: np.ndarray,
    shoulder: np.ndarray,
    imaged: np.ndarray,
    tree: cKDTree | None = None,
) -> tuple[float, float]:
    """Return a shoulder's log-likelihood gain and the events its source takes.

    The events within ``SHOULDER_RADIUS_PX`` of the shoulder or of a neighbour, on imaged
    pixels (the test's window), are fitted by EM with the neighbours (sources) and a uniform
    background, then with a source at the shoulder as well, every density normalized on the
    window.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The map's events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    neighbours : ndarray of shape (k, 2)
        The seeds near the shoulder, px.
    shoulder : ndarray of shape (2,)
        The shoulder, px.
    imaged : ndarray of bool
        The pixels the window may cover (the combined activity image's).
    tree : cKDTree, optional
        A tree of ``pos``.

    Returns
    -------
    gain : float
        log L(with the shoulder's source) - log L(without), 0 with fewer than
        ``SHOULDER_MIN_EVENTS`` events in the window.
    taken : float
        The events the shoulder's source takes.
    """
    tree = cKDTree(pos) if tree is None else tree
    neighbours = np.asarray(neighbours, dtype=np.float64).reshape(-1, 2)
    centres = np.vstack([neighbours, np.asarray(shoulder, dtype=np.float64).reshape(1, 2)])
    idx = np.asarray(
        sorted(set().union(*[tree.query_ball_point(c, SHOULDER_RADIUS_PX) for c in centres])),
        dtype=np.int64,
    )
    if idx.size:
        idx = idx[_on_imaged(pos[idx], imaged)]  # the window's pixels only
    if idx.size < SHOULDER_MIN_EVENTS:
        return 0.0, 0.0
    x, v = pos[idx], var[idx]
    cells = _window_cells(centres, imaged)
    k = neighbours.shape[0]
    bound = np.r_[np.zeros(k, bool), True]
    if k:
        l0, _, (w0, mu0, s20) = _mixture_fit(x, v, neighbours, cells, np.zeros(k, bool))
        # the fit with the shoulder starts both fresh and from the fit without it (a small
        # weight at the shoulder), and keeps the better: adding a source cannot lower the
        # best likelihood
        l1, taken, _ = _mixture_fit(x, v, centres, cells, bound)
        warm = (np.r_[w0 * 0.9, 0.1], np.r_[s20, 0.25])
        l1w, taken_w, _ = _mixture_fit(
            x, v, np.vstack([mu0, centres[-1:]]), cells, bound, None, warm
        )
        if l1w > l1:
            l1, taken = l1w, taken_w
    else:
        l0 = float(x.shape[0] * np.log(1.0 / (cells.shape[0] * _CELL**2)))
        l1, taken, _ = _mixture_fit(x, v, centres, cells, bound)
    return l1 - l0, float(taken[-1])


_SHOULDER_DATA: tuple | None = None
"""A shoulder-testing worker's events (positions, variances), imaged pixels and events' tree."""


def _shoulder_init(pos: np.ndarray, var: np.ndarray, imaged: np.ndarray) -> None:
    """Give a shoulder-testing worker the map's events and imaged pixels."""
    global _SHOULDER_DATA
    _SHOULDER_DATA = (pos, var, imaged, cKDTree(pos))


def _shoulder_task(args: tuple) -> tuple:
    """Test one shoulder in a worker, from (neighbours, shoulder, errors).

    This is done under the caller's numpy error handling errors (np.geterr()).

    Returns
    -------
    tuple
        (result, warnings, error): :func:`shoulder_gain`'s (gain, taken), the warnings it gave,
        and the exception it ended with (None: none), which the caller raises after the
        warnings.
    """
    neighbours, shoulder, errors = args
    pos, var, imaged, tree = _SHOULDER_DATA
    out = error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with np.errstate(**errors):
                out = shoulder_gain(pos, var, neighbours, shoulder, imaged, tree)
        except Exception as exc:  # noqa: BLE001  (raised by the caller)
            error = exc
    return out, [(w.message, w.filename, w.lineno) for w in caught], error


def _start_workers(workers: int, initargs: tuple) -> object | None:
    """Start shoulder-testing workers that compute as this process, or return None.

    As the patchwise alignment's workers (:class:`~.alignment._TrialRefiner`): spawned with
    the number of threads this process's BLAS uses (a result's last bits can depend on it),
    checked once started; none in a daemonic process, when that number cannot be read or a
    worker's differs, or when they cannot be started (then with a warning).

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor or None
        The pool, or None to test here.

    Raises
    ------
    OSError
        If the workers cannot be started, in a spawned process that is still importing its
        main module (so that such a worker ends instead of running the caller's script again).
    RuntimeError
        As OSError.
    """
    import multiprocessing

    from ...parallel import BLAS_IDLE, THREAD_VARS, blas_threads, spawn_pool

    if multiprocessing.current_process().daemon:
        return None
    try:
        here = blas_threads()
    except Exception:  # noqa: BLE001  (cannot be told)
        here = None
    counts = set(here.values()) if here else set()
    if len(counts) != 1:
        return None
    n = counts.pop()
    env = dict.fromkeys(THREAD_VARS, str(n))
    env[BLAS_IDLE[0]] = BLAS_IDLE[1]
    try:
        pool, started = spawn_pool(workers, env, _shoulder_init, initargs)
    except (OSError, RuntimeError) as exc:
        if getattr(multiprocessing.current_process(), "_inheriting", 0):
            raise
        warnings.warn(
            "the shoulder test's worker processes could not be started "
            f"({type(exc).__name__}: {exc}); the shoulders are tested in this process",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    if all(w["blas"] and set(w["blas"].values()) == {n} for w in started):
        return pool
    pool.shutdown()
    return None


class _TestsAhead:
    """Shoulder tests with the prominent seeds as their only neighbours, made ahead in workers.

    A shoulder's test depends only on its neighbours, so it is the one the ordered pass of
    :func:`keep_shoulders` would make unless a shoulder kept before it lies within
    ``SHOULDER_NEIGHBOUR_PX`` (which that pass sees and tests again). Every such test is
    submitted at once, in the order of the shoulders (the workers take them in that order), and
    the ordered pass waits only for the ones it uses (:meth:`result`). Shoulders closer than
    ``merge_px`` to a prominent seed are not tested. No worker starts when there are fewer than
    ``SHOULDER_PARALLEL_MIN`` to test, when numpy's error handling calls a function, writes to a
    log object or prints, or when :func:`_start_workers` gives no pool. Used as a context
    manager: the tests still waiting are cancelled at its end, and the pool is stopped at once
    (:func:`~giant_python.parallel.stop_pool`) if it ends with an exception or an interrupt.
    """

    def __init__(
        self,
        seeds: np.ndarray,
        shoulders: np.ndarray,
        pos: np.ndarray,
        var: np.ndarray,
        imaged: np.ndarray,
        merge_px: float,
        workers: int,
    ) -> None:
        """Submit the tests (none with workers 1)."""
        from ...parallel import stop_pool

        self.pool, self.futures = None, {}
        errors = np.geterr()
        if workers <= 1 or {"call", "log", "print"} & set(errors.values()):
            return
        which, tasks = [], []
        for i, c in enumerate(shoulders):
            dist = np.hypot(*(seeds - c).T) if len(seeds) else np.zeros(0)
            if dist.size and dist.min() < merge_px:
                continue
            which.append(i)
            tasks.append((seeds[dist <= SHOULDER_NEIGHBOUR_PX], c, errors))
        if len(tasks) < SHOULDER_PARALLEL_MIN:
            return
        self.pool = _start_workers(min(workers, len(tasks)), (pos, var, imaged))
        if self.pool is None:
            return
        try:
            for i, task in zip(which, tasks):
                self.futures[i] = self.pool.submit(_shoulder_task, task)
        except BaseException:  # an interrupt too: stop the workers, then raise
            # cancelled here: the pool cancels its waiting tasks only while it is kept
            for f in self.futures.values():
                f.cancel()
            stop_pool(self.pool)
            self.pool = None
            raise

    def __enter__(self) -> _TestsAhead:
        """Return these tests.

        Returns
        -------
        _TestsAhead
            These tests.
        """
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        """Cancel the tests not used; stop the pool at once after an exception."""
        from ...parallel import stop_pool

        if self.pool is None:
            return
        if exc_type is None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        else:
            for f in self.futures.values():
                f.cancel()
            stop_pool(self.pool)
        self.pool = None

    def result(self, i: int) -> tuple | None:
        """Return shoulder i's test from the workers (waiting for it), or None if not made.

        Returns
        -------
        tuple or None
            (result, warnings, error) of :func:`_shoulder_task`.
        """
        f = self.futures.get(i)
        return None if f is None else f.result()


def keep_shoulders(
    seeds: np.ndarray,
    shoulders: np.ndarray,
    pos: np.ndarray,
    var: np.ndarray,
    imaged: np.ndarray,
    gain: float = SHOULDER_GAIN,
    merge_px: float = MERGE_PX,
    workers: int = 1,
) -> np.ndarray:
    """Return the shoulders that become seeds, tested highest first.

    A shoulder closer than ``merge_px`` to a seed is skipped; a kept shoulder is a neighbour
    of the later ones. With workers above 1 and at least ``SHOULDER_PARALLEL_MIN`` shoulders,
    their tests against the prominent seeds are submitted at once to that many worker processes
    (:class:`_TestsAhead`), and the ordered pass uses each one unless a shoulder kept before it
    is its neighbour: the same tests with the same inputs, so the same seeds, warnings and
    errors as testing one after another.

    Parameters
    ----------
    seeds : ndarray of shape (k, 2)
        The prominent seeds, px.
    shoulders : ndarray of shape (m, 2)
        The shoulders in decreasing height, px.
    pos : ndarray of shape (n, 2)
        The map's events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    imaged : ndarray of bool
        The pixels a test's window may cover.
    gain : float
        The log-likelihood gain a shoulder needs (infinity: no shoulder is a seed).
    merge_px : float
        Smallest distance of a tested shoulder from a seed, px.
    workers : int
        Worker processes for the tests (1: none; the result does not depend on it).

    Returns
    -------
    ndarray of int
        Indices into ``shoulders`` of the kept ones, in the order tested.

    Raises
    ------
    ValueError
        If workers is not a positive integer.
    Exception
        A test's error, raised where the ordered pass reaches that test.
    """  # noqa: DOC502
    from ...parallel import check_workers
    from .alignment import _reissue

    workers = check_workers(workers)
    kept: list[int] = []
    if len(shoulders) == 0 or len(pos) == 0 or gain == np.inf:
        return np.zeros(0, np.int64)
    tree = cKDTree(pos)
    prominent = np.asarray(seeds, dtype=np.float64).reshape(-1, 2)
    shoulders = np.asarray(shoulders, dtype=np.float64).reshape(-1, 2)
    current = list(prominent)
    with _TestsAhead(prominent, shoulders, pos, var, imaged, merge_px, workers) as ahead:
        for i, c in enumerate(shoulders):
            near = np.asarray(current).reshape(-1, 2)
            dist = np.hypot(*(near - c).T) if len(near) else np.zeros(0)
            if dist.size and dist.min() < merge_px:
                continue
            neighbours = dist <= SHOULDER_NEIGHBOUR_PX
            # tested ahead with the same neighbours unless a kept shoulder is among them
            done = None if neighbours[len(prominent) :].any() else ahead.result(i)
            if done is None:
                g, taken = shoulder_gain(pos, var, near[neighbours], c, imaged, tree)
            else:
                result, caught, error = done
                _reissue(caught)
                if error is not None:
                    raise error
                g, taken = result
            if g >= gain and taken >= SHOULDER_MIN_EVENTS:
                kept.append(i)
                current.append(c)
    return np.asarray(kept, dtype=np.int64)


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


def seed_event_stats(rc: np.ndarray, table: dict, valid: np.ndarray, cut: float) -> dict:
    """Return how many of the recorded maxima around each seed were censored as narrow.

    Each recorded maximum of the combined trials from the censor's strength cut on, with a
    consensus centroid, belongs to its nearest seed when it lies within
    ``SEED_TEST_RADIUS_PX`` of it.

    Parameters
    ----------
    rc : ndarray of shape (n, 2)
        The seeds (row, col).
    table : dict
        The recording-scope censor's decisions on the path
        (:func:`~giant_python.extraction.raster.censor_recording.decide_path`'s table).
    valid : ndarray of int
        The trials the plan combines.
    cut : float
        The censor's strength cut.

    Returns
    -------
    dict
        Per seed: ``n_maxima`` (its maxima), ``n_events`` (those the censor kept) and
        ``narrow_share`` (the share of its maxima that the narrow rule censored; NaN without
        maxima).
    """
    from .censor import RULE_NARROW

    rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
    n = rc.shape[0]
    out = {
        "n_maxima": np.zeros(n, np.int64),
        "n_events": np.zeros(n, np.int64),
        "narrow_share": np.full(n, np.nan),
    }
    if n == 0 or len(table.get("u", ())) == 0:
        return out
    pos = np.column_stack([table["cons_row"], table["cons_col"]]).astype(np.float64)
    u = np.asarray(table["u"], dtype=np.float64)
    code = np.asarray(table["censored"])
    use = np.isin(np.asarray(table["trial"]), np.asarray(valid, dtype=np.int64).ravel())
    use &= np.isfinite(pos).all(1) & (u >= cut)
    idx = np.flatnonzero(use)
    if idx.size == 0:
        return out
    d, j = cKDTree(rc).query(pos[idx])
    near = d <= SEED_TEST_RADIUS_PX
    idx, j = idx[near], j[near]
    out["n_maxima"] = np.bincount(j, minlength=n).astype(np.int64)
    out["n_events"] = np.bincount(j, weights=code[idx] == 0, minlength=n).astype(np.int64)
    n_narrow = np.bincount(j, weights=code[idx] == RULE_NARROW, minlength=n)
    has = out["n_maxima"] > 0
    out["narrow_share"][has] = n_narrow[has] / out["n_maxima"][has]
    return out


def narrow_seeds(stats: dict, max_narrow_share: float = NARROW_SHARE) -> np.ndarray:
    """Return the seeds where most recorded maxima were censored as narrow.

    The censor's narrow rule removes maxima that are sharper and decay faster than a point event
    of the sensor: photon noise. The seeds that the kinetics test rejects after the solve sit
    where most maxima are narrow, their kept maxima the noise maxima that just passed the rule.
    Removing them before the solve saves their sources' solve time and keeps them out of the
    neighbouring sources' solve groups.

    Parameters
    ----------
    stats : dict
        :func:`seed_event_stats` of the seeds.
    max_narrow_share : float
        Largest narrow share of a kept seed (1: the test is off).

    Returns
    -------
    ndarray of bool
        The seeds the test removes; a seed without maxima stays.
    """
    share = np.asarray(stats["narrow_share"], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return share > max_narrow_share


def own_rate(
    L: np.ndarray,
    rc: np.ndarray,
    height: np.ndarray,
    pos: np.ndarray,
    var: np.ndarray,
    imaged: np.ndarray,
    coverage: np.ndarray | None = None,
    trial: np.ndarray | None = None,
) -> np.ndarray:
    """Return the rate of events that each maximum of the map has beyond its surroundings.

    Bright tissue has events everywhere, a synapse at one place. The surroundings are what the
    map keeps on both sides of the maximum: on each of ``SIDE_LINES`` lines through it, the lower
    of the map's means ``SIDES_PX`` away on either side; of the lines, the highest. Along a
    dendrite that is the rate of the dendrite itself, and a neighbour on one side only does not
    raise it. A side less than half imaged is left out, and the other then counts alone, even if
    a neighbour is there.

    The height is a sum of the Gaussians ``g`` of the events that the map draws there, so its
    error is that of ``n = (sum g)**2 / sum g**2`` equal events, and its lower end is what
    counts::

        height * (1 - OWN_RATE_SE / sqrt(n)) - surroundings

    Parameters
    ----------
    L : ndarray of shape (rows * GRID, cols * GRID)
        The map (:func:`precision_map`).
    rc : ndarray of shape (n, 2)
        The maxima (row, col), px (:func:`map_maxima`).
    height : ndarray of shape (n,)
        The map's value there.
    pos : ndarray of shape (m, 2)
        The map's events, px.
    var : ndarray of shape (m,)
        The events' variances, px².
    imaged : ndarray of bool, shape (rows, cols)
        The pixels imaged for long enough to be surroundings.
    coverage : ndarray of bool, shape (trials, rows, cols), optional
        The pixels each trial imaged; with ``trial``, an event counts only where its own trial
        imaged, as in the map.
    trial : ndarray of int, shape (m,), optional
        Each event's trial (an index into ``coverage``).

    Returns
    -------
    ndarray of shape (n,)
        Events / px² / min; NaN where no side of a maximum was imaged.
    """
    if len(rc) == 0 or len(pos) == 0:
        return np.full(len(rc), np.nan)
    angle = np.arange(2 * SIDE_LINES) * np.pi / SIDE_LINES
    away = np.arange(SIDES_PX[0], SIDES_PX[1] + GRID_STEP / 2, GRID_STEP)
    at = np.stack([np.sin(angle), np.cos(angle)])[:, :, None] * away
    cell = np.floor((rc[:, :, None, None] + at + 0.5) * GRID).astype(np.int64)
    inside = ((cell >= 0) & (cell < np.array(L.shape)[:, None, None])).all(1)
    row, col = np.where(inside, cell[:, 0], 0), np.where(inside, cell[:, 1], 0)
    seen = inside & imaged[row // GRID, col // GRID]
    count = seen.sum(2)
    side = np.where(seen, L[row, col], 0.0).sum(2) / np.maximum(count, 1)
    side[2 * count < away.size] = np.nan
    around = np.fmax.reduce(np.fmin(side[:, :SIDE_LINES], side[:, SIDE_LINES:]), axis=1)
    low = np.zeros(len(rc))
    pixel = np.floor(rc + 0.5).astype(np.int64)
    reach = KERNEL_RADIUS_SD * np.sqrt(var.max())
    for i, near in enumerate(cKDTree(pos).query_ball_point(rc, reach)):
        q = ((pos[near] - rc[i]) ** 2).sum(1) / var[near]
        drawn = q < KERNEL_RADIUS_SD**2  # as in render_events
        if coverage is not None and trial is not None:
            drawn &= coverage[trial[near], pixel[i, 0], pixel[i, 1]]
        if drawn.any():
            g = np.exp(-0.5 * q[drawn]) / var[near][drawn]
            low[i] = height[i] * (1.0 - OWN_RATE_SE * np.sqrt((g**2).sum()) / g.sum())
    return low - around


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
    *,
    trial_exponent: float = TRIAL_EXPONENT,
    shoulder_gain: float = SHOULDER_GAIN,
    merge_px: float = MERGE_PX,
    prominence_share: float = PROMINENCE_SHARE,
    max_narrow_share: float = NARROW_SHARE,
    min_own_rate: float | None = None,
    workers: int = 1,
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
        number of trials; None with ``min_own_rate``), ``maxima`` (prominent maxima that reach
        it, or the own rate), ``shoulders`` (the other maxima that reach it, on a seed's pixel),
        ``shoulder_seeds`` (shoulders kept by their likelihood test), ``narrow_removed`` (seeds
        the narrow test removed) and ``seeds``.
    trial_exponent : float
        How the threshold falls with the trials the plan combines (:func:`threshold_at`).
    shoulder_gain : float
        The log-likelihood gain a shoulder needs (:func:`keep_shoulders`; infinity: none).
    merge_px : float
        Smallest distance between seeds, px (:func:`merge_seeds`), and of a tested shoulder
        from a seed.
    prominence_share : float
        The smallest prominence of a seed without a likelihood test, as a share of its height
        (:func:`map_maxima`); the other maxima are shoulders.
    max_narrow_share : float
        A final seed is removed when more than this share of the recorded maxima around it
        were censored as narrow (:func:`narrow_seeds`; 1: off).
    min_own_rate : float, optional
        The events / px² / min that a maximum needs beyond its surroundings
        (:func:`own_rate`), in place of the threshold; a shoulder needs its likelihood gain
        as well.
    workers : int
        Worker processes for the shoulder tests (:func:`keep_shoulders`; 1: none; the seeds do
        not depend on it).

    Returns
    -------
    ndarray of shape (n, 4)
        [height, row, col, NaN] (zero-based), highest first; the height is the map's value,
        events / px² / min.

    Raises
    ------
    ValueError
        If a combined trial's discarded frames are unknown, or workers is not a positive
        integer.
    """
    from ...parallel import check_workers

    workers = check_workers(workers)  # whether or not the shoulders are tested
    valid = np.asarray(valid, dtype=np.int64).ravel()
    shape = act_im.shape
    if valid.size == 0:
        return np.zeros((0, 4))
    frames = np.zeros(act_aligned.shape[0])
    for t in valid:
        if discard[t] is None:
            raise ValueError(
                f"trial {t + 1}: the precision map needs each combined trial's discarded frames"
            )
        frames[t] = np.count_nonzero(~np.asarray(discard[t], bool))
    minutes = frames / float(frame_hz) / 60.0
    coverage = np.isfinite(act_aligned)
    ev = recorded_events(table, valid, cut)
    L = precision_map(shape, ev["pos"], ev["u"], ev["trial"], coverage, minutes, valid)
    var = event_variance(ev["u"])
    rc, height, prominent = map_maxima(L, shoulders=True, share=prominence_share)
    if min_own_rate is None:
        thr = threshold_at(threshold, valid.size, trial_exponent)
        above = height >= thr
    else:
        thr = None
        # the pixels imaged for long enough to be surroundings
        seen = sum(coverage[t] * frames[t] for t in valid) >= SIDES_MIN_TIME * frames.sum()
        own = own_rate(L, rc, height, ev["pos"], var, seen, coverage, ev["trial"])
        above = own >= min_own_rate
    rc, height, prominent = rc[above], height[above], prominent[above]
    n_maxima = int(prominent.sum())
    rc = mean_shift(rc, ev["pos"], var)
    ok = place_ok(rc, act_im, soma)
    rc, height, prominent = rc[ok], height[ok], prominent[ok]
    p_rc, p_h = rc[prominent], height[prominent]
    keep = merge_seeds(p_rc, p_h, merge_px)
    s_rc, s_h = rc[~prominent], height[~prominent]
    order = np.argsort(-s_h, kind="stable")
    s_rc, s_h = s_rc[order], s_h[order]
    kept = keep_shoulders(
        p_rc[keep], s_rc, ev["pos"], var, np.isfinite(act_im), shoulder_gain, merge_px, workers
    )
    out_h = np.r_[p_h[keep], s_h[kept]]
    out_rc = np.vstack([p_rc[keep].reshape(-1, 2), s_rc[kept].reshape(-1, 2)])
    order = np.argsort(-out_h, kind="stable")
    seeds = np.column_stack([out_h[order], out_rc[order], np.full(out_h.size, np.nan)])
    narrow = np.zeros(seeds.shape[0], bool)
    if max_narrow_share < 1:
        narrow = narrow_seeds(seed_event_stats(seeds[:, 1:3], table, valid, cut), max_narrow_share)
        seeds = seeds[~narrow]
    if info is not None:
        info.update(
            events=int(ev["u"].size),
            threshold=thr,
            maxima=n_maxima,
            shoulders=int(s_h.size),
            shoulder_seeds=int(kept.size),
            narrow_removed=int(narrow.sum()),
            seeds=int(seeds.shape[0]),
        )
    return seeds.reshape(-1, 4)
