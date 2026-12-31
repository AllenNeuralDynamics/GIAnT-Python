"""Seeding at the maxima of a precision map of the recorded events.

``peak_method="precision_map"`` (the network baseline's default until 2026-12-24) seeds where the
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
4. A second round (:mod:`~giant_python.extraction.raster.residual_seeds`) adds sources where the
   events are explained worse than a new source would explain them: all seeds are fitted to all
   events at once, each with the session's single-source profile, and a place becomes a seed when
   a source there gains at least ``seed_second_round_gain`` in log-likelihood with the others
   held fixed. It finds sources on the flank of a brighter one, whether or not they make a
   maximum of the map (it replaced the shoulder test of GIAnT-Python#160/#169, 2026-12).

The threshold falls with the number of trials so that the seeds follow the evidence: a
fixed rate threshold keeps the seed count of short sessions but loses rare real sources as
sessions grow. Counting each event only where its trial imaged keeps the map's rate right at
the edge of the imaged area, where pixels imaged by a few trials would otherwise divide the
tails of other trials' events by a small imaging time.

``TRIAL_EXPONENT``, ``MERGE_PX``, ``PROMINENCE_SHARE`` and
:data:`~giant_python.extraction.raster.residual_seeds.SECOND_ROUND_GAIN` are the defaults of the
plan's ``seed_trial_exponent``, ``seed_map_merge_px``, ``seed_prominence_share`` and
``seed_second_round_gain`` (SiloParams), which :func:`precision_map_seeds` takes, so that their
effect on false and split sources can be tested.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import h_maxima, local_maxima

from .event_strength import SCALES

GRID_STEP = 0.25
"""Grid of the map, px (four cells per pixel and axis)."""
GRID = int(round(1 / GRID_STEP))
STRENGTH_LAW = SCALES["sd"].position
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
"""Smallest prominence of a first-round seed, as a share of its height (default of
``seed_prominence_share``). Maxima with less are left to the second round, which tests the events
around them. A source wider than the events' localization error (a larger release region) gives a
lumpy map whose lumps clear a small share; a larger share makes fewer of them first-round seeds."""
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
NARROW_SHARE = 0.5
"""Default of ``seed_max_narrow_share``: a seed is removed when more than this share of the
recorded maxima around it were censored as narrow. At 0.5 the test removed 926 of the 1079 seeds
that the kinetics test rejected after the solve in eight V1 sessions (48 of 2918 kept sources,
1.6%), and none of the 1633 injected sources' seeds in 19 ground-truth sets (2026-12-20)."""
_CHUNK = 4096  # events rendered at once


def event_variance(u: np.ndarray, law: tuple[float, float] = STRENGTH_LAW) -> np.ndarray:
    """Return the events' localization variances.

    Parameters
    ----------
    u : ndarray
        The events' strengths.
    law : tuple of float
        Their unit's position error (``StrengthScale.position``).

    Returns
    -------
    ndarray
        Variance of each event's centroid, px², at least ``VARIANCE_FLOOR``.
    """
    floor, c = law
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
        Also return the other maxima above ``MAP_FLOOR`` (not prominent), and which are
        prominent.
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
    merge_px: float = MERGE_PX,
    prominence_share: float = PROMINENCE_SHARE,
    second_round_gain: float | None = None,
    max_narrow_share: float = NARROW_SHARE,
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
        number of trials), ``maxima`` (prominent maxima above it), ``second_round_candidates``
        and ``second_round_seeds`` (:func:`~.residual_seeds.second_round`), ``profile`` (the
        session's single-source profile), ``narrow_removed`` (seeds the narrow test removed)
        and ``seeds``.
    trial_exponent : float
        How the threshold falls with the trials the plan combines (:func:`threshold_at`).
    merge_px : float
        Smallest distance between seeds, px (:func:`merge_seeds`); a second-round candidate
        closer than this to a seed is not tested.
    prominence_share : float
        The smallest prominence of a first-round seed, as a share of its height
        (:func:`map_maxima`).
    second_round_gain : float, optional
        The log-likelihood gain a second-round seed needs (default
        :data:`~.residual_seeds.SECOND_ROUND_GAIN`; infinity: no second round).
    max_narrow_share : float
        A final seed is removed when more than this share of the recorded maxima around it
        were censored as narrow (:func:`narrow_seeds`; 1: off).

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
    from .residual_seeds import SECOND_ROUND_GAIN, second_round

    gain = SECOND_ROUND_GAIN if second_round_gain is None else float(second_round_gain)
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
    thr = threshold_at(threshold, valid.size, trial_exponent)
    var = event_variance(ev["u"])
    # first round: the prominent maxima above the threshold
    rc, height = map_maxima(L, share=prominence_share)
    above = height >= thr
    rc, height = rc[above], height[above]
    n_maxima = int(rc.shape[0])
    rc = mean_shift(rc, ev["pos"], var)
    ok = place_ok(rc, act_im, soma)
    rc, height = rc[ok], height[ok]
    keep = merge_seeds(rc, height, merge_px)
    rc, height = rc[keep].reshape(-1, 2), height[keep]
    # second round: sources where the events are explained worse than a new one would explain them
    exposure = np.zeros(shape)
    for t in valid:
        exposure += coverage[t] * minutes[t]
    round_info: dict = {}
    new_rc, gains = second_round(
        ev["pos"],
        var,
        rc,
        L,
        thr,
        exposure,
        lambda x: place_ok(x, act_im, soma),
        np.isfinite(act_im),
        merge_px,
        gain,
        GRID_STEP,
        round_info,
    )
    if len(new_rc):
        # where the final fit put them: still placeable, and the merge distance from the other seeds
        placeable = place_ok(new_rc, act_im, soma)
        kept: list[int] = []
        for i in np.argsort(-gains, kind="stable"):
            others = np.vstack([rc, new_rc[kept]])
            if placeable[i] and np.min(np.hypot(*(others - new_rc[i]).T)) >= merge_px:
                kept.append(int(i))
        new_rc = new_rc[kept].reshape(-1, 2)
    cells = np.floor((new_rc + 0.5) / GRID_STEP).astype(np.int64)
    cells = np.clip(cells, 0, np.array(L.shape) - 1)
    out_h = np.r_[height, L[cells[:, 0], cells[:, 1]]]
    out_rc = np.vstack([rc, new_rc])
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
            second_round_candidates=round_info.get("second_round_candidates", 0),
            second_round_seeds=int(len(new_rc)),
            profile=round_info.get("profile", {}),
            narrow_removed=int(narrow.sum()),
            seeds=int(seeds.shape[0]),
        )
    return seeds.reshape(-1, 4)
