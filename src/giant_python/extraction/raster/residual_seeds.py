"""The precision map's second round of seeds (residual re-seeding).

The second round adds sources where the events are explained worse than a new source would
explain them.
The first round seeds the precision map's prominent maxima
(:func:`~giant_python.extraction.raster.precision_map.precision_map_seeds`). A source beside a
brighter one often makes no maximum of its own, or only a shoulder, so the second round looks at
the events instead:

1. **The session's single-source profile.** A real source's events form a compact core and a
   wider halo, not one Gaussian: on 27 recordings the core's SD is 0.2-0.4 px and the halo's
   1.2-1.75 px, holding 30-80% of the events (GIAnT-Python speed-up study, 2026-12-23). The
   profile (:func:`session_profile`) is fitted to the median radial profile of the session's
   isolated bright first-round seeds (the median keeps an occasional neighbour from widening
   it); each event's own localization variance widens both parts.
2. **One fit of all sources.** Every first-round seed is a source of that profile with a free
   centre and event count, fitted to all the map's events at once as a Poisson-process mixture by
   EM (:func:`fit_sources`); each event meets the sources within ``RADIUS_PX``. The background is
   local: the events no source takes, blurred by ``BACKGROUND_SIGMA_PX``, never below
   ``BACKGROUND_FLOOR`` of its mean (an event outside the imaged area, or at its edge, would
   otherwise get almost none and an enormous weight).
3. **The score map.** The events, each weighted by 1 / the fitted intensity at it and drawn with
   the profile (:func:`score_map`): where it exceeds 1, a new source would raise the likelihood.
4. **Candidates and their test.** The score map's maxima where the precision map reaches the seed
   threshold, on a placeable pixel and at least the merge distance from every source, are
   candidates. Each gets its log-likelihood gain with the fitted sources held fixed and its
   event count (:func:`source_gain`). Highest gain first, a candidate is a seed when its gain
   reaches the threshold (``seed_second_round_gain``), it takes at least ``MIN_EVENTS`` events,
   its own peak rate on the map reaches the seed threshold (so the second round follows the
   threshold's scaling with the number of trials), and no seed of this round lies within
   ``SUPPRESS_PX``. The new seeds join the fit (each held within ``ANCHOR_PX`` of where it was
   found), which is redone, and the search repeats, ``ROUNDS`` times at most.

Second-round seeds very close to a first-round one (1.5 px or less) are sometimes one elongated
source cut in two; the spot annotation (:mod:`~giant_python.extraction.raster.spots`) labels
such pairs after the solve.

This replaces the shoulder test (GIAnT-Python#160, #169): on long recordings it was most of the
plan stage's time, and it missed sources that make no maximum. On 29 ground-truth plans the
second round finds as many injected sources and adds no false ones on GFP sets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

RADIUS_PX = 5.0
"""An event meets the sources within this distance, px."""
BACKGROUND_SIGMA_PX = 3.0
"""The local background is the events no source takes, blurred by this SD, px."""
BACKGROUND_FLOOR = 0.2
"""The smallest local background, as a share of the mean background density."""
EM_ITERATIONS = 60
"""Most EM iterations of a fit."""
EM_TOLERANCE = 1e-6
"""A fit stops when its log-likelihood changes by less than this per event (1e-7 gave the same
seeds on four real plans, 10-17% slower; 1e-5 moved a few)."""
PAIRS_EVERY = 10
"""The event-source pairs are found again every this many EM iterations."""
ROUNDS = 3
"""Most rounds of the second round's search (each refits after its new seeds)."""
MIN_EVENTS = 5.0
"""Events a second-round seed must take."""
SUPPRESS_PX = 1.5
"""Two seeds of one round are at least this far apart, px."""
ANCHOR_PX = 1.0
"""How far a second-round seed may move from where it was found, px."""
SCORE_CLASSES = 8
"""The score map bins the events in this many classes of localization variance."""
SECOND_ROUND_GAIN = 50.0
"""Default of ``seed_second_round_gain``: the log-likelihood gain a second-round seed needs.
Chosen by eye on whole fields of two sessions (2026-12-23): a conservative threshold."""
DEFAULT_PROFILE = (0.3**2, 1.25**2, 0.3)
"""The single-source profile when a session has too few isolated bright sources to fit it:
typical of real recordings (core SD 0.3 px, halo SD 1.25 px holding 30% of the events)."""
_PROFILE_EDGES = np.arange(0.0, 5.01, 0.25)  # annuli of the radial profile, px
_PROFILE_CORE_PX = 1.5  # a source's own events for the profile: those within this distance
_PROFILE_TIERS = ((6.0, 200), (5.0, 100), (4.0, 50), (3.0, 25))  # (isolation px, core events)
_PROFILE_ENOUGH = 8  # sources at which a tier is used
_PROFILE_FEWEST = 3  # fewer: DEFAULT_PROFILE


@dataclass
class SourceFit:
    """A fit of sources and the local background to the events (:func:`fit_sources`).

    Attributes
    ----------
    centres : ndarray of shape (k, 2)
        The sources' centres, px.
    counts : ndarray of shape (k,)
        Their expected event counts.
    background : float
        The background's expected event count.
    background_map : ndarray
        The background's density per pixel (events / px²).
    intensity : ndarray of shape (n,)
        The fitted intensity at each event (sources and background, events / px²).
    iterations : int
        EM iterations run.
    """

    centres: np.ndarray
    counts: np.ndarray
    background: float
    background_map: np.ndarray
    intensity: np.ndarray
    iterations: int


def profile_density(d2: np.ndarray, var: np.ndarray, profile: tuple) -> np.ndarray:
    """Return a source's event density at squared distance ``d2`` for events of variance ``var``.

    Parameters
    ----------
    d2 : ndarray
        Squared distances from the source's centre, px².
    var : ndarray
        The events' localization variances, px² (broadcast with ``d2``).
    profile : tuple
        (core variance, halo variance, halo share): the core's Gaussian has variance
        ``core + var``, the halo's ``halo + var``.

    Returns
    -------
    ndarray
        The density, per px².
    """
    core, halo, share = profile
    v1, v2 = core + var, halo + var
    return (1 - share) * np.exp(-0.5 * d2 / v1) / (2 * np.pi * v1) + share * np.exp(
        -0.5 * d2 / v2
    ) / (2 * np.pi * v2)


def session_profile(
    pos: np.ndarray, var: np.ndarray, seeds: np.ndarray
) -> tuple[tuple[float, float, float], dict]:
    """Fit the single-source profile to the median radial profile of isolated bright seeds.

    Sources: seeds with no other seed within the isolation distance and enough events within
    1.5 px, the first of ``_PROFILE_TIERS`` that gives ``_PROFILE_ENOUGH`` sources (each
    re-centred on its events there). Each source's events per px² in 0.25-px annuli out to 5 px,
    over its events within 1.5 px; the median over the sources is fitted by least squares with
    the profile (over ten quantiles of the events' variances) plus a constant floor.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    seeds : ndarray of shape (k, 2)
        The first-round seeds, px.

    Returns
    -------
    profile : tuple of float
        (core variance, halo variance, halo share); ``DEFAULT_PROFILE`` with fewer than
        ``_PROFILE_FEWEST`` sources, or when the median profile has no peak (its innermost
        annulus no denser than the annuli 4-5 px out).
    info : dict
        ``sources`` used, and when fitted ``core_px`` and ``halo_px`` (SDs) and ``halo_share``.
    """
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 2)
    area = np.pi * (_PROFILE_EDGES[1:] ** 2 - _PROFILE_EDGES[:-1] ** 2)
    mid = 0.5 * (_PROFILE_EDGES[1:] + _PROFILE_EDGES[:-1])
    prof: list = []
    vs: list = []
    if len(seeds) and len(pos):
        st = cKDTree(seeds)
        tree = cKDTree(pos)
        for iso, need in _PROFILE_TIERS:
            prof, vs = [], []
            for c in seeds:
                if len(st.query_ball_point(c, iso)) > 1:
                    continue
                core = tree.query_ball_point(c, _PROFILE_CORE_PX)
                if len(core) < need:
                    continue
                w = 1 / var[core]
                cc = (pos[core] * w[:, None]).sum(0) / w.sum()
                d = np.hypot(*(pos[tree.query_ball_point(c, _PROFILE_EDGES[-1])] - cc).T)
                prof.append(np.histogram(d, _PROFILE_EDGES)[0] / area / len(core))
                vs.append(var[core])
            if len(prof) >= _PROFILE_ENOUGH:
                break
    if len(prof) < _PROFILE_FEWEST:
        return DEFAULT_PROFILE, {"sources": len(prof)}
    y = np.median(np.array(prof), 0)
    outer = float(y[mid >= 4].mean())
    if not y[0] > max(outer, 0.0):
        # no peak to fit: sparse sources can leave the innermost annulus empty, or below the
        # density 4-5 px out (which also bounds the fit's floor)
        return DEFAULT_PROFILE, {"sources": len(prof)}
    vq = np.quantile(np.concatenate(vs), np.linspace(0.05, 0.95, 10))

    def residual(th: np.ndarray) -> np.ndarray:
        """Return the model's misfit to the median profile, relative to its centre.

        Returns
        -------
        ndarray
            (model - profile) / profile at the centre, per annulus.
        """
        sc, sh, share, amp, floor = th
        dens = np.mean([profile_density(mid**2, v, (sc * sc, sh * sh, share)) for v in vq], 0)
        return (amp * dens + floor - y) / y[0]

    th0 = [0.4, 1.2, 0.3, 1.0, min(max(outer, 1e-6), 0.5 * y[0])]
    res = least_squares(residual, th0, bounds=([0, 0.3, 0, 0, 0], [1.5, 4.0, 0.95, 10, y[0]]))
    sc, sh, share = (float(x) for x in res.x[:3])
    if sh < sc:  # the wider part is the halo
        sc, sh, share = sh, sc, 1 - share
    info = {"sources": len(prof), "core_px": sc, "halo_px": sh, "halo_share": share}
    return (sc * sc, sh * sh, share), info


def _pixels(pos: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return each event's nearest pixel (pixel centres at integers), clipped to the image.

    Returns
    -------
    rows, cols : ndarray of int
        The pixels' indices.
    """
    pr = np.clip(np.floor(pos[:, 0] + 0.5).astype(np.int64), 0, shape[0] - 1)
    pc = np.clip(np.floor(pos[:, 1] + 0.5).astype(np.int64), 0, shape[1] - 1)
    return pr, pc


def fit_sources(
    pos: np.ndarray,
    var: np.ndarray,
    centres: np.ndarray,
    imaged: np.ndarray,
    profile: tuple,
    counts: np.ndarray | None = None,
    start: SourceFit | None = None,
    anchors: np.ndarray | None = None,
) -> SourceFit:
    """Fit sources of the session's profile and a local background to the events by EM.

    The events are a Poisson process whose intensity is the sources' (each its expected count
    times :func:`profile_density`) plus the background, the events that no source takes
    (responsibility-weighted) blurred by ``BACKGROUND_SIGMA_PX`` on the imaged pixels and never
    below ``BACKGROUND_FLOOR`` of its mean density. Each EM step updates the counts, the
    background and the centres (the precision-weighted mean of each source's events); each
    event meets the sources within ``RADIUS_PX``.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    centres : ndarray of shape (k, 2)
        The sources' starting centres, px.
    imaged : ndarray of bool
        The imaged pixels (the background's support).
    profile : tuple
        The single-source profile (:func:`session_profile`).
    counts : ndarray of shape (k,), optional
        Starting counts (default: half the events shared equally).
    start : SourceFit, optional
        A fit to start the background from (its count and map).
    anchors : ndarray of shape (k, 2), optional
        Where each source was found (NaN rows: free): an anchored source stays within
        ``ANCHOR_PX`` of its anchor.

    Returns
    -------
    SourceFit
        The fit; its intensity is that of the returned centres, counts and background (each
        event with the sources within ``RADIUS_PX`` of the returned centres).
    """
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    var = np.asarray(var, dtype=np.float64).ravel()
    n_ev = pos.shape[0]
    mu = np.array(centres, dtype=np.float64).reshape(-1, 2)
    k = mu.shape[0]
    n = np.full(k, 0.5 * n_ev / max(k, 1)) if counts is None else np.array(counts, float)
    im = np.asarray(imaged, bool)
    area = max(float(im.sum()), 1.0)
    pr, pc = _pixels(pos, im.shape)
    norm = ndimage.gaussian_filter(im.astype(np.float64), BACKGROUND_SIGMA_PX, mode="constant")

    def blur(weights: np.ndarray) -> np.ndarray:
        """Return the events' weights binned on their pixels and blurred over the imaged area.

        Returns
        -------
        ndarray
            Density per px² on the imaged pixels, 0 elsewhere.
        """
        h = np.bincount(pr * im.shape[1] + pc, weights, im.size).reshape(im.shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = ndimage.gaussian_filter(h, BACKGROUND_SIGMA_PX, mode="constant") / norm
        return np.where(im, out, 0.0)

    if start is None:
        nb = 0.5 * n_ev
        bgmap = blur(np.full(n_ev, nb / max(n_ev, 1)))
    else:
        nb = float(start.background)
        bgmap = start.background_map.copy()
    tp = cKDTree(pos) if n_ev else None
    src = evi = np.zeros(0, np.int64)
    sc2, sh2, share = profile
    last = -np.inf
    it = 0

    def e_step() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return the pairs' intensities, the events', the background's at them, d², and log L.

        Returns
        -------
        tuple
            lam (per pair), lam0 (per event), lam_bg (per event), d2 (per pair), log-likelihood.
        """
        d2 = ((pos[evi] - mu[src]) ** 2).sum(1)
        lam = n[src] * profile_density(d2, var[evi], profile)
        lam_bg = np.maximum(bgmap[pr, pc], BACKGROUND_FLOOR * nb / area)
        lam0 = np.bincount(evi, lam, n_ev) + lam_bg
        return lam, lam0, lam_bg, d2, float(np.log(lam0).sum() - n.sum() - nb)

    for it in range(EM_ITERATIONS):
        if it % PAIRS_EVERY == 0 and k and n_ev:
            pairs = cKDTree(mu).sparse_distance_matrix(tp, RADIUS_PX, output_type="coo_matrix")
            src, evi = pairs.row.astype(np.int64), pairs.col.astype(np.int64)
        lam, lam0, lam_bg, d2, ll = e_step()
        if abs(ll - last) < EM_TOLERANCE * max(n_ev, 1):
            break
        last = ll
        r = lam / lam0[evi]
        n = np.bincount(src, r, k)
        r0 = lam_bg / lam0
        nb = float(r0.sum())
        bgmap = blur(r0)
        # each source's centre: its events' mean, each weighted by its responsibility times
        # the precision of the profile's part that takes it
        v1, v2 = sc2 + var[evi], sh2 + var[evi]
        g1 = (1 - share) * np.exp(-0.5 * d2 / v1) / (2 * np.pi * v1)
        g2 = share * np.exp(-0.5 * d2 / v2) / (2 * np.pi * v2)
        w = r * (g1 / v1 + g2 / v2) / np.maximum(g1 + g2, 1e-300)
        sw = np.bincount(src, w, k)
        ok = sw > 0
        mu[ok, 0] = np.bincount(src, w * pos[evi, 0], k)[ok] / sw[ok]
        mu[ok, 1] = np.bincount(src, w * pos[evi, 1], k)[ok] / sw[ok]
        if anchors is not None:
            anc = np.flatnonzero(np.isfinite(anchors[:, 0]))
            step = mu[anc] - anchors[anc]
            dist = np.hypot(*step.T)
            far = dist > ANCHOR_PX
            mu[anc[far]] = anchors[anc[far]] + step[far] * (ANCHOR_PX / dist[far])[:, None]
    else:
        it = EM_ITERATIONS
    if k and n_ev:  # the pairs of the returned centres, which may have moved since the last refresh
        pairs = cKDTree(mu).sparse_distance_matrix(tp, RADIUS_PX, output_type="coo_matrix")
        src, evi = pairs.row.astype(np.int64), pairs.col.astype(np.int64)
    _, lam0, _, _, _ = e_step()  # the intensity of the returned parameters
    return SourceFit(mu, n, nb, bgmap, lam0, it + 1 if it < EM_ITERATIONS else it)


def score_map(
    pos: np.ndarray,
    var: np.ndarray,
    intensity: np.ndarray,
    shape: tuple[int, int],
    profile: tuple,
    grid_step: float,
) -> np.ndarray:
    """Return the score map: the events weighted by 1 / the intensity, drawn with the profile.

    The events are binned on the map's grid in ``SCORE_CLASSES`` classes of localization
    variance; each class is blurred once with the profile at its median variance (separable
    Gaussian filters). Where the map exceeds 1, a new source would raise the likelihood.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    intensity : ndarray of shape (n,)
        The fitted intensity at each event (:attr:`SourceFit.intensity`).
    shape : tuple of int
        (rows, cols) of the consensus frame.
    profile : tuple
        The single-source profile.
    grid_step : float
        The map's grid, px.

    Returns
    -------
    ndarray of shape (rows / grid_step, cols / grid_step)
        The score at the grid cells.
    """
    g = int(round(1 / grid_step))
    gh, gw = shape[0] * g, shape[1] * g
    out = np.zeros((gh, gw))
    if len(pos) == 0:
        return out
    ci = np.clip(np.floor((pos[:, 0] + 0.5) / grid_step).astype(np.int64), 0, gh - 1)
    cj = np.clip(np.floor((pos[:, 1] + 0.5) / grid_step).astype(np.int64), 0, gw - 1)
    q = np.quantile(var, np.linspace(0, 1, SCORE_CLASSES + 1))
    cls = np.clip(np.searchsorted(q[1:-1], var, side="right"), 0, SCORE_CLASSES - 1)
    core, halo, share = profile
    w = 1.0 / intensity
    for c in range(SCORE_CLASSES):
        sel = cls == c
        if not sel.any():
            continue
        h = np.bincount(ci[sel] * gw + cj[sel], w[sel], gh * gw).reshape(gh, gw)
        vb = float(np.median(var[sel]))
        for part, s2 in ((1 - share, core), (share, halo)):
            if part > 0:
                sd = np.sqrt(s2 + vb) / grid_step
                out += part * ndimage.gaussian_filter(h, sd, mode="constant", truncate=3.5)
    return out / grid_step**2


def source_gain(
    pos: np.ndarray,
    var: np.ndarray,
    intensity: np.ndarray,
    centre: np.ndarray,
    profile: tuple,
    tree: cKDTree,
) -> tuple[float, float]:
    """Return the log-likelihood gain of a source at ``centre`` with the fitted ones held fixed.

    ``gain(m) = sum_i log(1 + m f(x_i) / lam_i) - m`` over the events within ``RADIUS_PX``,
    with f the profile and lam the fitted intensity, is concave in the source's event count m;
    Newton's method finds its maximum.

    Parameters
    ----------
    pos, var : ndarray
        The events and their localization variances.
    intensity : ndarray of shape (n,)
        The fitted intensity at each event.
    centre : ndarray of shape (2,)
        The new source's centre, px.
    profile : tuple
        The single-source profile.
    tree : cKDTree
        A tree of ``pos``.

    Returns
    -------
    gain : float
        The largest gain (0 when no count raises the likelihood).
    count : float
        The count that gives it.
    """
    idx = np.asarray(tree.query_ball_point(centre, RADIUS_PX), np.int64)
    if idx.size == 0:
        return 0.0, 0.0
    q = profile_density(((pos[idx] - centre) ** 2).sum(1), var[idx], profile) / intensity[idx]
    if q.sum() <= 1.0:  # the gain's slope at m = 0 is sum(q) - 1
        return 0.0, 0.0
    m = 1.0
    for _ in range(60):
        t = 1 + m * q
        slope = (q / t).sum() - 1
        curve = -((q / t) ** 2).sum()
        m_new = m - slope / curve
        if m_new <= 0:
            m_new = m / 2
        if abs(m_new - m) < 1e-6 * max(m, 1):
            m = m_new
            break
        m = m_new
    return float(np.log1p(m * q).sum() - m), float(m)


def second_round(
    pos: np.ndarray,
    var: np.ndarray,
    seeds: np.ndarray,
    L: np.ndarray,
    threshold: float,
    exposure: np.ndarray,
    placeable: object,
    imaged: np.ndarray,
    merge_px: float,
    gain: float = SECOND_ROUND_GAIN,
    grid_step: float = 0.25,
    info: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the second round's seeds (module docstring).

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The precision map's events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    seeds : ndarray of shape (k, 2)
        The first round's seeds, px.
    L : ndarray
        The precision map (events / px² / min) on its grid.
    threshold : float
        The seed threshold of the session, events / px² / min.
    exposure : ndarray
        Each pixel's imaging time, minutes (the map's denominator).
    placeable : callable
        ``placeable(rc)``: which of the points ``rc`` (m, 2) may be seeds (an imaged pixel
        outside the soma).
    imaged : ndarray of bool
        The imaged pixels.
    merge_px : float
        A candidate closer than this to a source is not tested, px.
    gain : float
        The log-likelihood gain a second-round seed needs (infinity: no second round).
    grid_step : float
        The map's grid, px.
    info : dict, optional
        Receives ``second_round_candidates`` (the first search's), ``second_round_seeds``,
        ``profile`` (:func:`session_profile`'s info) and ``second_round_gains``.

    Returns
    -------
    rc : ndarray of shape (m, 2)
        The new seeds, px (where the final fit puts them).
    gains : ndarray of shape (m,)
        Their gains when they were found.
    """
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    var = np.asarray(var, dtype=np.float64).ravel()
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 2)
    none = (np.zeros((0, 2)), np.zeros(0))
    if info is not None:
        info.update(second_round_candidates=0, second_round_seeds=0, second_round_gains=[])
    if gain == np.inf or len(pos) == 0 or len(seeds) == 0:
        return none
    profile, profile_info = session_profile(pos, var, seeds)
    if info is not None:
        info["profile"] = profile_info
    g = int(round(1 / grid_step))
    tree = cKDTree(pos)
    above = np.repeat(np.repeat(np.asarray(imaged, bool), g, 0), g, 1) & (L >= threshold)
    fit = fit_sources(pos, var, seeds, imaged, profile)
    new_gain: list[float] = []
    anchors = np.full((len(seeds), 2), np.nan)
    for rnd in range(ROUNDS):
        S = score_map(pos, var, fit.intensity, imaged.shape, profile, grid_step)
        peaks = (S == ndimage.maximum_filter(S, size=3)) & above & (S > 1.0)
        cand = -0.5 + (np.argwhere(peaks) + 0.5) * grid_step  # cell centres, px
        if len(cand):
            far = cKDTree(fit.centres).query(cand)[0] >= merge_px
            cand = cand[far & np.asarray(placeable(cand), bool)]
        if rnd == 0 and info is not None:
            info["second_round_candidates"] = int(len(cand))
        res = np.zeros((len(cand), 3))  # gain, count, own peak rate
        for i, c in enumerate(cand):
            gi, m = source_gain(pos, var, fit.intensity, c, profile, tree)
            near = tree.query_ball_point(c, 1.0)
            vmed = float(np.median(var[near] if near else var))
            pr, pc = (int(np.floor(x + 0.5)) for x in c)
            ex = exposure[pr, pc]
            # the map draws each event with its variance once more
            peak = float(profile_density(0.0, 2 * vmed, profile))
            res[i] = gi, m, (m * peak / ex if ex > 0 else 0.0)
        accepted: list[int] = []
        for i in np.argsort(-res[:, 0], kind="stable"):
            gi, m, rate = res[i]
            if gi < gain or m < MIN_EVENTS or rate < threshold:
                continue
            if accepted and np.min(np.hypot(*(cand[accepted] - cand[i]).T)) < SUPPRESS_PX:
                continue
            accepted.append(int(i))
        if not accepted:
            break
        new_gain += [float(res[i, 0]) for i in accepted]
        anchors = np.vstack([anchors, cand[accepted]])
        fit = fit_sources(
            pos,
            var,
            np.vstack([fit.centres, cand[accepted]]),
            imaged,
            profile,
            counts=np.r_[fit.counts, res[accepted, 1]],
            start=fit,
            anchors=anchors,
        )
    k = len(seeds)
    rc, gains = fit.centres[k:], np.asarray(new_gain)
    if info is not None:
        info.update(second_round_seeds=int(len(rc)), second_round_gains=[float(x) for x in gains])
    return rc, gains
