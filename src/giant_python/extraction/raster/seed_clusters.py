"""Seeds from clusters of a path's recorded events (``peak_method``
``"hdbscan"``).

The recording-scope censor records every maximum of at least its strength
cut with its centroid and shape statistics, and the plan maps the centroids
to the consensus frame (:func:`~.censor_recording.decide_path`). Here the
kept events of the trials the plan combines are clustered with HDBSCAN
(``fast_hdbscan``), each event weighted by its strength as in the activity
image (its squared strength, in units of the record's cut), and each
cluster becomes a seed at its events' weighted centroid.

Distances are Euclidean in pixels of the consensus frame
(``features="position"``) or in those pixels and the events' shape
(``"shape"``): the log of their size (the geometric mean of the SDs along
the major and minor axes) and their log axis ratio as a vector at twice
the major axis' angle in the consensus frame. A shape difference counts as
the offset of the position that costs two Gaussian footprints the same
overlap (cosine), at the path's reference size ``s`` (the strong events'
median, its true SD through the moments' response to pixel-integrated
Gaussians): ``sqrt(2) s`` px per unit of log size and ``s / sqrt(2)`` px
per unit of each component of the log axis ratio vector, both divided by
the response's slope there (the 3.5 px window shrinks a wide footprint's
moments), times ``shape_scale``. No spread of the events sets the scale,
so the path's noise does not.

Each event's shape is shrunk toward the path's reference by the share of
its variance that the sources' shapes explain, ``s2 / (s2 + n2(u))``: its
measurement noise ``n2(u) = floor**2 + (c / u)**2`` (``SHAPE_NOISE``,
measured on injected sources) and the sources' spread ``s2``, the variance
at which the strong events' residuals over ``sqrt(s2 + n2(u))`` have a
robust SD of 1 (:func:`signal_variance`). Weak events, whose shapes are
mostly noise, cluster by position; where the sources' shapes do not
differ (GFP), every event does. Sharpness is left out: on Gaussian
footprints it ranks as size does (rank correlation -0.97).

HDBSCAN finds clusters relative to their surroundings, also among scattered
events far apart; a floor of density makes them absolute: an event takes
part only if events weighing ``min_samples`` (itself included) lie within
``max_core_px`` of its centroid (in position alone), and a cluster needs
``min_cluster_size`` of such events' weight. HDBSCAN also splits the
dense cloud of one bright source into parts a fraction of a pixel apart;
clusters that split closer than ``epsilon_px`` stay one (its cluster
selection epsilon).

In the clustering (HDBSCAN, the floor and the clusters' least weight) an
event counts at most ``WEIGHT_CAP`` times ``min_cluster_size``, so a cluster
needs two events: fast-hdbscan leaves events heavy enough to be a cluster
alone as noise, and the tight cloud of a bright source fell apart into them.
The clusters' weights and centroids use the full weights.

Weights (``weight``): ``"u2"`` is the squared strength; ``"precision"`` the
inverse variance of an event's centroid, ``floor_px**2 + (c / u)**2`` px²
(measured on injected sources: c about 6, a floor of 0.2-0.4 px from the
registration and the consensus mapping), in units of an event at the cut.
It rises as ``u**2`` for weak events and levels off above ``u = c /
floor_px``, where the centroid is no better than the floor; an event's
contribution to the density at its source's centre is its inverse variance.

Thresholds (``threshold``): ``"fixed"`` uses the sizes above as weights,
the same for every recording length and every place. ``"background"``
tests each cluster against the path's background of events instead, so
that the result does not drift with the number of trials or with the
tissue:

* the background is a rate per pixel (weight and squared weight) in bands
  of the mean image's brightness (noise maxima follow the tissue: on GFP
  recordings about ten times more per pixel on bright dendrites than in the
  dark), from the events outside the accepted clusters (two passes);
* a cluster is kept if the weight of its own and the unclustered events
  within ``test_px`` of its centroid (not a neighbouring cluster's) exceeds
  the background expected there, with
  ``false_per_field`` false clusters expected per path (the weight's tail
  is that of a Poisson number of events of the background's mean weight
  ratio, ``var / mean``, which matches its mean and variance), and if it
  has two events at least. The test counts one test per imaged pixel: a
  cluster sits where its events clump, the best of the overlapping discs
  around it (counted per disc, clumps of weak noise events passed on GFP
  recordings);
* HDBSCAN's sizes are the smallest significant weight in the path's
  dimmest band (at least 2), and the floor of density is not used.

A test of a dip between neighbouring clusters (as WMF resolves maxima) was
tried and left out: close pairs of unequal sources often have no dip, and
it merged a fifth of the injected pair members on GFP.
"""

from __future__ import annotations

import functools

import numpy as np

CLUSTER_FEATURES = ("position", "shape")
CLUSTER_SELECTIONS = ("eom", "leaf")
CLUSTER_WEIGHTS = ("u2", "precision")
CLUSTER_THRESHOLDS = ("fixed", "background")
# brightness bands of the background (quantiles of the imaged pixels)
BRIGHTNESS_BANDS = 10
# the background leaves out the events within test_px plus this of a kept
# cluster's centroid (its weak events' scatter is about 1 px)
EXCLUDE_EXTRA_PX = 1.0
# the /censor table's cluster labels besides a cluster's index
NOISE = -1  # an event HDBSCAN leaves out of every cluster
NOT_CLUSTERED = -2  # censored, of a trial not combined, or not mapped
# an event's most weight in the clustering, in min_cluster_size
WEIGHT_CAP = 0.99
# the shape's measurement noise, (floor, c) of the SD sqrt(floor**2 +
# (c / u)**2) of the log size and of each component of the log axis ratio
# vector at strength u: fitted on isolated injected sources of one
# footprint (sigma 1.33 px) in GFP recordings (10108 events); the injected
# sources in 780125, 885233 and WISC recordings scatter 0.8-1.2 times that
SHAPE_NOISE = dict(size=(0.045, 0.55), axes=(0.09, 1.3))
# events at least this strong give the reference shape and the sources'
# spread (all events when fewer than SHAPE_MIN_STRONG are)
SHAPE_STRONG_U = 15.0
SHAPE_MIN_STRONG = 20
# the least slope of the moments' response used (wide references)
SHAPE_MIN_RESPONSE = 0.25


def shape_features(m_major, m_minor, axis) -> np.ndarray:
    """The events' shape before scaling: the log size ``log sqrt(m_major *
    m_minor)`` and the log axis ratio ``log(m_major / m_minor)`` times
    ``(cos 2a, sin 2a)`` with ``a`` the angle of the major axis (``axis``:
    unit ``(row, col)`` vectors in the consensus frame), so that opposite
    axes agree; ``(n, 3)``, NaN where not measured."""
    m_major = np.asarray(m_major, float)
    m_minor = np.asarray(m_minor, float)
    axis = np.asarray(axis, float).reshape(-1, 2)
    good = (m_major > 0) & (m_minor > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(good, 0.5 * np.log(m_major * m_minor), np.nan)
        h = np.where(good, np.log(m_major / m_minor), np.nan)
    a = np.arctan2(axis[:, 1], axis[:, 0])
    return np.column_stack([g, h * np.cos(2 * a), h * np.sin(2 * a)])


@functools.lru_cache(maxsize=1)
def size_response() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The events' moments on pixel-integrated isotropic Gaussians: their
    SDs (px), the measured size (:func:`~.censor.moment_shapes`' geometric
    mean of the SDs, mean over a 4 x 4 grid of sub-pixel centres) and the
    slope ``d log measured / d log true``. The 3.5 px window flattens it
    for wide footprints (about 0.6 at an SD of 1.4 px, 0.3 at 2 px)."""
    from .censor import moment_shapes

    sig = np.linspace(0.5, 3.0, 26)
    P, c = 11, 5
    sub = (np.arange(5) + 0.5) / 5 - 0.5
    offs = (np.arange(4) + 0.5) / 4 - 0.5
    rr = np.arange(P)[:, None, None, None] + sub[None, None, :, None]
    cc = np.arange(P)[None, :, None, None] + sub[None, None, None, :]
    imgs = []
    for s in sig:
        for dr in offs:
            for dc in offs:
                d2 = (rr - c - dr) ** 2 + (cc - c - dc) ** 2
                imgs.append(np.exp(-d2 / (2 * s * s)).mean((2, 3)))
    m = moment_shapes(np.stack(imgs))
    meas = np.sqrt(m["m_major"] * m["m_minor"]).reshape(sig.size, -1)
    meas = np.maximum.accumulate(meas.mean(1))
    slope = np.gradient(np.log(meas), np.log(sig))
    return sig, meas, slope


def _spread(x: np.ndarray) -> float:
    """Robust SD of the finite values (1.4826 MAD; the SD when the MAD is
    0), 0 for none."""
    v = x[np.isfinite(x)]
    if v.size == 0:
        return 0.0
    sd = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    return sd if sd > 0 else float(np.std(v))


def _vector_spread(e: np.ndarray) -> float:
    """Robust per-component SD of 2-D vectors about their mean, from their
    distances to it (the median distance over its value for an isotropic
    Gaussian, ``sqrt(2 ln 2)`` SDs, so that it does not depend on the
    vectors' directions; the RMS per component when the median is 0), 0
    for none."""
    v = e[np.isfinite(e).all(1)]
    if v.shape[0] == 0:
        return 0.0
    r = np.hypot(*(v - v.mean(0)).T)
    sd = float(np.median(r)) / np.sqrt(2 * np.log(2))
    return sd if sd > 0 else float(np.sqrt(0.5 * np.mean(r**2)))


def signal_variance(x, noise_var, vector=False) -> float:
    """The variance of the sources' values under the events' noise: the
    ``s2`` at which ``(x - centre) / sqrt(s2 + noise_var)`` has a robust SD
    of 1 (:func:`_spread`, or :func:`_vector_spread` per component for 2-D
    ``x``); 0 when the noise alone explains the spread. Unlike the robust
    SD less the median noise, it is not biased by events whose noise
    differs."""
    x = np.asarray(x, float)
    nv = np.asarray(noise_var, float)
    if vector:
        ok = np.isfinite(x).all(1)
        d = x[ok] - x[ok].mean(0)
    else:
        ok = np.isfinite(x)
        d = x[ok] - np.median(x[ok])
    nv = nv[ok]
    if d.shape[0] < 2:
        return 0.0
    spread = _vector_spread if vector else _spread

    def sd(s2):
        """Robust SD of the residuals standardized at ``s2``."""
        z = d / np.sqrt(s2 + nv)[(slice(None),) + (None,) * (d.ndim - 1)]
        return spread(z)

    if sd(0.0) <= 1.0:
        return 0.0
    lo, hi = 0.0, float(spread(d) ** 2)
    while sd(hi) > 1.0:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sd(mid) > 1.0 else (lo, mid)
    return 0.5 * (lo + hi)


def shape_noise(u, which: str) -> np.ndarray:
    """The shape's measurement noise variance at strengths ``u``
    (``which``: ``"size"``, the log size, or ``"axes"``, each component of
    the log axis ratio vector; ``SHAPE_NOISE``)."""
    floor, c = SHAPE_NOISE[which]
    u = np.maximum(np.asarray(u, float), 1e-6)
    return floor**2 + (c / u) ** 2


def shape_coordinates(shape, u, scale=1.0) -> tuple[np.ndarray, dict]:
    """The clustering's shape coordinates (px; ``(n, 3)``) of features
    ``shape`` (:func:`shape_features`) of events of strengths ``u``, and
    the scale's information: the reference size's SD
    (``shape_reference_px``), the moments' slope there
    (``shape_response``) and the sources' spread in log size and per
    component of the log axis ratio (``shape_signal_sd``). See the
    module's notes; an event without a measured shape sits at the
    reference."""
    shape = np.asarray(shape, float).reshape(-1, 3)
    u = np.asarray(u, float).ravel()
    out = np.zeros(shape.shape)
    ok = np.isfinite(shape).all(1)
    strong = ok & (u >= SHAPE_STRONG_U)
    if np.count_nonzero(strong) < SHAPE_MIN_STRONG:
        strong = ok
    info = dict(
        shape_reference_px=np.nan,
        shape_response=np.nan,
        shape_signal_sd=np.full(2, np.nan),
    )
    if not strong.any():
        return out, info
    g0 = float(np.median(shape[strong, 0]))
    v0 = shape[strong, 1:3].mean(0)
    n_g, n_v = shape_noise(u, "size"), shape_noise(u, "axes")
    s2_g = signal_variance(shape[strong, 0], n_g[strong])
    s2_v = signal_variance(shape[strong, 1:3], n_v[strong], vector=True)
    sig, meas, slope = size_response()
    s_ref = float(np.interp(np.exp(g0), meas, sig))
    resp = max(float(np.interp(s_ref, sig, slope)), SHAPE_MIN_RESPONSE)
    k_g = s2_g / (s2_g + n_g)
    k_v = s2_v / (s2_v + n_v)
    px_g = scale * np.sqrt(2.0) * s_ref / resp
    px_v = scale * s_ref / (np.sqrt(2.0) * resp)
    out[ok, 0] = px_g * k_g[ok] * (shape[ok, 0] - g0)
    out[ok, 1:3] = px_v * k_v[ok, None] * (shape[ok, 1:3] - v0)
    info.update(
        shape_reference_px=s_ref,
        shape_response=resp,
        shape_signal_sd=np.sqrt([s2_g, s2_v]),
    )
    return out, info


def core_distances(pos: np.ndarray, weight: np.ndarray, need: float):
    """Each event's distance to the nearest events (itself first) whose
    weights add up to ``need`` (infinite when all of them weigh less)."""
    from scipy.spatial import cKDTree

    n = len(pos)
    if n == 0:
        return np.zeros(0)
    # no event reaches the need: all infinite, without querying every pair
    if float(np.sum(weight)) < need - 1e-9:
        return np.full(n, np.inf)
    k = int(min(n, max(1, np.ceil(need / max(weight.min(), 1e-12)))))
    d, j = cKDTree(pos).query(pos, k=k)
    d, j = d.reshape(n, k), j.reshape(n, k)
    cum = np.cumsum(weight[j], axis=1)
    reach = cum >= need - 1e-9
    first = np.argmax(reach, axis=1)
    out = d[np.arange(n), first]
    out[~reach.any(1)] = np.inf
    return out


def cluster_events(
    x: np.ndarray,
    weight: np.ndarray,
    min_cluster_size: int,
    min_samples: int,
    selection: str = "eom",
    epsilon: float = 0.0,
) -> np.ndarray:
    """HDBSCAN labels of the events (``x``: their coordinates; ``weight``:
    their weights, which count as multiplicities in the core distances and
    cluster sizes; ``epsilon``: clusters that split closer than this stay
    one); -1 for noise. Reproducible."""
    if len(x) < 2:
        return np.full(len(x), NOISE, np.int64)
    try:
        from fast_hdbscan.hdbscan import fast_hdbscan
    except ImportError as e:  # pragma: no cover - environment
        raise ImportError(
            "peak_method='hdbscan' needs the fast-hdbscan package "
            "(pip install fast-hdbscan)"
        ) from e
    labels, _ = fast_hdbscan(
        np.ascontiguousarray(x, dtype=np.float64),
        min_samples=int(min_samples),
        min_cluster_size=int(min_cluster_size),
        cluster_selection_method=selection,
        cluster_selection_epsilon=float(epsilon),
        sample_weights=np.asarray(weight, np.float32),
        reproducible=True,
    )
    return np.asarray(labels, np.int64)


def event_weights(u, cut: float, p) -> np.ndarray:
    """The events' weights in units of an event at the cut: ``(u /
    cut)**2`` (``hdbscan_weight="u2"``) or the inverse variance of the
    centroid, ``floor**2 + (c / u)**2`` (``"precision"``)."""
    u = np.asarray(u, float)
    if getattr(p, "hdbscan_weight", "u2") == "precision":
        c = float(p.hdbscan_precision_c)
        f2 = float(p.hdbscan_precision_floor_px) ** 2
        return (f2 + (c / cut) ** 2) / (f2 + (c / u) ** 2)
    return (u / float(cut)) ** 2


def brightness_bands(bright, n_bands: int = BRIGHTNESS_BANDS) -> np.ndarray:
    """Each pixel's band of brightness: quantiles of the finite pixels of
    ``bright`` (0 the dimmest), -1 where it is not finite."""
    bright = np.asarray(bright, float)
    ok = np.isfinite(bright)
    band = np.full(bright.shape, -1, np.int64)
    if not ok.any():
        return band
    edges = np.quantile(bright[ok], np.linspace(0, 1, n_bands + 1)[1:-1])
    band[ok] = np.searchsorted(edges, bright[ok], side="right")
    return band


def _pixels(pos, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pixels (rows, columns) of positions and which lie on the grid."""
    from .alignment import matlab_round

    pos = np.asarray(pos, float).reshape(-1, 2)
    ok = np.isfinite(pos).all(1)
    rc = np.zeros((len(pos), 2), np.intp)
    rc[ok] = (matlab_round(pos[ok] + 1) - 1).astype(np.intp)
    ok &= (rc[:, 0] >= 0) & (rc[:, 0] < shape[0])
    ok &= (rc[:, 1] >= 0) & (rc[:, 1] < shape[1])
    return rc[:, 0], rc[:, 1], ok


def _disc_offsets(radius: float) -> np.ndarray:
    """Pixel offsets (rows, columns) within ``radius`` of a pixel."""
    k = int(np.floor(radius))
    dr, dc = np.mgrid[-k : k + 1, -k : k + 1]
    m = np.hypot(dr, dc) <= radius + 1e-9
    return np.column_stack([dr[m], dc[m]])


def disc_mask(centres, radius: float, shape) -> np.ndarray:
    """Pixels within ``radius`` of the pixels of any of ``centres``."""
    out = np.zeros(shape, bool)
    r, c, ok = _pixels(centres, shape)
    for dr, dc in _disc_offsets(radius):
        rr, cc = r[ok] + dr, c[ok] + dc
        m = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        out[rr[m], cc[m]] = True
    return out


def background_rates(pos, w, band, use_px, n_bands=BRIGHTNESS_BANDS):
    """The background per pixel of each brightness band: the events'
    weight and squared weight per pixel, from the events on the pixels of
    ``use_px`` (bands without such pixels take the path's rate over them)."""
    r, c, ok = _pixels(pos, band.shape)
    on = np.zeros(len(r), bool)
    on[ok] = use_px[r[ok], c[ok]] & (band[r[ok], c[ok]] >= 0)
    px = np.bincount(band[use_px & (band >= 0)], minlength=n_bands)
    b = band[r[on], c[on]]
    s1 = np.bincount(b, weights=w[on], minlength=n_bands)
    s2 = np.bincount(b, weights=w[on] ** 2, minlength=n_bands)
    total = max(int(px.sum()), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.where(px > 0, s1 / np.maximum(px, 1), s1.sum() / total)
        r2 = np.where(px > 0, s2 / np.maximum(px, 1), s2.sum() / total)
    return r1[:n_bands], r2[:n_bands]


def disc_sums(centres, values_px, radius: float) -> np.ndarray:
    """Sums of a per-pixel map over the pixels within ``radius`` of each
    centre's pixel (0 for centres off the grid); ``values_px`` may stack
    maps on a last axis."""
    v = np.asarray(values_px, float)
    shape = v.shape[:2]
    r, c, ok = _pixels(centres, shape)
    out = np.zeros((len(r),) + v.shape[2:])
    for dr, dc in _disc_offsets(radius):
        rr, cc = r + dr, c + dc
        m = ok & (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        out[m] += v[rr[m], cc[m]]
    return out


def excess_tail(weight, mean, var) -> np.ndarray:
    """``P(W >= weight)`` for a background weight ``W`` of this mean and
    variance: a Poisson number of events of mean ``mean**2 / var``, each of
    weight ``var / mean`` (continuous in the number); 1 where the
    background is empty and nothing is there."""
    from scipy.special import gammainc

    weight, mean, var = np.broadcast_arrays(
        np.asarray(weight, float),
        np.asarray(mean, float),
        np.asarray(var, float),
    )
    out = np.ones(weight.shape)
    pos = (mean > 0) & (var > 0)
    s = np.where(pos, var / np.where(pos, mean, 1), 1.0)
    k = weight / s
    mu = np.where(pos, mean / s, 0.0)
    m = pos & (k > 0)
    out[m] = gammainc(k[m], mu[m])
    # no background: anything is beyond it
    out[~pos & (weight > 0)] = 0.0
    return out


def smallest_significant(mean, var, alpha: float) -> np.ndarray:
    """The smallest weight whose :func:`excess_tail` is at most ``alpha``."""
    mean, var = np.broadcast_arrays(
        np.asarray(mean, float), np.asarray(var, float)
    )
    lo = np.zeros(mean.shape)
    hi = np.maximum(mean, 1.0) * 2 + 10.0 * np.sqrt(np.maximum(var, 1.0))
    while np.any(excess_tail(hi, mean, var) > alpha):
        hi = np.where(excess_tail(hi, mean, var) > alpha, hi * 2, hi)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        big = excess_tail(mid, mean, var) > alpha
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    return hi


def path_events(censor, table, warp, shifts, valid) -> dict:
    """The path's events for the clustering: the kept recorded maxima of
    the combined trials (``valid``) with a consensus centroid, from the
    censor's current cut on (a record made with a lower cut, which the plan
    accepts, gives the same events as one made at this cut). ``table``
    is :func:`~.censor_recording.decide_path`'s; the shape statistics come
    from the trials' records, the major axes are mapped to the consensus
    frame.

    Returns
    -------
    dict
        ``rows`` (indices into the table), ``pos`` (n, 2), ``u``,
        ``sharp``, ``m_major``, ``m_minor``, ``axis`` (n, 2).
    """
    from .censor import censor_cut
    from .censor_recording import _consensus_axes

    n = len(table.get("u", ()))
    empty = dict(
        rows=np.zeros(0, np.int64),
        pos=np.zeros((0, 2)),
        u=np.zeros(0),
        sharp=np.zeros(0),
        m_major=np.zeros(0),
        m_minor=np.zeros(0),
        axis=np.zeros((0, 2)),
    )
    if n == 0:
        return empty
    use = np.isin(table["trial"], np.asarray(valid, int).ravel())
    pos = np.column_stack([table["cons_row"], table["cons_col"]]).astype(float)
    use &= (np.asarray(table["censored"]) == 0) & np.isfinite(pos).all(1)
    use &= np.asarray(table["u"], float) >= censor_cut(censor["params"])
    rows = np.flatnonzero(use)
    if rows.size == 0:
        return empty
    out = {k: np.full(rows.size, np.nan) for k in ("sharp", "m_major")}
    out["m_minor"] = np.full(rows.size, np.nan)
    axis = np.full((rows.size, 2), np.nan)
    trial = np.asarray(table["trial"])[rows]
    index = np.asarray(table["index"])[rows]
    for t in np.unique(trial):
        sel = np.flatnonzero(trial == t)
        rec = censor["records"][int(t)]
        i = index[sel]
        for k in ("sharp", "m_major", "m_minor"):
            out[k][sel] = np.asarray(rec[k], float)[i]
        cen = np.column_stack(
            [
                rec["row"][i] + rec["cen_dr"][i],
                rec["col"][i] + rec["cen_dc"][i],
            ]
        ).astype(float)
        theta = np.asarray(rec["theta"], float)[i]
        ok = np.isfinite(cen).all(1) & np.isfinite(theta)
        axis[sel], _ = _consensus_axes(warp, shifts, int(t), cen, theta, ok)
    return dict(
        rows=rows,
        pos=pos[rows],
        u=np.asarray(table["u"], float)[rows],
        axis=axis,
        **out,
    )


def null_events(censor, warp, shifts, valid) -> dict | None:
    """The bootstrap null's strong maxima of the trials the plan combines
    (``valid``), in the consensus frame: ``pos``, ``u``, ``draws`` (null
    movies per trial) and the record's ``cut``. The censor's narrow rule
    leaves out the maxima it flags, as in the data (its wide rule removes
    hardly any noise maxima), and so are those below the censor's current
    cut (a record made with a lower cut). The rule is applied with the
    current settings (``censor_u``, ``censor_sharp``, ``censor_decay``) to
    the recorded statistics: in the recording scope the sharpness and decay
    thresholds are the plan's, so the flags made in the localization may be
    stale.
    None when a combined trial's record holds no null maxima (localized
    without ``localization_censor_record_null``) or none with their decay
    (recorded before it was kept).
    """
    from .censor import censor_cut, narrow_flags
    from .censor_recording import to_consensus

    params = censor["params"]
    cut = censor_cut(params)
    narrow_on = str(params.censor) in ("narrow", "both")
    pos, u, draws = [], [], set()
    for t in np.asarray(valid, int).ravel():
        rec = censor["records"][int(t)]
        if rec is None or not warp.aligned[int(t)]:
            continue
        if "null_u" not in rec or "null_decay" not in rec:
            return None
        nu = np.asarray(rec["null_u"], float)
        keep = nu >= cut
        if narrow_on:
            stats = {
                k: np.asarray(rec[f"null_{k}"], float)
                for k in ("sharp", "decay")
            }
            keep &= ~narrow_flags(nu, stats, params)
        rc = np.column_stack(
            [
                np.asarray(rec["null_row"], float)
                + np.asarray(rec["null_cen_dr"], float),
                np.asarray(rec["null_col"], float)
                + np.asarray(rec["null_cen_dc"], float),
            ]
        )[keep]
        pos.append(to_consensus(warp, shifts, int(t), rc))
        u.append(np.asarray(rec["null_u"], float)[keep])
        draws.add(int(rec["null_draws"]))
    if len(draws) > 1:
        raise ValueError(f"the trials' nulls differ in draws: {draws}")
    return dict(
        pos=np.concatenate(pos) if pos else np.zeros((0, 2)),
        u=np.concatenate(u) if u else np.zeros(0),
        draws=draws.pop() if draws else 1,
        cut=cut,
    )


def _background_test(pos, w, act_im, bright, p, null=None) -> dict:
    """The background's setting of a path (``hdbscan_threshold=
    "background"``): the brightness bands of the imaged pixels, the events'
    weight and number per pixel, the false-cluster probability per test
    pixel and HDBSCAN's sizes (the smallest significant weight in the
    dimmest band). With ``null`` (:func:`null_events`) the background is
    the null's events per draw; without, every event (a first pass)."""
    imaged = np.isfinite(act_im)
    if bright is None:
        bands, n_bands = np.where(imaged, 0, -1), 1
    else:
        b = np.where(imaged, np.asarray(bright, float), np.nan)
        bands, n_bands = brightness_bands(b), BRIGHTNESS_BANDS
    r, c, ok = _pixels(pos, act_im.shape)
    ok[ok] &= bands[r[ok], c[ok]] >= 0
    disc_px = len(_disc_offsets(p.hdbscan_test_px))
    # a cluster sits where its events clump, the best of the overlapping
    # discs around it: one test per pixel, not per disc
    alpha = float(p.hdbscan_false_per_field) / max(float(imaged.sum()), 1.0)
    rates = None
    if null is not None:
        nw = event_weights(null["u"], null["cut"], p)
        r1, r2 = background_rates(null["pos"], nw, bands, imaged, n_bands)
        r1, r2 = r1 / null["draws"], r2 / null["draws"]
        rates = (r1, r2)
    else:
        r1, r2 = background_rates(pos, w, bands, imaged, n_bands)
    dim = int(np.argmin(np.where(np.isfinite(r1), r1, np.inf)))
    least = float(
        smallest_significant(r1[dim] * disc_px, r2[dim] * disc_px, alpha)
    )
    size = max(2, int(np.ceil(least)))
    return dict(
        imaged=imaged,
        bands=bands,
        n_bands=n_bands,
        alpha=alpha,
        size=size,
        least=least,
        px=(r, c, ok),
        rates=rates,
    )


def _test_sums(bg, w, labels, cen, radius):
    """Per cluster (``labels`` index ``cen``): the weight and number of the
    events within ``radius`` of its centroid's pixel that are its own or in
    no cluster. A neighbour's events are not its evidence: with all events
    counted, a weak cluster beside a stronger one (far enough apart to keep
    both seeds) passed on the stronger one's events."""
    r, c, ok = bg["px"]
    unclustered = ok & (labels < 0)
    noise_w = np.zeros(bg["imaged"].shape)
    noise_n = np.zeros(bg["imaged"].shape)
    np.add.at(noise_w, (r[unclustered], c[unclustered]), w[unclustered])
    np.add.at(noise_n, (r[unclustered], c[unclustered]), 1.0)
    tw, tn = disc_sums(cen, np.stack([noise_w, noise_n], -1), radius).T
    cr, cc, cok = _pixels(cen, bg["imaged"].shape)
    own = np.flatnonzero(ok & (labels >= 0))
    k = labels[own]
    near = cok[k] & (
        np.hypot(r[own] - cr[k], c[own] - cc[k]) <= radius + 1e-9
    )
    tw += np.bincount(k[near], w[own[near]], minlength=len(cen))
    tn += np.bincount(k[near], minlength=len(cen))
    return tw, tn


def _accept(bg, pos, w, labels, cen, p, use_px):
    """Per cluster: the weight and number of its own and the unclustered
    events within ``test_px`` of its centroid (:func:`_test_sums`), the
    background's mean and variance there (the null's rates, else those of
    the events on ``use_px``) and the tail probability."""
    if bg["rates"] is not None:
        r1, r2 = bg["rates"]
    else:
        r1, r2 = background_rates(pos, w, bg["bands"], use_px, bg["n_bands"])
    band = bg["bands"]
    rate1 = np.where(band >= 0, r1[np.maximum(band, 0)], 0.0)
    rate2 = np.where(band >= 0, r2[np.maximum(band, 0)], 0.0)
    mean, var = disc_sums(
        cen, np.stack([rate1, rate2], -1), p.hdbscan_test_px
    ).T
    tw, tn = _test_sums(bg, w, labels, cen, p.hdbscan_test_px)
    tail = excess_tail(tw, mean, var)
    return tw, tn, mean, var, tail


def _empty_info(info, background):
    """``info`` of a path without clusters."""
    info.update(
        cluster_weight=np.zeros(0),
        cluster_events=np.zeros(0, np.int64),
        cluster_seeded=np.zeros(0, bool),
        cluster_merged_into=np.zeros(0, np.int64),
    )
    if background:
        for k in (
            "cluster_test_weight",
            "cluster_test_events",
            "cluster_background",
            "cluster_background_var",
            "cluster_tail",
        ):
            info[k] = np.zeros(0)
        info["cluster_accepted"] = np.zeros(0, bool)
    return info


def _background_keep(bg, pos, w, labels, cen, keep, p):
    """The background test of the clusters (``keep`` updated; ``labels``
    index ``cen``): the first pass's background from every event, the
    second's from those outside the clusters that passed the first. Returns
    the per-cluster information."""
    tw, tn, mean, var, tail = _accept(bg, pos, w, labels, cen, p, bg["imaged"])
    if bg["rates"] is None:  # the events' own background: a second pass
        passed = (tail <= bg["alpha"]) & (tn >= 2)
        out_px = bg["imaged"] & ~disc_mask(
            cen[passed],
            p.hdbscan_test_px + EXCLUDE_EXTRA_PX,
            bg["imaged"].shape,
        )
        tw, tn, mean, var, tail = _accept(bg, pos, w, labels, cen, p, out_px)
    accepted = (tail <= bg["alpha"]) & (tn >= 2)
    keep &= accepted
    return dict(
        cluster_test_weight=tw,
        cluster_test_events=tn,
        cluster_background=mean,
        cluster_background_var=var,
        cluster_tail=tail,
        cluster_accepted=accepted,
    )


def _merge_close(cen, keep, merged_into, merge) -> None:
    """The seeding's rule against duplicates: a kept cluster whose centroid
    lies within ``merge`` px of a heavier kept one gives no seed (``keep``
    and ``merged_into`` updated)."""
    if not float(merge) > 0:
        return
    for j in np.flatnonzero(keep):
        heavier = np.flatnonzero(keep[:j])
        if heavier.size:
            dist = np.hypot(*(cen[heavier] - cen[j]).T)
            if dist.min() < float(merge):
                keep[j] = False
                merged_into[j] = heavier[np.argmin(dist)]


def _core_centroids(pos, w, labels, ids, cen, radius, steps=5):
    """The clusters' centroids from their own events within ``radius`` of
    the centroid (a few mean-shift steps from the members' centroid): without
    the floor of density a cluster also takes in the scattered events
    around it, which would pull its centroid away from its source."""
    out = cen.copy()
    for j, k in enumerate(ids):
        m = labels == k
        p_k, w_k = pos[m], w[m]
        c = out[j]
        for _ in range(steps):
            near = np.hypot(*(p_k - c).T) <= radius
            if not near.any():
                break
            new = (w_k[near, None] * p_k[near]).sum(0) / w_k[near].sum()
            if np.hypot(*(new - c)) < 1e-3:
                c = new
                break
            c = new
        out[j] = c
    return out


def cluster_seeds(
    events, act_im, soma, p, cut, bright=None, null=None
) -> tuple[np.ndarray, dict]:
    """Seeds ``[value, row, col, NaN]`` (zero-based; ``value``: the
    combined activity image at the seed's pixel) from HDBSCAN clusters of
    ``events`` (:func:`path_events`), in decreasing order of their weight,
    and the clustering's information: each event's ``label`` and
    ``weight``, and per cluster its weight, its number of events and the
    cluster whose seed it merged into (``cluster_merged_into``). Weights
    are :func:`event_weights` (capped in the clustering at ``WEIGHT_CAP``
    times the min cluster size). A cluster whose centroid rounds into the
    soma mask or onto a pixel without a combined value gives no seed, nor
    one closer than ``p.seed_merge_px`` to a heavier seed (the Gaussian
    seeding's rule against duplicates; its events keep their cluster's
    label, and ``cluster_merged_into`` gives the heavier one's index, -1
    for clusters not merged).

    With ``hdbscan_threshold="background"`` (see the module's notes) the
    clusters are tested against the background, by bands of ``bright``
    (the path's mean image; None: one band): the bootstrap null's events
    (``null``, :func:`null_events`), or without them the events outside
    the clusters (a prototype: on real recordings that is mostly real
    activity, a surround), and ``info`` adds the sizes
    used and per cluster the test's weight and events, the background's
    mean and variance there, the tail probability and whether it passed
    (``cluster_accepted``).

    ``p`` holds the ``hdbscan_*`` settings of
    :class:`~giant_python.extraction.raster.plan.PlanParams`.
    """
    from .alignment import matlab_round

    pos = np.asarray(events["pos"], float).reshape(-1, 2)
    w = event_weights(events["u"], cut, p)
    info = dict(weight=w)
    x = pos
    if p.hdbscan_features == "shape":
        shape = shape_features(
            events["m_major"], events["m_minor"], events["axis"]
        )
        xs, shape_info = shape_coordinates(
            shape, events["u"], p.hdbscan_shape_scale
        )
        x = np.column_stack([pos, xs])
        info.update(shape_info)
    background = getattr(p, "hdbscan_threshold", "fixed") == "background"
    if background:
        bg = _background_test(pos, w, act_im, bright, p, null)
        mcs = ms = bg["size"]
        info.update(
            min_cluster_size=mcs,
            min_samples=ms,
            least_significant=bg["least"],
            false_alpha=bg["alpha"],
        )
    else:
        mcs, ms = p.hdbscan_min_cluster_size, p.hdbscan_min_samples
    # no event weighs a cluster alone (see the module's notes)
    wc = np.minimum(w, WEIGHT_CAP * mcs)
    labels = cluster_events(
        x, wc, mcs, ms, p.hdbscan_selection, p.hdbscan_epsilon_px
    )
    if not background:
        # the floor of density: events in sparse places are noise, and a
        # cluster keeps only if its dense events weigh enough
        core = core_distances(pos, wc, ms)
        labels = np.where(core <= p.hdbscan_max_core_px, labels, NOISE)
        for k in np.unique(labels[labels >= 0]):
            if wc[labels == k].sum() < mcs:
                labels[labels == k] = NOISE
        info["core_px"] = core
    info["label"] = labels
    ids = np.unique(labels[labels >= 0])
    if ids.size == 0:
        return np.zeros((0, 4)), _empty_info(info, background)
    tot = np.array([w[labels == k].sum() for k in ids])
    cnt = np.array([np.count_nonzero(labels == k) for k in ids])
    cen = np.array(
        [
            (w[labels == k, None] * pos[labels == k]).sum(0) / tot[j]
            for j, k in enumerate(ids)
        ]
    )
    # the background test is made at the members' centroid (a centroid
    # moved to the densest place would pick noise clumps' best spot); the
    # seed goes to the cluster's core
    cen_test = cen
    if background:
        cen = _core_centroids(pos, w, labels, ids, cen, p.hdbscan_test_px)
    order = np.argsort(-tot, kind="stable")
    tot, cnt, cen = tot[order], cnt[order], cen[order]
    cen_test = cen_test[order]
    # labels as indices of the clusters in that order
    rank = np.empty(ids.size, np.int64)
    rank[order] = np.arange(ids.size)
    pos_of = np.full(int(ids.max()) + 1, NOISE, np.int64)
    pos_of[ids] = rank
    labels = np.where(labels >= 0, pos_of[np.maximum(labels, 0)], labels)
    info["label"] = labels
    shape2 = act_im.shape
    rr, cc = (matlab_round(cen + 1).astype(np.intp) - 1).T
    inside = (rr >= 0) & (rr < shape2[0]) & (cc >= 0) & (cc < shape2[1])
    keep = inside.copy()
    keep[inside] = np.isfinite(act_im[rr[inside], cc[inside]])
    if soma is not None:
        keep[keep] &= ~soma[rr[keep], cc[keep]]
    merged_into = np.full(len(cen), -1, np.int64)
    if background:
        info.update(_background_keep(bg, pos, w, labels, cen_test, keep, p))
    _merge_close(cen, keep, merged_into, getattr(p, "seed_merge_px", 0.0))
    info.update(
        cluster_weight=tot,
        cluster_events=cnt,
        cluster_seeded=keep,
        cluster_merged_into=merged_into,
    )
    value = np.zeros(len(cen))
    value[keep] = act_im[rr[keep], cc[keep]]
    seeds = np.column_stack((value, cen, np.full(len(cen), np.nan)))[keep]
    return seeds, info
