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
statistics (``"shape"``): their size (the geometric mean of the SDs along
the major and minor axes), their ellipticity as a vector of twice the
major axis' angle in the consensus frame, and their sharpness, each in its
robust SDs over the path's events times ``shape_px``, the pixels one robust
SD counts as.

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
"""

from __future__ import annotations

import numpy as np

CLUSTER_FEATURES = ("position", "shape")
CLUSTER_SELECTIONS = ("eom", "leaf")
# the /censor table's cluster labels besides a cluster's index
NOISE = -1  # an event HDBSCAN leaves out of every cluster
NOT_CLUSTERED = -2  # censored, of a trial not combined, or not mapped
# an event's most weight in the clustering, in min_cluster_size
WEIGHT_CAP = 0.99


def _robust(x: np.ndarray) -> tuple[float, float]:
    """Median and robust SD (1.4826 MAD; the SD when the MAD is 0, 1 when
    both are) of the finite values."""
    v = x[np.isfinite(x)]
    if v.size == 0:
        return 0.0, 1.0
    med = float(np.median(v))
    sd = 1.4826 * float(np.median(np.abs(v - med)))
    if not sd > 0:
        sd = float(np.std(v))
    return med, sd if sd > 0 else 1.0


def _robust_vectors(e: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre (mean) and robust per-component SD of 2-D vectors from their
    distances to the centre (the median distance over its value for an
    isotropic Gaussian, ``sqrt(2 ln 2)`` SDs; the RMS per component when it
    is 0, 1 when both are), so that it does not depend on the vectors'
    directions."""
    v = e[np.isfinite(e).all(1)]
    if v.shape[0] == 0:
        return np.zeros(2), 1.0
    centre = v.mean(0)
    r = np.hypot(*(v - centre).T)
    sd = float(np.median(r)) / np.sqrt(2 * np.log(2))
    if not sd > 0:
        sd = float(np.sqrt(0.5 * np.mean(r**2)))
    return centre, sd if sd > 0 else 1.0


def shape_features(sharp, m_major, m_minor, axis) -> np.ndarray:
    """The events' shape statistics as features before scaling: size
    ``sqrt(m_major * m_minor)``, ellipticity ``(m_major - m_minor) /
    (m_major + m_minor)`` times ``(cos 2a, sin 2a)`` with ``a`` the angle
    of the major axis (``axis``: unit ``(row, col)`` vectors in the
    consensus frame), and sharpness; ``(n, 4)``, NaN where not measured."""
    m_major = np.asarray(m_major, float)
    m_minor = np.asarray(m_minor, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.sqrt(m_major * m_minor)
        ell = (m_major - m_minor) / (m_major + m_minor)
    a = np.arctan2(axis[:, 1], axis[:, 0])
    return np.column_stack(
        [size, ell * np.cos(2 * a), ell * np.sin(2 * a), np.asarray(sharp)]
    )


def scaled_features(pos, shape=None, shape_px=0.5) -> np.ndarray:
    """The clustering's coordinates: the positions (px) and, if given, the
    shape features centred and in robust SDs times ``shape_px``: size and
    sharpness about their medians; the ellipticity vector about its mean,
    both components in one robust SD of the vectors' distances to it, so
    the distances do not depend on the axes' directions. A feature that is
    not measured sits at the centre."""
    if shape is None:
        return np.asarray(pos, float)
    shape = np.asarray(shape, float)
    out = np.empty(shape.shape)
    centre = [_robust(shape[:, k])[0] for k in range(shape.shape[1])]
    sds = [_robust(shape[:, k])[1] for k in range(shape.shape[1])]
    c_e, sd_e = _robust_vectors(shape[:, 1:3])
    centre[1], centre[2] = float(c_e[0]), float(c_e[1])
    sds[1] = sds[2] = sd_e
    for k in range(shape.shape[1]):
        z = (shape[:, k] - centre[k]) / sds[k]
        out[:, k] = np.where(np.isfinite(z), z, 0.0) * shape_px
    return np.column_stack([np.asarray(pos, float), out])


def core_distances(pos: np.ndarray, weight: np.ndarray, need: float):
    """Each event's distance to the nearest events (itself first) whose
    weights add up to ``need`` (infinite when all of them weigh less)."""
    from scipy.spatial import cKDTree

    n = len(pos)
    if n == 0:
        return np.zeros(0)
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


def path_events(censor, table, warp, shifts, valid) -> dict:
    """The path's events for the clustering: the kept recorded maxima of
    the combined trials (``valid``) with a consensus centroid. ``table``
    is :func:`~.censor_recording.decide_path`'s; the shape statistics come
    from the trials' records, the major axes are mapped to the consensus
    frame.

    Returns
    -------
    dict
        ``rows`` (indices into the table), ``pos`` (n, 2), ``u``,
        ``sharp``, ``m_major``, ``m_minor``, ``axis`` (n, 2).
    """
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


def cluster_seeds(events, act_im, soma, p, cut) -> tuple[np.ndarray, dict]:
    """Seeds ``[value, row, col, NaN]`` (zero-based; ``value``: the
    combined activity image at the seed's pixel) from HDBSCAN clusters of
    ``events`` (:func:`path_events`), in decreasing order of their weight,
    and the clustering's information: each event's ``label`` and
    ``weight``, and per cluster its weight, its number of events and the
    cluster whose seed it merged into (``cluster_merged_into``). Weights
    are ``(u / cut)**2`` (capped in the clustering at ``WEIGHT_CAP`` times
    ``hdbscan_min_cluster_size``). A cluster whose centroid rounds into the
    soma mask or onto a pixel without a combined value gives no seed, nor
    one closer than ``p.seed_merge_px`` to a heavier seed (the Gaussian
    seeding's rule against duplicates; its events keep their cluster's
    label, and ``cluster_merged_into`` gives the heavier one's index, -1
    for clusters not merged).

    ``p`` holds ``hdbscan_features``, ``hdbscan_min_cluster_size``,
    ``hdbscan_min_samples``, ``hdbscan_selection``, ``hdbscan_shape_px``,
    ``hdbscan_epsilon_px`` and ``hdbscan_max_core_px``.
    """
    from .alignment import matlab_round

    pos = events["pos"]
    w = (np.asarray(events["u"], float) / float(cut)) ** 2
    shape = None
    if p.hdbscan_features == "shape":
        shape = shape_features(
            events["sharp"],
            events["m_major"],
            events["m_minor"],
            events["axis"],
        )
    x = scaled_features(pos, shape, p.hdbscan_shape_px)
    # no event weighs a cluster alone (see the module's notes)
    wc = np.minimum(w, WEIGHT_CAP * p.hdbscan_min_cluster_size)
    labels = cluster_events(
        x,
        wc,
        p.hdbscan_min_cluster_size,
        p.hdbscan_min_samples,
        p.hdbscan_selection,
        p.hdbscan_epsilon_px,
    )
    # the floor of density: events in sparse places are noise, and a
    # cluster keeps only if its dense events weigh enough
    core = core_distances(pos, wc, p.hdbscan_min_samples)
    labels = np.where(core <= p.hdbscan_max_core_px, labels, NOISE)
    for k in np.unique(labels[labels >= 0]):
        if wc[labels == k].sum() < p.hdbscan_min_cluster_size:
            labels[labels == k] = NOISE
    info = dict(label=labels, weight=w, core_px=core)
    ids = np.unique(labels[labels >= 0])
    if ids.size == 0:
        info.update(
            cluster_weight=np.zeros(0),
            cluster_events=np.zeros(0, np.int64),
            cluster_seeded=np.zeros(0, bool),
            cluster_merged_into=np.zeros(0, np.int64),
        )
        return np.zeros((0, 4)), info
    tot = np.array([w[labels == k].sum() for k in ids])
    cnt = np.array([np.count_nonzero(labels == k) for k in ids])
    cen = np.array(
        [
            (w[labels == k, None] * pos[labels == k]).sum(0) / tot[j]
            for j, k in enumerate(ids)
        ]
    )
    order = np.argsort(-tot, kind="stable")
    tot, cnt, cen = tot[order], cnt[order], cen[order]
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
    # the seeding's rule against duplicates: a cluster whose centroid lies
    # within seed_merge_px of a heavier kept one gives no seed
    merged_into = np.full(len(cen), -1, np.int64)
    merge = float(getattr(p, "seed_merge_px", 0.0))
    if merge > 0:
        for j in np.flatnonzero(keep):
            heavier = np.flatnonzero(keep[:j])
            if heavier.size:
                dist = np.hypot(*(cen[heavier] - cen[j]).T)
                if dist.min() < merge:
                    keep[j] = False
                    merged_into[j] = heavier[np.argmin(dist)]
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
