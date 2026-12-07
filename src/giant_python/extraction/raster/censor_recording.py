"""The localization's shape censor decided on a whole recording (prototype).

With ``censor_scope="recording"`` the localization of each trial-path only
records its strong maxima (:mod:`~giant_python.extraction.raster.censor`:
statistics, centroid, major axis, and each pixel's weight that turns a
maximum's squared filtered value into its share of the calibrated activity
image). The plan stage then

1. pools the records of every trial-path of the recording and calibrates the
   wide rule's thresholds per strength bin on them
   (:func:`pooled_thresholds`): the median plus the normal quantile of
   ``1 - censor_level`` robust SDs of the major-axis moment (and of the
   elongation, major minus minor moment, with ``censor_elongation``) of the
   maxima that pass the narrow rule;
2. maps each path's maxima to its consensus frame and judges every wide
   candidate by the recording's other events around it
   (:func:`decide_path`, with ``censor_pattern``): two sources active at
   once leave point-like events of each source at both ends of the
   candidate's major axis, with few between them, so the candidate is
   censored; a source as large as the candidate leaves its other events
   centred on it, so the candidate is kept; without enough events around
   (or a candidate too short to tell) the width decides;
3. leaves the censored maxima out of each trial's activity image
   (:func:`censored_images`) before the trials are combined and seeded.

The narrow rule (sharper and measured to decay faster than a point event of
the sensor) has fixed thresholds and is applied the same way.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .censor import (
    RULE_NARROW,
    RULE_WIDE,
    _bin_index,
    file_thresholds,
    model_thresholds,
    narrow_flags,
    self_thresholds,
    wide_flags,
)

# events count toward a candidate's pattern within this distance of its
# major axis (px)
PATTERN_PERP_PX = 1.0
# beyond the candidate's ends along the axis (px)
PATTERN_REACH_PX = 1.5
# a half separation shorter than this: two such sources would lie within
# 1.2 px, so a seed between them would be within 0.6 px of both (no seed
# between members) and the test cannot tell their ends from its middle; the
# candidate is kept (px)
PATTERN_MIN_HALF_PX = 0.6
# fewer events centred on a candidate than this: no evidence of one source
PATTERN_MIN_EVENTS = 3

PATTERN_NONE, PATTERN_TWO, PATTERN_ONE, PATTERN_UNCLEAR, PATTERN_SHORT = (
    0,
    1,
    2,
    3,
    4,
)


def read_records(files, scope=None, hashes=None, cut=None) -> list:
    """The censor's records (``*_maxima.npz``) of a path's trials, in order:
    a dict of arrays per trial, None for a trial not kept (``None`` in
    ``files``) or left out of localization (an empty record).

    With ``scope`` every kept trial must have a record made in that scope
    (or an empty one): a missing record, or one of the trial scope (whose
    localization already left its censored maxima out), raises
    ``ValueError`` instead of being read as a trial without events. With
    ``hashes`` (the localization files' settings hashes, by trial) each
    record must carry its localization's hash, and with ``cut`` it must
    hold every maximum from that strength on (made with a cut no higher).
    """
    out = []
    for i, f in enumerate(files):
        if f is None:
            out.append(None)
            continue
        if not Path(f).is_file():
            if scope is not None:
                raise ValueError(
                    f"{Path(f).name} is missing: the recording-scope censor "
                    "needs every kept trial's record; run the localize "
                    "stage with these settings (it redoes such trials)"
                )
            out.append(None)
            continue
        with np.load(f, allow_pickle=False) as z:
            rec = {k: z[k] for k in z.files}
        _check_record(Path(f).name, rec, hashes, i, cut)
        if bool(rec.get("left_out", False)):
            out.append(None)
            continue
        made = str(rec["scope"]) if "scope" in rec else ""
        if scope is not None and made != scope:
            raise ValueError(
                f"{Path(f).name} was made with censor scope "
                f"{made or 'unknown'!r}, not {scope!r}: run the localize "
                "stage with these settings (it redoes such trials)"
            )
        out.append(rec if "u" in rec else None)
    return out


def _check_record(name, rec, hashes, i, cut) -> None:
    """Refuse a record that does not belong to its localization file
    (another settings hash: a localization redone without it, or the
    reverse) or that was cut at a higher strength than the plan needs."""
    again = "run the localize stage with these settings (it redoes it)"
    if hashes is not None:
        made = str(rec["settings_hash"]) if "settings_hash" in rec else None
        if made != hashes[i]:
            raise ValueError(
                f"{name} does not belong to its localization file: {again}"
            )
    if (
        cut is not None
        and not bool(rec.get("left_out", False))
        and not float(rec.get("cut", np.inf)) <= float(cut) + 1e-9
    ):
        raise ValueError(
            f"{name} holds maxima from strength "
            f"{float(rec.get('cut', np.nan)):g} on, not from {float(cut):g}: "
            + again
        )


def pooled_thresholds(records, params) -> dict:
    """Thresholds of the wide rule per strength bin from every record given
    (the recording's trial-paths), and the median moment of point events
    per bin (for the separation a candidate implies).

    Returns
    -------
    dict
        ``edges``, ``thr`` (major-axis moment), ``thr_e`` (elongation, or
        None), ``m_point`` (median moment of the maxima that pass the narrow
        rule, per bin), ``counts`` (maxima per bin), ``n`` (maxima pooled).
    """
    from .localization import CENSOR_U_EDGES

    recs = [r for r in records if r is not None]
    keys = ("u", "m_major", "m_minor", "sharp", "decay")
    if recs:
        a = {
            k: np.concatenate([r[k] for r in recs]).astype(float) for k in keys
        }
    else:
        a = {k: np.zeros(0) for k in keys}
    edges = np.asarray(CENSOR_U_EDGES, float)
    narrow = narrow_flags(a["u"], a, params)
    ok = (~narrow) & (a["u"] >= edges[0]) & np.isfinite(a["m_major"])
    u, m = a["u"][ok], a["m_major"][ok]
    elong = (a["m_major"] - a["m_minor"])[ok]
    thr, counts = self_thresholds(u, m, params, edges)
    # the narrow rule alone needs no thresholds: no model run, no file read
    wide_on = params.censor in ("wide", "both")
    if wide_on and params.censor_calibration == "model":
        t, _ = model_thresholds(
            round(float(params.tau_frames), 6),
            float(params.sigma_px),
            bool(params.surround),
            float(params.censor_level),
        )
        thr = np.asarray(t, float)
    elif wide_on and params.censor_calibration == "file":
        edges_f, thr_f = file_thresholds(params.censor_thresholds, edges)
        if not np.array_equal(edges_f, edges):
            raise ValueError(
                "the recording scope needs the thresholds file's bins to be "
                f"the censor's ({edges.tolist()})"
            )
        thr = thr_f
    thr_e = None
    if params.censor_elongation:
        thr_e, _ = self_thresholds(u, elong, params, edges)
    k = _bin_index(u, edges)
    nb = len(edges) - 1
    m_point = np.full(nb, np.nan)
    for b in range(nb):
        if (k == b).sum():
            m_point[b] = float(np.median(m[k == b]))
    have = np.flatnonzero(np.isfinite(m_point))
    for b in range(nb):
        if not np.isfinite(m_point[b]) and have.size:
            m_point[b] = m_point[have[np.argmin(np.abs(have - b))]]
    return dict(
        edges=edges,
        thr=np.asarray(thr, float),
        thr_e=None if thr_e is None else np.asarray(thr_e, float),
        m_point=m_point,
        counts=counts,
        n=int(ok.sum()),
    )


def to_consensus(warp, shifts, trial: int, rc, iters: int = 30, tol=1e-6):
    """Consensus-frame positions of points ``rc`` (n x 2) of a trial's
    registered image (the warp maps consensus points into the trial). Its
    inverse: the exact inverse of the warp's affine plane (the rigid shift
    when the plane is not invertible), then fixed-point steps through that
    plane's inverse for a patchwise field, until every point maps back
    within ``tol`` px or after ``iters`` steps; a point that does not get
    within 0.01 px is NaN."""
    pos = np.asarray(rc, float).reshape(-1, 2)
    plane = np.asarray(warp.affine[trial], float)
    lin, off = plane[:, :2], plane[:, 2]
    if np.isfinite(plane).all() and abs(np.linalg.det(lin)) > 1e-9:
        inv = np.linalg.inv(lin)
        x = (pos - off[None, :]) @ inv.T
    else:
        inv = np.eye(2)
        x = pos - np.asarray(shifts[trial], float)[None, :]
    err = np.full(len(pos), np.inf)
    for _ in range(iters):
        r, c = warp.coords(trial, x[:, 0], x[:, 1])
        res = pos - np.column_stack([r, c])
        err = np.hypot(res[:, 0], res[:, 1])
        if not np.any(err > tol):
            break
        x = x + res @ inv.T
    else:
        r, c = warp.coords(trial, x[:, 0], x[:, 1])
        res = pos - np.column_stack([r, c])
        err = np.hypot(res[:, 0], res[:, 1])
    x[~(err <= 0.01)] = np.nan
    return x


def _consensus_axes(warp, shifts, trial: int, cen, theta, which):
    """Major axes of maxima ``which`` in the consensus frame: each trial
    axis (angle ``theta``, a unit step in ``(row, col)``) mapped through the
    inverse warp around the maximum's centroid ``cen``, as a unit vector,
    and how much the warp stretches a length along it (NaN where not
    mapped). A rigid warp keeps both; an affine or patchwise one can rotate
    and scale them."""
    n = len(theta)
    axis = np.full((n, 2), np.nan)
    stretch = np.full(n, np.nan)
    if not np.any(which):
        return axis, stretch
    idx = np.flatnonzero(which)
    a = np.column_stack([np.cos(theta[idx]), np.sin(theta[idx])])
    tips = np.vstack([cen[idx] + 0.5 * a, cen[idx] - 0.5 * a])
    ends = to_consensus(warp, shifts, trial, tips)
    d = ends[: idx.size] - ends[idx.size :]
    length = np.hypot(d[:, 0], d[:, 1])
    good = np.isfinite(length) & (length > 0)
    axis[idx[good]] = d[good] / length[good, None]
    stretch[idx[good]] = length[good]
    return axis, stretch


def _pattern(i, pos, axis, h, tree, point_like, usable):
    """The pattern of the events around candidate ``i``: counts of
    point-like events beyond half the half separation on each side of its
    centroid along its major axis, of point-like and of all events within
    it, and the verdict."""
    near = tree.query_ball_point(pos[i], h + PATTERN_REACH_PX)
    near = np.array([j for j in near if j != i and usable[j]], dtype=int)
    if near.size == 0:
        return PATTERN_UNCLEAR, (0, 0, 0, 0)
    d = pos[near] - pos[i]
    t = d @ axis
    perp = np.abs(d[:, 0] * axis[1] - d[:, 1] * axis[0])
    on = perp <= PATTERN_PERP_PX
    pl = point_like[near] & on
    left = int((pl & (t <= -0.5 * h)).sum())
    right = int((pl & (t >= 0.5 * h)).sum())
    mid_pt = int((pl & (np.abs(t) < 0.5 * h)).sum())
    mid_all = int((on & (np.abs(t) < 0.5 * h)).sum())
    counts = (left, right, mid_pt, mid_all)
    if left >= 1 and right >= 1 and left + right >= 2 * mid_pt:
        return PATTERN_TWO, counts
    if mid_all >= PATTERN_MIN_EVENTS and mid_all >= left + right:
        return PATTERN_ONE, counts
    return PATTERN_UNCLEAR, counts


def _verdicts(a, m_pt, pattern, counts, half) -> None:
    """The pattern test of every wide candidate of the path's pooled maxima
    ``a`` (``m_pt``: the point events' median moment at each one's
    strength); fills ``pattern``, ``counts`` and ``half`` in place."""
    usable = np.isfinite(a["cons"]).all(1) & ~a["narrow"]
    point_like = usable & ~a["cand"]
    pos = np.where(np.isfinite(a["cons"]), a["cons"], -1e6)
    tree = cKDTree(pos)
    for i in np.flatnonzero(a["cand"]):
        # the half separation measured in the trial, along the axis as the
        # warp carries it into the consensus frame
        h = float(np.sqrt(max(a["m_major"][i] ** 2 - m_pt[i] ** 2, 0.0)))
        h *= float(a["stretch"][i]) if np.isfinite(a["stretch"][i]) else 1.0
        half[i] = h
        if h < PATTERN_MIN_HALF_PX:
            pattern[i] = PATTERN_SHORT
        elif not (
            np.isfinite(a["cons"][i]).all() and np.isfinite(a["axis"][i]).all()
        ):
            pattern[i] = PATTERN_UNCLEAR  # not mapped: no evidence
        else:
            pattern[i], counts[i] = _pattern(
                i, pos, a["axis"][i], h, tree, point_like, usable
            )


def decide_path(records, warp, shifts, pooled, params) -> dict:
    """The censor's decisions on one path's trials.

    Parameters
    ----------
    records : list of (dict or None)
        The path's records by trial (:func:`read_records`).
    warp : TrialWarp
        The plan's maps from the consensus frame to each trial.
    shifts : ndarray (trials, 2)
        The plan's rigid shifts (start of the inverse map).
    pooled : dict
        :func:`pooled_thresholds` of the recording.
    params : RasterLocalizationParams

    Returns
    -------
    dict
        ``codes``: per trial an int8 array (0 kept, 1 narrow, 2 wide) over
        that trial's recorded maxima (None for a trial without a record or
        not aligned); ``table``: one row per recorded maximum of the path
        (trial, frame, row, col, consensus centroid, strength, statistics,
        candidate, pattern, counts, code), the input of a later clustering.
    """
    narrow_on = params.censor in ("narrow", "both")
    wide_on = params.censor in ("wide", "both")
    edges, thr, thr_e = pooled["edges"], pooled["thr"], pooled["thr_e"]
    rows = []
    for t, rec in enumerate(records):
        if rec is None or not warp.aligned[t]:
            continue
        n = rec["u"].size
        u = rec["u"].astype(float)
        narrow = narrow_flags(u, rec, params)
        cand = (
            wide_flags(u, rec, narrow, params, edges, thr, thr_e)
            if wide_on
            else np.zeros(n, bool)
        )
        cen = np.column_stack(
            [rec["row"] + rec["cen_dr"], rec["col"] + rec["cen_dc"]]
        )
        fin = np.isfinite(cen).all(1)
        cons = np.full((n, 2), np.nan)
        if fin.any():
            cons[fin] = to_consensus(warp, shifts, t, cen[fin])
        theta = rec["theta"].astype(float)
        axis, stretch = _consensus_axes(
            warp, shifts, t, cen, theta, cand & fin & np.isfinite(theta)
        )
        rows.append(
            dict(
                trial=np.full(n, t),
                index=np.arange(n),
                u=u,
                narrow=narrow,
                cand=cand,
                cons=cons,
                theta=theta,
                axis=axis,
                stretch=stretch,
                m_major=rec["m_major"].astype(float),
            )
        )
    if not rows:
        return dict(codes=[None] * len(records), table={})
    a = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    n_all = a["u"].size
    pattern = np.zeros(n_all, np.int8)
    counts = np.zeros((n_all, 4), np.int32)
    half = np.full(n_all, np.nan)
    censor_wide = a["cand"].copy()
    if wide_on and params.censor_pattern and a["cand"].any():
        _verdicts(
            a,
            pooled["m_point"][_bin_index(a["u"], edges)],
            pattern,
            counts,
            half,
        )
        censor_wide &= (pattern != PATTERN_ONE) & (pattern != PATTERN_SHORT)
    code = np.zeros(n_all, np.int8)
    if narrow_on:
        code[a["narrow"]] = RULE_NARROW
    code[censor_wide & (code == 0)] = RULE_WIDE
    codes = [None] * len(records)
    for t in np.unique(a["trial"]):
        sel = a["trial"] == t
        c = np.zeros(records[int(t)]["u"].size, np.int8)
        c[a["index"][sel]] = code[sel]
        codes[int(t)] = c
    table = dict(
        trial=a["trial"].astype(np.int32),
        index=a["index"].astype(np.int32),
        cons_row=a["cons"][:, 0].astype(np.float32),
        cons_col=a["cons"][:, 1].astype(np.float32),
        u=a["u"].astype(np.float32),
        m_major=a["m_major"].astype(np.float32),
        theta=a["theta"].astype(np.float32),
        narrow=a["narrow"],
        candidate=a["cand"],
        half_separation=half.astype(np.float32),
        pattern=pattern,
        n_left=counts[:, 0],
        n_right=counts[:, 1],
        n_mid_point=counts[:, 2],
        n_mid_all=counts[:, 3],
        censored=code,
    )
    return dict(codes=codes, table=table)


def censored_images(act_ims, records, codes) -> np.ndarray:
    """The trials' activity images (``(trials, rows, cols)``, each trial's
    registered frame at the top left) without their censored maxima: a
    censored maximum's squared value times its pixel's weight (from the
    record) is subtracted there."""
    out = np.array(act_ims, dtype=np.float64, copy=True)
    for t, (rec, code) in enumerate(zip(records, codes)):
        if rec is None or code is None or not (code > 0).any():
            continue
        if "weight" not in rec:
            warnings.warn(
                f"trial {t + 1}: record without weights, not censored"
            )
            continue
        gone = np.flatnonzero(code > 0)
        r, c = rec["row"][gone].astype(int), rec["col"][gone].astype(int)
        v2 = rec["value"][gone].astype(np.float64) ** 2
        w = rec["weight"].astype(np.float64)
        inside = (
            (r < w.shape[0])
            & (c < w.shape[1])
            & (r < out.shape[1])
            & (c < out.shape[2])
        )
        r, c, v2 = r[inside], c[inside], v2[inside]
        np.subtract.at(out[t], (r, c), v2 * w[r, c])
    return out
