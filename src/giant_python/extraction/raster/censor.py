"""Shape censor of SILo's localization (prototype, local test of 2026-12-05).

The localization adds the squared filtered value of every maximum in space
and time to its pixel (:func:`~giant_python.extraction.raster.localization.
activity_score_tiled`). With ``RasterLocalizationParams.censor`` set, every
maximum of at least the strength cut (``u``: the filtered value in robust SDs
of the trial's filtered movie) gets shape statistics from the movie minus its
baseline around it (:func:`event_statistics`), and a rule may leave it out of
the sum:

* narrow: sharper in space (:func:`event_statistics` ``sharp``) and faster in
  time (``decay``) than a point event of the sensor can be, such as single
  large photon pulses;
* wide: a second moment along the major axis (``m_major``) above the
  threshold of its strength bin, which a point event exceeds with
  probability ``censor_level``: suspected events of two sources at once.

The thresholds of the wide rule come from the trial's own strong maxima that
pass the narrow rule (``"self"``), from a point source in white noise
(``"model"``, :func:`model_thresholds`) or from a file (``"file"``). The
bootstrap null's movies get the trial's rule, scale and thresholds
(:func:`null_state`). The record of every strong maximum is returned in the
censor state (:func:`apply_censor`), the input of a later clustering.
"""

from __future__ import annotations

import functools
import json
import warnings
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

from .event_strength import SCALES, looks_per_frame, on_a_flank, strength, time_response

if TYPE_CHECKING:
    from .localization import RasterLocalizationParams

RULE_NONE, RULE_NARROW, RULE_WIDE = 0, 1, 2
# the statistics of each strong maximum (event_statistics)
STAT_KEYS = (
    "amp",
    "sharp",
    "decay",
    "m_major",
    "m_minor",
    "offset",
    "cen_dr",
    "cen_dc",
    "theta",
)


def keep_own_maxima(
    listed: list,
    s0: int,
    t0: int,
    rect: tuple[int, int, int, int],
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the positive maxima of one tile at its own valid pixels, in frame coordinates.

    ``listed`` holds what :func:`~giant_python.extraction.raster.
    localization._score_maxima` collected on the tile's part, whose first
    row and column are ``s0`` and ``t0`` of the frame; ``rect`` is the
    tile's own rectangle ``(r0, r1, c0, c1)``.

    Returns
    -------
    tuple of ndarray
        ``(frames, rows, cols, values)``.
    """
    r0, r1, c0, c1 = rect
    if not listed:
        z = np.zeros(0, np.int64)
        return z, z, z, np.zeros(0, np.float32)
    f = np.concatenate([x[0] for x in listed]).astype(np.int64)
    r = np.concatenate([x[1] for x in listed]).astype(np.int64) + s0
    c = np.concatenate([x[2] for x in listed]).astype(np.int64) + t0
    v = np.concatenate([x[3] for x in listed]).astype(np.float32)
    keep = (r >= r0) & (r < r1) & (c >= c0) & (c < c1)
    f, r, c, v = f[keep], r[keep], c[keep], v[keep]
    keep = valid[r, c]
    return f[keep], r[keep], c[keep], v[keep]


def robust_sd(x: np.ndarray) -> float:
    """Return 1.4826 x the median absolute deviation (1 when undefined).

    Parameters
    ----------
    x : ndarray
        The values.

    Returns
    -------
    float
        The robust SD.
    """
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return 1.0
    s = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    return s if s > 0 else 1.0


def event_windows(
    tau_frames: float, strength_scale: str = "calibrated"
) -> tuple[int, int, int]:
    """Return the frames after a maximum that show its event.

    The localization's filter weights an event's frames by the sensor's decay, so an image of the
    first ``tau`` of them holds nearly all it saw (99% of the best signal over noise); the decay
    shows in as many frames half an image later. A fast sensor keeps two frames each.

    Parameters
    ----------
    tau_frames : float
        The sensor's decay, frames.
    strength_scale : str
        The unit of the events' strengths. With ``'sd'``, the seeding of before December 2026,
        every sensor has two frames each.

    Returns
    -------
    tuple of int
        The number of frames of the event's image (from the maximum's own frame), and the first
        frame of the decay's window and the one after its last.
    """
    n = 2 if strength_scale == "sd" else max(2, round(float(tau_frames)))
    late = (3 * n + 1) // 2
    return n, late, late + n


def gather_stacks(
    f: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    y_raw: np.ndarray,
    scale: np.ndarray,
    nan_v: np.ndarray,
    valid: np.ndarray,
    half: int,
    n_frames: int = 5,
) -> np.ndarray:
    """Gather the movie minus its baseline around each maximum.

    The movie minus its baseline is ``y_raw * scale`` (frames x valid pixels); each stack holds
    frames ``f .. f + n_frames - 1`` and the ``(2 half + 1)``-pixel square around the maximum.

    Returns
    -------
    ndarray of float32, shape (n, n_frames, P, P)
        The stacks, NaN where not imaged.
    """
    n_t = y_raw.shape[0]
    rows, cols = valid.shape
    index = np.full(valid.shape, -1, np.int64)
    index[valid] = np.arange(int(valid.sum()))
    d = np.arange(-half, half + 1)
    rr = r[:, None, None] + d[None, :, None]
    cc = c[:, None, None] + d[None, None, :]
    inside = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
    idx = np.where(
        inside, index[np.clip(rr, 0, rows - 1), np.clip(cc, 0, cols - 1)], -1
    )
    fr = f[:, None] + np.arange(n_frames)[None, :]
    okf = fr < n_t
    fr = np.minimum(fr, n_t - 1)
    P = 2 * half + 1
    out = np.full((f.size, n_frames, P, P), np.nan, np.float32)
    flat = idx.reshape(f.size, -1)
    okp = flat >= 0
    col = np.where(okp, flat, 0)
    for k in range(n_frames):
        rowsel = fr[:, k][:, None]
        vals = y_raw[rowsel, col] * scale[rowsel, col]
        bad = ~okp | nan_v[rowsel, col] | ~okf[:, k][:, None]
        vals = np.where(bad, np.nan, vals)
        out[:, k] = vals.reshape(f.size, P, P)
    return out


def _nanmean(x: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    """Return ``np.nanmean`` without the warning for all-NaN slices.

    Parameters
    ----------
    x : ndarray
        The values.
    axis : int or tuple of int
        The axes to average over.

    Returns
    -------
    ndarray
        The mean, NaN for all-NaN slices.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def image_moments(
    img: np.ndarray, radius: float = 3.5, background: str = "zero"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the second moments of event images ``(n, P, P)`` about their centroid.

    Parameters
    ----------
    img : ndarray of shape (n, P, P)
        The event images.
    radius : float
        As :func:`moment_shapes`.
    background : str
        As :func:`moment_shapes`.

    Returns
    -------
    tuple of ndarray
        ``m_major, m_minor, offset`` of :func:`moment_shapes`.
    """
    m = moment_shapes(img, radius, background)
    return m["m_major"], m["m_minor"], m["offset"]


def moment_shapes(img: np.ndarray, radius: float = 3.5, background: str = "zero") -> dict:
    """Return the second moments of event images ``(n, P, P)`` about their centroid.

    The weights are the image above its background (``"zero"``: the movie
    minus its baseline is already centred; ``"annulus"``: the median of the
    pixels 3.5 to 5 px from the centre), clipped at 0, within ``radius`` of
    the centre pixel; the centroid of those weights is found, and the
    moments are taken within ``radius`` of it.

    Returns
    -------
    dict of ndarray (n,)
        ``m_major``, ``m_minor``: SD along the major and minor axes (px);
        ``offset``: the centroid's distance from the centre pixel;
        ``dr``, ``dc``: the centroid's offset from it in rows and columns;
        ``theta``: the major axis' angle from the row axis toward the
        column axis (radians; the axis is ``(cos theta, sin theta)`` in
        ``(row, col)``).
    """
    n, P, _ = img.shape
    ctr = (P - 1) / 2.0
    rr, cc = np.mgrid[:P, :P].astype(np.float64)
    d0 = np.hypot(rr - ctr, cc - ctr)
    x = img.astype(np.float64)
    fin = np.isfinite(x)
    if background == "annulus":
        ring = (d0 > 3.5) & (d0 <= 5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = np.nanmedian(np.where(ring[None], x, np.nan), axis=(1, 2))
        b = np.nan_to_num(b)[:, None, None]
    else:
        b = 0.0
    w = np.where(fin & (d0 <= radius)[None], np.clip(x - b, 0, None), 0.0)
    sw = w.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        mr = (w * rr).sum((1, 2)) / sw
        mc = (w * cc).sum((1, 2)) / sw
    mr = np.where(sw > 0, mr, ctr)
    mc = np.where(sw > 0, mc, ctr)
    d1 = np.hypot(rr[None] - mr[:, None, None], cc[None] - mc[:, None, None])
    w = np.where(fin & (d1 <= radius), np.clip(x - b, 0, None), 0.0)
    sw = w.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        mr = (w * rr).sum((1, 2)) / sw
        mc = (w * cc).sum((1, 2)) / sw
        dr = rr[None] - mr[:, None, None]
        dc = cc[None] - mc[:, None, None]
        vr = (w * dr * dr).sum((1, 2)) / sw
        vc = (w * dc * dc).sum((1, 2)) / sw
        vrc = (w * dr * dc).sum((1, 2)) / sw
    half_tr = 0.5 * (vr + vc)
    det = vr * vc - vrc * vrc
    disc = np.sqrt(np.fmax(half_tr * half_tr - det, 0.0))
    major = np.sqrt(np.fmax(half_tr + disc, 0.0))
    minor = np.sqrt(np.fmax(half_tr - disc, 0.0))
    theta = 0.5 * np.arctan2(2.0 * vrc, vr - vc)
    bad = ~(sw > 0)
    out = dict(
        m_major=major,
        m_minor=minor,
        offset=np.hypot(mr - ctr, mc - ctr),
        dr=mr - ctr,
        dc=mc - ctr,
        theta=theta,
    )
    for v in out.values():
        v[bad] = np.nan
    return out


def event_statistics(
    stack: np.ndarray, sigma_px: float, windows: tuple[int, int, int] = (2, 3, 5)
) -> dict:
    """Return shape statistics of the events at maxima, from the movie minus its baseline.

    ``stack`` is ``(n, frames, P, P)``: the frames from the maximum's on, the maximum at the
    centre pixel, NaN not imaged. ``windows`` (:func:`event_windows`) gives the frames of the
    event's image, their mean, and those that show its decay.

    Returns
    -------
    dict of ndarray (n,)
        ``amp``: amplitude of a Gaussian of ``sigma_px`` at the centre pixel
        (least squares within 3.5 px, no background); ``sharp``: the centre
        pixel minus the mean of its 8 neighbours, over ``amp`` (DAOFIND's
        sharpness: about 0.3 for a point event of width 1.33 px at a pixel
        centre, 1 / sum(g^2) for one bright pixel); ``decay``: the centre
        3 x 3 mean of the decay's frames over that of the image's, on the
        pixels imaged in all of them (the sensor's decay keeps about a
        quarter to a half; NaN when the centre pixel is not: a ratio from
        part of the frames is biased, e.g. toward fast when an early one
        of the decay's is missing);
        ``m_major``, ``m_minor``, ``offset``: :func:`moment_shapes`;
        ``cen_dr``, ``cen_dc``: the centroid's offset from the maximum's
        pixel; ``theta``: the major axis' angle.
    """
    n, _, P, _ = stack.shape
    c = P // 2
    n_image, late0, late1 = windows
    img = _nanmean(stack[:, :n_image], 1)
    rr, cc = np.mgrid[:P, :P].astype(np.float64)
    d0 = np.hypot(rr - c, cc - c)
    g = np.exp(-(d0**2) / (2.0 * sigma_px**2))
    inr = d0 <= 3.5
    fin = np.isfinite(img) & inr[None]
    x = np.where(fin, img, 0.0).astype(np.float64)
    gg = np.where(fin, g[None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = (gg * x).sum((1, 2)) / (gg * gg).sum((1, 2))
        ring = img[:, c - 1 : c + 2, c - 1 : c + 2].astype(np.float64).copy()
        ring[:, 1, 1] = np.nan
        sharp = (img[:, c, c] - _nanmean(ring, (1, 2))) / amp
        core = stack[:, [*range(n_image), *range(late0, late1)], c - 1 : c + 2, c - 1 : c + 2]
        seen = np.isfinite(core).all(1)  # imaged in all of these frames
        x4 = np.where(seen[:, None], core, 0.0).astype(np.float64)
        now = x4[:, :n_image].sum((1, 2, 3))
        late = x4[:, n_image:].sum((1, 2, 3))
        decay = np.where((now > 0) & seen[:, 1, 1], late / now, np.nan)
    sharp = np.where(amp > 0, sharp, np.nan)
    m = moment_shapes(img)
    return dict(
        amp=amp.astype(np.float32),
        sharp=sharp.astype(np.float32),
        decay=decay.astype(np.float32),
        m_major=m["m_major"].astype(np.float32),
        m_minor=m["m_minor"].astype(np.float32),
        offset=m["offset"].astype(np.float32),
        cen_dr=m["dr"].astype(np.float32),
        cen_dc=m["dc"].astype(np.float32),
        theta=m["theta"].astype(np.float32),
    )


def narrow_flags(u: np.ndarray, st: dict, params: RasterLocalizationParams) -> np.ndarray:
    """Apply the narrow rule to maxima of strengths ``u`` and statistics ``st``.

    A maximum whose decay ratio is missing (at a trial's end or next to frames without data)
    is not judged fast.

    Returns
    -------
    ndarray of bool
        True for a maximum of at least ``censor_u``, sharper than ``censor_sharp`` and
        measured to decay faster than ``censor_decay``.
    """
    return (
        (u >= params.censor_u)
        & (st["sharp"] > params.censor_sharp)
        & (st["decay"] < params.censor_decay)
    )


def _bin_index(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return the strength bin of each ``u``.

    Parameters
    ----------
    u : ndarray
        The strengths.
    edges : ndarray
        The bins' edges.

    Returns
    -------
    ndarray of int
        The bins; values beyond the edges go to the outer bins.
    """
    return np.clip(
        np.searchsorted(edges, u, side="right") - 1, 0, len(edges) - 2
    )


def self_thresholds(
    u: np.ndarray, m_major: np.ndarray, params: RasterLocalizationParams, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate the wide rule's thresholds per strength bin on the maxima given.

    Returns
    -------
    thresholds : ndarray
        Per bin, the median plus z(1 - level) robust SDs of the major-axis moment; bins with
        fewer than the minimum take the nearest bin's threshold (``inf``: none has enough).
    counts : ndarray of int
        The maxima per bin.
    """
    from .localization import _CENSOR_MIN_BIN

    z = float(norm.ppf(1.0 - params.censor_level))
    k = _bin_index(u, edges)
    nb = len(edges) - 1
    thr = np.full(nb, np.nan)
    count = np.zeros(nb, int)
    for b in range(nb):
        m = m_major[(k == b) & np.isfinite(m_major)]
        count[b] = m.size
        if m.size >= _CENSOR_MIN_BIN:
            # robust_sd's fallback (1, for the strength scale) would switch
            # the rule off in a bin whose moments have no MAD: use their SD
            med = float(np.median(m))
            spread = 1.4826 * float(np.median(np.abs(m - med)))
            if not spread > 0:
                spread = float(np.std(m))
            thr[b] = med + z * spread
    have = np.flatnonzero(np.isfinite(thr))
    if have.size == 0:
        return np.full(nb, np.inf), count
    for b in range(nb):
        if not np.isfinite(thr[b]):
            thr[b] = thr[have[np.argmin(np.abs(have - b))]]
    return thr, count


@functools.lru_cache(maxsize=16)
def model_thresholds(
    tau_frames: float,
    sigma_px: float,
    surround: bool,
    level: float,
    n: int = 8000,
    strength_scale: str = "sd",
    align_hz: float = 80.0,
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Calibrate the wide rule's thresholds per strength bin on simulated point events.

    The events are a Gaussian of ``sigma_px`` at a random sub-pixel position with the sensor's
    decay (instant rise, frames that integrate the decay, random onset within a frame) in
    white noise of unit variance, through the localization's filters and
    :func:`event_statistics`. Their strengths are in ``strength_scale``.

    Returns
    -------
    thresholds : tuple of float
        Per strength bin (``StrengthScale.bins``), the major-axis moment that a point event exceeds
        with probability ``level``.
    counts : tuple of int
        The simulated events per bin.
    """
    from .localization import (
        _CENSOR_HALF,
        gauss_filter,
        temporal_filter,
    )

    rng = np.random.default_rng(20261205)
    looks = looks_per_frame(time_response(tau_frames, np.ones(1))) * align_hz
    windows = event_windows(tau_frames, strength_scale)
    H, T, onset = 8, 11 + windows[2], 5
    P = 2 * H + 1
    edges = np.asarray(SCALES[strength_scale].bins)

    def filt(m: np.ndarray) -> np.ndarray:
        """Apply the localization's filters to movies ``(n, frames, P, P)``.

        Returns
        -------
        ndarray
            The filtered movies, same shape.
        """
        m = np.ascontiguousarray(np.moveaxis(m, 1, 0))  # frames first
        out = np.empty_like(m)
        for k in range(m.shape[1]):
            x = m[:, k].copy()
            temporal_filter(x, tau_frames)
            gfx = gauss_filter(x, sigma_px)
            if surround:
                gfx = gfx - gauss_filter(gfx, 5 * sigma_px)
            out[:, k] = gfx
        return np.moveaxis(out, 0, 1)

    noise_only = rng.standard_normal((200, T, P, P)).astype(np.float32)
    sd_u = robust_sd(filt(noise_only)[:, 1:-3, 3:-3, 3:-3].ravel())
    rr, cc = np.mgrid[:P, :P].astype(np.float64)
    us, mm = [], []
    for start in range(0, n, 1000):
        k = min(1000, n - start)
        dr, dc = rng.uniform(-0.5, 0.5, (2, k))
        phase = rng.uniform(0, 1, k)
        amp = np.exp(rng.uniform(np.log(0.3), np.log(40.0), k))
        fp = np.exp(
            -(
                (rr[None] - H - dr[:, None, None]) ** 2
                + (cc[None] - H - dc[:, None, None]) ** 2
            )
            / (2 * sigma_px**2)
        )
        t = (
            np.arange(T)[None, :] - onset - phase[:, None]
        )  # frame start - onset
        a = np.clip(t, 0, None)
        b = np.clip(t + 1, 0, None)
        tc = tau_frames * (np.exp(-a / tau_frames) - np.exp(-b / tau_frames))
        tc = tc / tc.max(1, keepdims=True)
        mov = amp[:, None, None, None] * tc[:, :, None, None] * fp[:, None]
        mov = (mov + rng.standard_normal(mov.shape)).astype(np.float32)
        f = filt(mov)
        win = f[:, onset - 2 : onset + 3, H - 2 : H + 3, H - 2 : H + 3]
        flat = win.reshape(k, -1).argmax(1)
        fi, ri, ci = np.unravel_index(flat, win.shape[1:])
        fi, ri, ci = fi + onset - 2, ri + H - 2, ci + H - 2
        u = f[np.arange(k), fi, ri, ci] / sd_u
        if strength_scale == "calibrated":
            u = strength(u, 1.0, 0.0, looks)
        h = _CENSOR_HALF
        stk = np.stack(
            [
                mov[
                    j,
                    fi[j] : fi[j] + windows[2],
                    ri[j] - h : ri[j] + h + 1,
                    ci[j] - h : ci[j] + h + 1,
                ]
                for j in range(k)
            ]
        )
        st = event_statistics(stk, sigma_px, windows)
        us.append(u)
        mm.append(st["m_major"])
    u = np.concatenate(us)
    m = np.concatenate(mm)
    kb = _bin_index(u, edges)
    nb = len(edges) - 1
    thr = np.full(nb, np.nan)
    count = np.zeros(nb, int)
    for b in range(nb):
        x = m[(kb == b) & np.isfinite(m) & (u >= edges[0])]
        count[b] = x.size
        if x.size >= 50:
            thr[b] = float(np.quantile(x, 1.0 - level))
    have = np.flatnonzero(np.isfinite(thr))
    for b in range(nb):
        if not np.isfinite(thr[b]) and have.size:
            thr[b] = thr[have[np.argmin(np.abs(have - b))]]
    return tuple(thr), tuple(count)


def file_thresholds(path: str, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read the wide rule's thresholds from a JSON file.

    Returns
    -------
    edges : ndarray
        ``u_edges``, strictly increasing.
    thresholds : ndarray
        ``m_major`` per bin (one fewer; positive, ``inf`` for none).

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional, their sizes do not match,
        the edges do not increase or a threshold is NaN or not positive.
    """
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    e = np.asarray(d["u_edges"], float)
    t = np.asarray(d["m_major"], float)
    bad = (
        e.ndim != 1
        or t.ndim != 1
        or t.size < 1
        or e.size != t.size + 1
        or not np.all(np.isfinite(e[:-1]))
        or np.isnan(e[-1])
        or not np.all(np.diff(e) > 0)
        or np.isnan(t).any()
        or (t <= 0).any()
    )
    if bad:
        raise ValueError(
            f"{path}: needs u_edges (strictly increasing, one more entry "
            "than m_major) and positive m_major thresholds"
        )
    return e, t


def _concat_maxima(found: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Join the tiles' maxima.

    Parameters
    ----------
    found : list of tuple
        Each tile's ``(frames, rows, cols, values)``.

    Returns
    -------
    tuple of ndarray
        One set of ``(frames, rows, cols, values)``.
    """
    if not found:
        z = np.zeros(0, np.int64)
        return z, z, z, np.zeros(0, np.float32)
    return tuple(np.concatenate([x[i] for x in found]) for i in range(4))


def _strong_statistics(
    f: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    y_raw: np.ndarray,
    scale: np.ndarray,
    nan_v: np.ndarray,
    valid: np.ndarray,
    params: RasterLocalizationParams,
) -> dict:
    """Return :func:`event_statistics` of the maxima ``(f, r, c)``, computed in chunks.

    Returns
    -------
    dict of ndarray
        The statistics (``STAT_KEYS``), one value per maximum.
    """
    from .localization import _CENSOR_HALF

    windows = event_windows(params.tau_frames, params.censor_strength)
    chunks = []
    step = 100000 // windows[2]  # maxima at once
    for a in range(0, f.size, step):
        b = slice(a, a + step)
        stk = gather_stacks(
            f[b], r[b], c[b], y_raw, scale, nan_v, valid, _CENSOR_HALF, windows[2]
        )
        chunks.append(event_statistics(stk, params.sigma_px, windows))
    keys = STAT_KEYS
    if not chunks:
        return {k: np.zeros(0, np.float32) for k in keys}
    return {k: np.concatenate([ch[k] for ch in chunks]) for k in keys}


def _wide_thresholds(
    us: np.ndarray,
    stats: dict,
    narrow: np.ndarray,
    params: RasterLocalizationParams,
    state: dict,
    data: bool,
) -> tuple:
    """Return the wide rule's bins and thresholds for a trial or its null.

    The trial's (``data``) follow ``params.censor_calibration``; the null takes the ones
    ``state`` carries. The elongation is calibrated on the trial's own maxima.

    Returns
    -------
    tuple
        The strength-bin edges, thresholds of the major-axis moment, calibration counts (or
        None) and, with ``censor_elongation``, thresholds of the elongation (major minus
        minor moment; else None).
    """
    if not data:
        thr_e = state.get("elong_thresholds")
        return (
            state["u_edges"],
            np.asarray(state["thresholds"]),
            None,
            None if thr_e is None else np.asarray(thr_e),
        )
    edges = np.asarray(SCALES[params.censor_strength].bins, float)
    ok = (~narrow) & (us >= edges[0])
    thr_e = None
    if params.censor_elongation:
        elong = stats["m_major"] - stats["m_minor"]
        thr_e, _ = self_thresholds(us[ok], elong[ok], params, edges)
    if params.censor_calibration == "self":
        thr, counts = self_thresholds(
            us[ok], stats["m_major"][ok], params, edges
        )
        return edges, thr, counts, thr_e
    if params.censor_calibration == "model":
        t, counts = model_thresholds(
            round(float(params.tau_frames), 6),
            float(params.sigma_px),
            bool(params.surround),
            float(params.censor_level),
            strength_scale=params.censor_strength,
            align_hz=float(params.align_hz),
        )
        return edges, np.asarray(t, float), counts, thr_e
    edges_f, thr = file_thresholds(params.censor_thresholds, edges)
    if params.censor_elongation and not np.array_equal(edges_f, edges):
        # the file's own bins: the elongation is calibrated on them too
        ok_f = (~narrow) & (us >= edges_f[0])
        elong = stats["m_major"] - stats["m_minor"]
        thr_e, _ = self_thresholds(us[ok_f], elong[ok_f], params, edges_f)
    return edges_f, thr, None, thr_e


def wide_flags(
    us: np.ndarray,
    stats: dict,
    narrow: np.ndarray,
    params: RasterLocalizationParams,
    edges: np.ndarray,
    thr: np.ndarray,
    thr_e: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the wide rule to maxima of strengths ``us`` and statistics ``stats``.

    A round wide event, such as one of a source wider than the PSF, is not judged wide when
    elongation thresholds are given.

    Returns
    -------
    ndarray of bool
        True from ``censor_wide_u`` and the thresholds' first bin (a file's bins may start
        above the cut), not narrow, with a major-axis moment above its bin's threshold and,
        with ``thr_e``, an elongation (major minus minor moment) above its bin's.
    """
    k = _bin_index(us, edges)
    wide = (
        (us >= params.censor_wide_u)
        & (us >= edges[0])
        & ~narrow
        & (stats["m_major"] > np.asarray(thr)[k])
    )
    if thr_e is not None:
        elong = stats["m_major"] - stats["m_minor"]
        wide &= elong > np.asarray(thr_e)[k]
    return wide


def _without(sk: np.ndarray, r: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Take the squared values ``v`` at ``(r, c)`` out of the sum ``sk``.

    Parameters
    ----------
    sk : ndarray
        The sum of squared values at the maxima.
    r, c : ndarray of int
        The maxima's pixels.
    v : ndarray
        Their values.

    Returns
    -------
    ndarray
        ``sk`` without them (a copy; ``sk`` itself when there are none).
    """
    if not r.size:
        return sk
    out = sk.copy()
    np.subtract.at(out, (r, c), v.astype(np.float64) ** 2)
    touched = np.zeros(sk.shape, bool)
    touched[r, c] = True
    out[touched] = np.fmax(out[touched], 0.0)  # rounding of the sum
    return out


def _counts_by_u(u: np.ndarray, us: np.ndarray, narrow: np.ndarray, code: np.ndarray) -> dict:
    """Count the maxima and the censored ones per strength cut.

    Returns
    -------
    dict
        Per strength cut: all maxima, narrow-flagged, narrow- and wide-censored ones (the last
        three among the strong maxima).
    """
    by_u = {}
    for lo in (4.0, 6.0, 8.0, 10.0, 14.0, 20.0):
        m = us >= lo
        by_u[f"u{lo:g}"] = [
            int((u >= lo).sum()),
            int((narrow & m).sum()),
            int((code[m] == RULE_NARROW).sum()),
            int((code[m] == RULE_WIDE).sum()),
        ]
    return by_u


def _add_null_counts(state: dict, by_u: dict) -> None:
    """Add one null movie's counts to the null's censor state."""
    acc = state.setdefault("counts", {"draws": 0})
    acc["draws"] += 1
    for key, val in by_u.items():
        prev = acc.get(key, [0, 0, 0, 0])
        acc[key] = [p + q for p, q in zip(prev, val)]


def censor_cut(params: RasterLocalizationParams) -> float:
    """Return the strength (robust SDs) from which maxima get statistics and are recorded.

    Parameters
    ----------
    params : RasterLocalizationParams
        The localization parameters.

    Returns
    -------
    float
        ``censor_u``, or ``censor_wide_u`` when lower and the wide rule is on.
    """
    if params.censor in ("wide", "both"):
        return min(params.censor_u, params.censor_wide_u)
    return params.censor_u


def apply_censor(
    sk: np.ndarray,
    found: list,
    pool: list,
    y_raw: np.ndarray,
    scale: np.ndarray,
    nan_v: np.ndarray,
    valid: np.ndarray,
    params: RasterLocalizationParams,
    state: dict,
) -> np.ndarray:
    """Censor the strong maxima of a trial; the record and counts go into ``state``.

    ``sk`` is the sum of the squared values at every maximum (as without the
    censor); a censored maximum's squared value is subtracted from its
    pixel, which leaves it out of the sum. ``pool`` (samples of the filtered
    movie) sets the robust SD in the data role only; the null's state
    carries the data's, and its passes pool nothing.

    Returns
    -------
    ndarray
        The activity sum without the censored maxima.
    """
    f, r, c, v = _concat_maxima(found)
    data = state.get("role", "data") == "data"
    if data:
        samples = np.concatenate(pool) if pool else np.zeros(0)
        if samples.size == 0 and v.size:
            warnings.warn(
                "the censor found no observed values of the filtered movie "
                "for its robust SD: the maxima's strengths are taken in "
                "units of 1 (not calibrated)"
            )
        state["sd_u"] = robust_sd(samples)
    law = state.get("law")
    if law is None:
        u = v.astype(np.float64) / state["sd_u"]
    else:
        u = strength(v, state["sd_u"] * law.sd[r, c], law.skew[r, c], law.looks_hz)
        k = np.flatnonzero(u >= censor_cut(params))
        at = np.stack([r[k], c[k]], 1).astype(float)
        u[k[on_a_flank(f[k], at, v[k], u[k], params)]] = 0
    wide_on = params.censor in ("wide", "both")
    # recording scope: only the record here; the plan stage decides on the
    # recording's pooled maxima (censor_recording.py)
    recording = params.censor_scope == "recording"
    cut = censor_cut(params)
    strong = np.flatnonzero(u >= cut)
    stats = _strong_statistics(
        f[strong], r[strong], c[strong], y_raw, scale, nan_v, valid, params
    )
    us = u[strong]
    narrow = narrow_flags(us, stats, params)
    code = np.zeros(us.size, np.int8)
    if params.censor in ("narrow", "both") and not recording:
        code[narrow] = RULE_NARROW
    edges, thr, counts_bin, thr_e = None, None, None, None
    wide = np.zeros(us.size, bool)
    if wide_on and not recording:
        edges, thr, counts_bin, thr_e = _wide_thresholds(
            us, stats, narrow, params, state, data
        )
        wide = wide_flags(us, stats, narrow, params, edges, thr, thr_e)
        code[wide & (code == 0)] = RULE_WIDE
    gone = strong[code > 0]
    out = _without(sk, r[gone], c[gone], v[gone])
    by_u = _counts_by_u(u, us, narrow, code)
    if not data:
        _add_null_counts(state, by_u)
        return out
    state.update(
        rule=params.censor,
        cut=float(cut),
        strength=params.censor_strength,
        u_edges=edges,
        thresholds=None if thr is None else np.asarray(thr, float),
        elong_thresholds=None if thr_e is None else np.asarray(thr_e, float),
        bin_counts=counts_bin,
        scope=params.censor_scope,
        frame=f[strong].astype(np.int32),
        row=r[strong].astype(np.int32),
        col=c[strong].astype(np.int32),
        u=us.astype(np.float32),
        value=v[strong],
        narrow=narrow,
        wide=wide,
        censored=code,
        counts=by_u,
        **stats,
    )
    return out


def null_state(data_state: dict) -> dict:
    """Return the censor state of a trial's bootstrap null.

    Parameters
    ----------
    data_state : dict
        The trial's censor state.

    Returns
    -------
    dict
        The trial's scale of ``u``, strength bins and thresholds, in the null role.
    """
    return {
        "role": "null",
        "sd_u": data_state["sd_u"],
        "law": data_state.get("law"),
        "u_edges": data_state.get("u_edges"),
        "thresholds": data_state.get("thresholds"),
        "elong_thresholds": data_state.get("elong_thresholds"),
    }


def record_arrays(state: dict) -> dict:
    """Return the record of a trial's strong maxima as arrays (for an ``.npz``).

    Parameters
    ----------
    state : dict
        The trial's censor state.

    Returns
    -------
    dict of ndarray
        The record.
    """
    out = {}
    for k in (
        ("frame", "row", "col", "u", "value")
        + STAT_KEYS
        + (
            "narrow",
            "wide",
            "censored",
        )
    ):
        if k in state:
            out[k] = np.asarray(state[k])
    for k in ("sd_u", "cut", "strength", "scope", "settings_hash"):
        if k in state:
            out[k] = np.asarray(state[k])
    for k in ("u_edges", "thresholds", "elong_thresholds"):
        if state.get(k) is not None:
            out[k] = np.asarray(state[k], float)
    if state.get("bin_counts") is not None:
        out["bin_counts"] = np.asarray(state["bin_counts"])
    if state.get("weight") is not None:
        out["weight"] = np.asarray(state["weight"], np.float32)
    if state.get("left_out"):
        out["left_out"] = np.asarray(True)
    out["counts_json"] = np.asarray(
        json.dumps(
            {
                "data": state.get("counts", {}),
                "null": state.get("null", {}),
                "rule": state.get("rule"),
            }
        )
    )
    return out
