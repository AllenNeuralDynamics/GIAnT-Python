"""Strength of a localized event on a scale that means the same for every filter and brightness.

The localization filters the Z-scored movie (an exponential of the sensor's decay in time, a
Gaussian in space) and looks for maxima. A maximum's value in SDs of the filtered movie is not
comparable between recordings: noise of photon counts has a heavy upper tail, and the filter
averages it away the more, the more photons it sees. A cut of 6 SDs passes 55-190 noise maxima per
1000 px and minute with iGluSnFR4f's filter (24 ms) and 7-10 with iGluSnFR4s's (153 ms), and with
the latter 20 times more on the brightest than on the dimmest quarter of the pixels (GFP recordings
without events, 2026-12-30).

The noise itself says how to correct this. Each photon leaves the same small response in the
filtered movie, so the filtered noise is a sum of many such responses at random times and places,
whose cumulants follow from the response and the photon rate (Campbell's theorem). The response is
the noise's measured correlation (:func:`~giant_python.extraction.raster.null.noise_model`) seen
through the filters; the rate is the baseline over the measured gain. So no constant is fitted, and
nothing depends on the indicator but its filter. In three steps:

1. **SD.** The value over the SD of the noise at its pixel, instead of one SD per trial. The
   calculated SDs of all pixels share one factor, measured on the trial's filtered movie.
2. **Tail.** The value of a normal variable with the same tail probability (:func:`normal_score`),
   for noise of the pixel's skewness.
3. **Looks.** A slower filter gives fewer independent chances per minute to pass a cut. By Rice's
   formula the rate of maxima above ``z`` goes as ``rate * exp(-z^2 / 2)``, with the filtered
   noise's own ``rate``; the strength is the ``z`` at which noise of the rate ``LOOKS_HZ`` has as
   many.

So a strength stands for a rate of noise maxima, whatever the filter, the brightness or the gain.

A strong event stays above a cut for some time before and after its peak, the longer the slower the
filter, and noise on its flanks makes maxima that are no events of their own: of the maxima just
above the cut in recordings with large events, half had most of their value from a stronger one
beside them with iGluSnFR4s's filter, and 4% with iGluSnFR4f's (2026-12-30). Such maxima do not
count (:func:`on_a_flank`). The others keep their full strength: real events that follow each other
closely explain part of each other too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .localization import RasterLocalizationParams


@dataclass(frozen=True)
class StrengthScale:
    """What the steps after the localization need to know of a unit of strength.

    Attributes
    ----------
    cuts : tuple of float
        The strengths from which maxima are recorded, and judged by the censor's wide rule.
    bins : tuple of float
        The wide rule's strength bins: each has its own threshold.
    position : tuple of float
        Localization error of an event of strength ``u``: floor (px) and c (px times u), SD
        ``sqrt(floor**2 + (c / u)**2)``.
    background, sources : tuple of float
        Shares of the events in the bins ``STRENGTH_EDGES`` (in units of the cut): of places
        without sources, and of the part of the sources' events that is unlike them. The former
        is mostly real tissue's, whose glow and unresolved activity give more strong events than
        the noise of GFP recordings has.

    Notes
    -----
    In units of the cut, both units have the same sources: the same shares of strengths and the same
    localization error (at the cut 0.82 px). Around real sources of 780125 the events' strengths are
    distributed like this in either unit, and the error at the cut, with the source's profile taken
    off, is 0.93-0.96 px; at injected sources, which are points in still tissue, it is 0.44-0.61 px.
    Constants measured on injected sources alone lost 15% of the real sources that other trials of
    780125 confirm (2026-12-30).
    """

    cuts: tuple[float, float]
    bins: tuple[float, ...]
    position: tuple[float, float]
    background: tuple[float, ...]
    sources: tuple[float, ...]


# fmt: off
STRENGTH_EDGES = (
    1, 1.04, 1.083, 1.125, 1.167, 1.25, 1.333, 1.5, 1.667, 2, 2.5, 3.33, 5, math.inf
)
"""Bins of the strength for the shares of ``StrengthScale``, in units of the cut."""
SCALES = {
    "sd": StrengthScale(
        cuts=(6.0, 8.0),
        bins=(4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, math.inf),
        position=(0.162, 4.83),
        background=(
            0.219, 0.181, 0.136, 0.104, 0.140, 0.086, 0.080, 0.031, 0.017, 0.0045, 0.0012,
            0.0004, 0.0001,
        ),
        sources=(
            0.017, 0.024, 0.031, 0.036, 0.080, 0.085, 0.160, 0.132, 0.180, 0.126, 0.075, 0.038,
            0.016,
        ),
    ),
    "calibrated": StrengthScale(
        cuts=(4.0, 5.3),
        bins=(4.0, 4.5, 5.3, 6.0, 7.5, 9.5, 12.0, 16.0, math.inf),
        position=(0.162, 3.22),
        background=(
            0.300, 0.220, 0.147, 0.095, 0.108, 0.052, 0.040, 0.016, 0.012, 0.007, 0.0015, 0.0004,
            0.0001,
        ),
        sources=(
            0.017, 0.024, 0.031, 0.036, 0.080, 0.085, 0.160, 0.132, 0.180, 0.126, 0.075, 0.038,
            0.016,
        ),
    ),
}
# fmt: on
"""The units: robust SDs of a trial's filtered movie, and this module's strength."""
LOOKS_HZ = 36.0
"""Rate of the reference noise (SD of its slope over its SD, per second): about that of a typical
recording through iGluSnFR4f's filter. It sets the scale only."""
FLANK_SHARE = 0.5
"""A maximum of which stronger ones around it explain more than this share is on their flank."""
_BLOCK = 256
_CHUNK = 8192


@dataclass(frozen=True)
class NoiseLaw:
    """The noise of a trial's filtered movie.

    Attributes
    ----------
    sd : ndarray of float32, shape (rows, cols)
        Its SD at each valid pixel, up to one factor for the trial (NaN outside).
    skew : ndarray of float32, shape (rows, cols)
        Its skewness.
    looks_hz : float
        SD of its slope over its SD, per second.
    """

    sd: np.ndarray
    skew: np.ndarray
    looks_hz: float


def time_response(tau_frames: float, kernel: np.ndarray) -> np.ndarray:
    """Return a photon's time course in the filtered movie (frames).

    Parameters
    ----------
    tau_frames : float
        Decay of the exponential filter, frames.
    kernel : ndarray
        The noise's own kernel in time.

    Returns
    -------
    ndarray
        The filter convolved with the kernel.
    """
    n = math.ceil(16 * tau_frames) + 1
    g = math.exp(-1.0 / tau_frames)
    return np.convolve((1 - g) * g ** np.arange(n), kernel)


def looks_per_frame(in_time: np.ndarray) -> float:
    """Return the SD of the filtered noise's slope over its SD, per frame.

    Parameters
    ----------
    in_time : ndarray
        A photon's time course in the filtered movie (:func:`time_response`).

    Returns
    -------
    float
        The ratio; by Rice's formula, noise passes a level that often times ``2 pi``.
    """
    slope = np.diff(in_time, prepend=0, append=0)
    return math.sqrt((slope**2).sum() / (in_time**2).sum())


def _along(n: int, kernel: np.ndarray, border: bool) -> np.ndarray:
    """Return the weights of a filter along one axis of an image.

    Parameters
    ----------
    n : int
        The axis' length.
    kernel : ndarray of odd length
        The filter.
    border : bool
        Beyond the image the filter sees the border's values; False: zeros.

    Returns
    -------
    ndarray of shape (n, n)
        The weight of each value (column) at each place (row).
    """
    out = np.zeros((n, n))
    place = np.arange(n)
    for d, w in enumerate(kernel, -(len(kernel) // 2)):
        seen = place + d
        use = np.full(n, True) if border else (seen >= 0) & (seen < n)
        np.add.at(out, (place[use], np.clip(seen, 0, n - 1)[use]), w)
    return out


def _links(
    index: np.ndarray,
    pixels: np.ndarray,
    filters: list[tuple[float, np.ndarray, np.ndarray]],
    reach: tuple[int, int],
) -> sparse.csr_matrix:
    """Return the weights with which a filter adds the valid pixels up at some pixels.

    Parameters
    ----------
    index : ndarray of int, shape (rows, cols)
        Each valid pixel's number, -1 at the others (whose values are 0).
    pixels : ndarray of int, shape (n, 2)
        Rows and columns of the filter's places.
    filters : list of (factor, along the rows, along the columns)
        The filter: a sum of separable ones, each by its weights along the axes (:func:`_along`).
    reach : tuple of int
        How far the filter reaches along the axes.

    Returns
    -------
    csr_matrix of shape (n, valid pixels)
        The weights.
    """
    at, frm, weight = [], [], []
    top = np.array(index.shape) - 1
    for d in np.ndindex(2 * reach[0] + 1, 2 * reach[1] + 1):
        seen = pixels + np.array(d) - reach
        use = np.flatnonzero(((seen >= 0) & (seen <= top)).all(1))
        k = index[seen[use, 0], seen[use, 1]]
        use, k = use[k >= 0], k[k >= 0]
        (r, c), (r1, c1) = pixels[use].T, seen[use].T
        at.append(use)
        frm.append(k)
        weight.append(sum(f * rows[r, r1] * cols[c, c1] for f, rows, cols in filters))
    shape = (len(pixels), int(index.max()) + 1)
    entries = np.concatenate(weight), (np.concatenate(at), np.concatenate(frm))
    out = sparse.csr_matrix(entries, shape=shape)
    out.eliminate_zeros()
    return out


def _filtered_cumulants(
    draws: list[tuple[np.ndarray, np.ndarray]],
    valid: np.ndarray,
    noise: dict,
    params: RasterLocalizationParams,
) -> list[np.ndarray]:
    """Return the variance and the third cumulant of noise after the filters in space.

    The noise passes the same steps as the null's draws (:func:`~giant_python.extraction.raster.
    null.null_movie`): it is drawn at each pixel, its kernel spreads it, each pixel that receives it
    is brought to its own variance and Z-scored, pixels that are not valid are 0, and the
    localization filters the image. So noise drawn at pixel ``y`` arrives at pixel ``p`` times
    ``A[p, y] = sum_x filter(p - x) scale(x) kernel(x - y)``, and its cumulants times that number's
    square and cube.

    Parameters
    ----------
    draws : list of (rate, scale)
        Independent noises: the variance drawn at each valid pixel (its third cumulant is the same,
        as of a photon count), and the pixel's factor to units of the Z-score.
    valid : ndarray of bool, shape (rows, cols)
        The valid pixels.
    noise : dict
        The noise model.
    params : RasterLocalizationParams
        The localization's filters.

    Returns
    -------
    list of (variance, third cumulant)
        For each of the draws, at the valid pixels.
    """
    from .localization import gaussian_kernel

    index = np.full(valid.shape, -1)
    index[valid] = np.arange(int(valid.sum()))
    pixels = np.argwhere(valid)
    kernel = gaussian_kernel(params.sigma_px)
    reach = len(kernel) // 2
    first = [_along(n, kernel, border=True) for n in valid.shape]
    filters = [(1.0, *first)]
    if params.surround:  # the filtered image less its own surround
        kernel = gaussian_kernel(5 * params.sigma_px)
        reach += len(kernel) // 2
        wide = [_along(n, kernel, border=True) @ f for n, f in zip(valid.shape, first)]
        filters.append((-1.0, *wide))
    own_kernel = [_along(n, noise[k], border=False) for n, k in zip(valid.shape, ("kr", "kc"))]
    spread = _links(
        index, pixels, [(1.0, *own_kernel)], (len(noise["kr"]) // 2, len(noise["kc"]) // 2)
    )
    own = (noise["kr"] ** 2).sum() * (noise["kc"] ** 2).sum()
    arriving = []
    for rate, scale in draws:
        with np.errstate(invalid="ignore", divide="ignore"):
            received = spread.power(2) @ rate
            factor = np.where(received > 0, np.sqrt(own * rate / received), 0)
        arriving.append(sparse.diags(scale * factor) @ spread)
    out = [np.zeros((2, len(pixels))) for _ in draws]
    for a in range(0, len(pixels), _CHUNK):
        weights = _links(index, pixels[a : a + _CHUNK], filters, (reach, reach))
        for cumulants, (rate, _), arrives in zip(out, draws, arriving):
            response = weights @ arrives
            for i, power in enumerate((2, 3)):
                cumulants[i, a : a + _CHUNK] = response.power(power) @ rate
    return out


def noise_law(
    noise: dict,
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    noise_var: np.ndarray | None,
    valid: np.ndarray,
    params: RasterLocalizationParams,
) -> NoiseLaw:
    """Return the noise of the filtered movie, from the trial's model of its photon noise.

    Parameters
    ----------
    noise : dict
        The model (:func:`~giant_python.extraction.raster.null.noise_model`).
    baseline, var_factor, std : ndarray of shape (frames, valid pixels)
        The baseline (counts), the variance factor and the SD of the Z-score; NaN where not imaged.
    noise_var : ndarray of the same shape, optional
        The noise variance of single frames (the network's); what it has beyond the photons'
        ``gain x baseline x var_factor`` is taken as Gaussian. None: the photons' alone.
    valid : ndarray of bool, shape (rows, cols)
        The valid pixels.
    params : RasterLocalizationParams
        The localization's filters.

    Returns
    -------
    NoiseLaw
        The law.
    """
    gain, w2, q = noise["gain"], noise["W2"], noise["q"]
    # means over the imaged frames: rate x size^2 and rate x size^3 of the photons at each pixel, in
    # units of the Z-score; the variance that is not the photons', in counts and in those units
    sums = np.zeros((4, baseline.shape[1]))
    count = np.zeros(baseline.shape[1])
    for a in range(0, baseline.shape[0], _BLOCK):
        s = slice(a, a + _BLOCK)
        b, v, d = (np.asarray(x[s], np.float32) for x in (baseline, var_factor, std))
        with np.errstate(invalid="ignore", divide="ignore"):
            b = np.maximum(b, 0)
            shot = np.float32(gain) * b * v
            total = shot if noise_var is None else np.asarray(noise_var[s], np.float32)
            shot = np.minimum(shot, np.maximum(total, 0))
            unit = 1 / (np.float32(w2) * d * d)
            second = shot * unit
            rate = np.float32(w2 / (q**2 * gain)) * b / v
            third = np.where(shot > 0, second * np.sqrt(second / rate), 0)
            rest = np.maximum(total - shot, 0)
            parts = (
                [second, third] if noise_var is None else [second, third, rest / w2, rest * unit]
            )
        ok = np.isfinite(second + third + rest * unit)
        for i, x in enumerate(parts):
            sums[i] += np.where(ok, x, 0).sum(0, dtype=np.float64)
        count += ok.sum(0)
    second, third, rest, rest_z = sums / np.maximum(count, 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        # the photon rate and size with these two means; the other variance and its unit. Averaging
        # the frames first ignores that neighbours' variance factors change differently over time.
        # On three real trials the SD was still within 1.5% of the null's draws, and within 3% where
        # the factors change most.
        draws = [(second**3 / third**2, third / second)]
        if rest.any():
            draws.append((rest, np.sqrt(rest_z / rest)))
    draws = [tuple(np.nan_to_num(x, nan=0.0, posinf=0.0) for x in d) for d in draws]
    in_time = time_response(params.tau_frames, noise["kt"])
    parts = _filtered_cumulants(draws, valid, noise, params)
    k2 = sum(x[0] for x in parts) * (in_time**2).sum()
    k3 = parts[0][1] * (in_time**3).sum()  # what is not the photons' is taken as Gaussian
    sd, skew = (np.full(valid.shape, np.nan, np.float32) for _ in range(2))
    with np.errstate(invalid="ignore", divide="ignore"):
        sd[valid] = np.where(k2 > 0, np.sqrt(k2), np.nan)
        skew[valid] = np.where(k2 > 0, k3 / k2**1.5, 0)
    return NoiseLaw(sd, skew, looks_per_frame(in_time) * params.align_hz)


def normal_score(u: np.ndarray, skew: np.ndarray) -> np.ndarray:
    """Return the normal variable with the same upper tail probability as noise of a skewness.

    The noise is taken as a shifted gamma variable, which has the cumulants of a photon count's
    noise to the third order and its tail; the transformation is Wilson and Hilferty's. A filter
    with a surround can skew the noise the other way, at a place among almost dark pixels: the
    variable is then the mirrored gamma's, whose upper tail is lighter than the normal's and ends.

    Parameters
    ----------
    u : ndarray
        Values in SDs of the noise.
    skew : ndarray
        The noise's skewness, of either sign.

    Returns
    -------
    ndarray
        The normal scores; ``u`` where the skewness is 0. Values that noise of a negative skewness
        cannot reach have the score of the last one that it can, or ``u`` if that is more.
    """
    u = np.asarray(u, np.float64)
    s = np.asarray(skew, np.float64)
    s = np.where(np.abs(s) < 1e-4, 1e-4, s)
    root = 2 / s  # of the gamma variable's shape, with the skewness's sign
    base = np.maximum(1 + u / root, 0)
    z = 3 * root * (np.cbrt(base) - 1 + 1 / (9 * root**2))
    return np.where((s < 0) & (base == 0), np.maximum(z, u), z)


def on_a_flank(
    frame: np.ndarray,
    position: np.ndarray,
    value: np.ndarray,
    u: np.ndarray,
    params: RasterLocalizationParams,
) -> np.ndarray:
    """Return which maxima are mostly the flank of stronger ones around them.

    An event leaves a known shape in the filtered movie: the filter's exponential on both sides of
    its peak in time (an event with the sensor's decay seen through the filter of that decay), and
    in space a Gaussian of twice the filter's variance (a spot of the filter's width seen through
    it). The maxima are taken from the strongest down; from each value, what the stronger ones leave
    at its place and time is subtracted, and the rest is the event's own. A maximum is on a flank if
    less than ``1 - FLANK_SHARE`` of its value is its own. Weaker maxima have no say, so the outcome
    does not depend on the strength from which on they are recorded.

    Parameters
    ----------
    frame : ndarray of shape (n,)
        The maxima's frames.
    position : ndarray of shape (n, 2)
        Their rows and columns.
    value : ndarray of shape (n,)
        Their values in the filtered movie.
    u : ndarray of shape (n,)
        Their strengths.
    params : RasterLocalizationParams
        The localization's filters.

    Returns
    -------
    ndarray of bool, shape (n,)
        The maxima on a flank.
    """
    value = np.asarray(value, np.float64)
    own = value.copy()
    if own.size == 0:
        return np.zeros(0, bool)
    frame = np.asarray(frame, np.float64)
    # outside the ellipsoid of 4.5 SDs and 7 decay times the shape is below 1%. Time is searched
    # too, or each event of a source would be compared with all its others.
    place = np.column_stack(
        [position / (4.5 * params.sigma_px), frame / (7 * params.tau_frames)]
    )
    near = cKDTree(place).query_ball_point(place, 1.0)
    order = np.argsort(-np.asarray(u), kind="stable")
    rank = np.empty(own.size, int)
    rank[order] = np.arange(own.size)
    for i in order:
        k = np.asarray(near[i])
        k = k[rank[k] < rank[i]]
        if k.size:
            away = ((position[k] - position[i]) ** 2).sum(1) / (4 * params.sigma_px**2)
            left = own[k] * np.exp(-np.abs(frame[k] - frame[i]) / params.tau_frames - away)
            own[i] = max(own[i] - left.sum(), 0.0)
    return own < (1 - FLANK_SHARE) * value


def strength(value: np.ndarray, sd: np.ndarray, skew: np.ndarray, looks_hz: float) -> np.ndarray:
    """Return the strength of maxima of the filtered movie (see the module's text).

    Parameters
    ----------
    value : ndarray
        The filtered values.
    sd, skew : ndarray
        The noise's SD and skewness at their pixels.
    looks_hz : float
        ``NoiseLaw.looks_hz``.

    Returns
    -------
    ndarray
        The strengths; 0 for a value that noise of the reference rate passes more often than its
        maxima come.
    """
    z = normal_score(np.asarray(value, np.float64) / sd, skew)
    return np.sqrt(np.maximum(z * np.abs(z) + 2 * math.log(LOOKS_HZ / looks_hz), 0))
