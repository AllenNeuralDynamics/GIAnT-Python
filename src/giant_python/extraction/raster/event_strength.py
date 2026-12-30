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
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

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
        ``sqrt(floor**2 + (c / u)**2)``, measured on injected sources.
    background, sources : tuple of float
        Shares of the events in the bins ``STRENGTH_EDGES`` (in units of the cut): of places
        without sources, and of the part of the sources' events that is unlike them.
    min_rate : float
        Default of ``seed_min_rate``, events per minute: the seeding's weakest source.
    """

    cuts: tuple[float, float]
    bins: tuple[float, ...]
    position: tuple[float, float]
    background: tuple[float, ...]
    sources: tuple[float, ...]
    min_rate: float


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
        min_rate=2.0,
    ),
    "calibrated": StrengthScale(
        cuts=(4.0, 5.3),
        bins=(4.0, 4.5, 5.3, 6.0, 7.5, 9.5, 12.0, 16.0, math.inf),
        position=(0.07, 2.7),
        background=(
            0.388, 0.261, 0.152, 0.087, 0.077, 0.024, 0.010, 0.0007, 0.0002, 0.0001, 0.0001,
            0.0001, 0.0001,
        ),
        sources=(
            0.112, 0.103, 0.091, 0.070, 0.111, 0.075, 0.091, 0.044, 0.060, 0.065, 0.077, 0.058,
            0.043,
        ),
        min_rate=3.0,
    ),
}
# fmt: on
"""The units: robust SDs of a trial's filtered movie, and this module's strength."""
LOOKS_HZ = 36.0
"""Rate of the reference noise (SD of its slope over its SD, per second): about that of a typical
recording through iGluSnFR4f's filter. It sets the scale only."""
_BLOCK = 256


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


def _space_weights(n: int, smooth: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Return how much a photon at each row (or column) adds to each of the filtered movie.

    Parameters
    ----------
    n : int
        Rows (or columns) of the image.
    smooth : ndarray
        The localization's Gaussian; beyond the image it sees the border's values.
    kernel : ndarray
        The noise's own kernel.

    Returns
    -------
    ndarray of shape (n, n)
        The weights: one row per place of the filtered movie.
    """
    photon = ndimage.correlate1d(np.eye(n), kernel, axis=0, mode="constant")
    return ndimage.correlate1d(photon, smooth, axis=0, mode="nearest")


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
    from .localization import gaussian_kernel

    gain, w2, q = noise["gain"], noise["W2"], noise["q"]
    # mean over the imaged frames of rate x size^2 and rate x size^3 of the photons at each pixel,
    # in units of the Z-score, and of the variance that is not the photons'
    sums = np.zeros((3, baseline.shape[1]))
    count = np.zeros(baseline.shape[1])
    for a in range(0, baseline.shape[0], _BLOCK):
        s = slice(a, a + _BLOCK)
        b, v, d = (np.asarray(x[s], np.float64) for x in (baseline, var_factor, std))
        with np.errstate(invalid="ignore", divide="ignore"):
            shot = gain * np.maximum(b, 0) * v
            total = shot if noise_var is None else np.asarray(noise_var[s], np.float64)
            shot = np.minimum(shot, np.maximum(total, 0))
            rate = np.maximum(b, 0) * w2 / (q**2 * gain * v)
            second = shot / w2 / d**2
            third = np.where(shot > 0, (shot / w2) ** 1.5 / np.sqrt(rate) / d**3, 0)
            rest = np.maximum(total - shot, 0) / w2 / d**2
        ok = np.isfinite(second) & np.isfinite(third) & np.isfinite(rest)
        for i, x in enumerate((second, third, rest)):
            sums[i] += np.where(ok, x, 0).sum(0)
        count += ok.sum(0)
    second, third, rest = sums / np.maximum(count, 1)

    in_time = time_response(params.tau_frames, noise["kt"])
    in_rows, in_cols = (
        _space_weights(n, gaussian_kernel(params.sigma_px), noise[k])
        for n, k in zip(valid.shape, ("kr", "kc"))
    )

    def spread(x: np.ndarray, power: int) -> np.ndarray:
        """Return a cumulant of the filtered noise from its sources' at each pixel.

        Returns
        -------
        ndarray
            The cumulant at the valid pixels.
        """
        image = np.zeros(valid.shape)
        image[valid] = x
        image = in_rows**power @ image @ (in_cols**power).T
        return image[valid] * (in_time**power).sum()

    k2, k3 = spread(second + rest, 2), spread(third, 3)
    sd, skew = (np.full(valid.shape, np.nan, np.float32) for _ in range(2))
    with np.errstate(invalid="ignore", divide="ignore"):
        sd[valid] = np.where(k2 > 0, np.sqrt(k2), np.nan)
        skew[valid] = np.where(k2 > 0, k3 / k2**1.5, 0)
    return NoiseLaw(sd, skew, looks_per_frame(in_time) * params.align_hz)


def normal_score(u: np.ndarray, skew: np.ndarray) -> np.ndarray:
    """Return the normal variable with the same upper tail probability as noise of a skewness.

    The noise is taken as a shifted gamma variable, which has the cumulants of a photon count's
    noise to the third order and its tail; the transformation is Wilson and Hilferty's.

    Parameters
    ----------
    u : ndarray
        Values in SDs of the noise.
    skew : ndarray
        The noise's skewness (>= 0).

    Returns
    -------
    ndarray
        The normal scores; ``u`` where the skewness is 0.
    """
    u = np.asarray(u, np.float64)
    s = np.maximum(np.asarray(skew, np.float64), 1e-4)
    root = 2 / s  # of the gamma variable's shape
    base = np.maximum(1 + u / root, 0)
    return 3 * root * (np.cbrt(base) - 1 + 1 / (9 * root**2))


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
