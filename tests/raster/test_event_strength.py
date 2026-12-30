"""Tests of the event strength that means the same for every filter and brightness."""

import numpy as np
import pytest
from scipy import stats

from giant_python.extraction.raster.censor import (
    event_statistics,
    event_windows,
    model_thresholds,
)
from giant_python.extraction.raster.event_strength import (
    LOOKS_HZ,
    SCALES,
    normal_score,
    strength,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
    localize_sources,
)

FAST, SLOW = 0.024 * 80, 0.153 * 80  # iGluSnFR4f's and iGluSnFR4s's decay, frames


@pytest.mark.parametrize("skew", [0.05, 0.3, 0.8])
def test_normal_score_has_the_tail_probability_of_photon_noise(skew: float) -> None:
    """A gamma variable of this skewness has the normal's probability above the score."""
    u = np.array([-1.0, 0.0, 2.0, 4.0, 7.0])
    p = stats.pearson3.sf(u, skew)
    # Wilson and Hilferty's approximation: within 2% of an SD, or of the value
    exact = stats.norm.isf(p)
    np.testing.assert_allclose(normal_score(u, np.full(5, skew)), exact, atol=0.02, rtol=0.02)


def test_strength_of_normal_noise_at_the_reference_rate_is_its_value() -> None:
    """Without skewness and at the reference rate nothing is corrected."""
    v = np.array([1.0, 4.0, 9.0])
    np.testing.assert_allclose(strength(v * 2, 2.0, 0.0, LOOKS_HZ), v, rtol=1e-3)
    # noise with a third of the looks reaches a level a third as often: s^2 / 2 is ln 3 larger
    s = strength(v, 1.0, 0.0, LOOKS_HZ / 3)
    np.testing.assert_allclose(np.exp(-(s**2) / 2) * 3, np.exp(-(v**2) / 2), rtol=0.02)
    assert strength(np.array([-3.0]), 1.0, 0.0, LOOKS_HZ)[0] == 0


def _maxima(tau_frames: float, brightness: float) -> tuple[np.ndarray, np.ndarray]:
    """Localize the photon noise of a flat field.

    Returns
    -------
    s, u : ndarray
        The recorded maxima's calibrated strengths, and their values in SDs of the filtered noise.
    """
    base = np.full((1600, 40, 40), brightness, np.float32)
    movie = np.random.default_rng(1).poisson(base).astype(np.float32)
    p = RasterLocalizationParams(
        tau_s=tau_frames / 80,
        align_hz=80.0,
        censor="record",
        censor_u=3.3,
        censor_wide_u=3.3,
        censor_strength="calibrated",
        censor_scope="recording",
        surround=False,
    )
    c = localize_sources(movie, None, p, base.copy(), find_peaks=False).info["censor"]
    return c["u"], c["value"] / (c["sd_u"] * c["law"].sd[c["row"], c["col"]])


def test_noise_passes_a_strength_equally_often_whatever_the_filter_and_the_brightness() -> None:
    """In SDs the noise maxima differ many times between the filters, in strength hardly."""
    cases = [_maxima(t, b) for t in (FAST, SLOW) for b in (0.2, 40.0)]
    new = np.array([(s >= 3.5).sum() for s, _ in cases])
    old = np.array([(u >= 4.5).sum() for _, u in cases])
    assert new.min() > 60
    assert new.max() < 3 * new.min(), new  # 0.3 of a strength
    assert old.max() > 10 * max(old.min(), 1), old


def test_event_windows_follow_the_decay() -> None:
    """Two frames each for a fast sensor; for a slow one its decay, at the same relative times."""
    assert event_windows(FAST) == (2, 3, 5)
    assert event_windows(0.5) == (2, 3, 5)
    assert event_windows(SLOW) == (12, 18, 30)
    g = np.exp(-(np.hypot(*(np.mgrid[:11, :11] - 5)) ** 2) / (2 * 1.33**2))
    decay = []
    for tau in (FAST, SLOW):
        w = event_windows(tau)
        stack = np.stack([g * np.exp(-k / tau) for k in range(w[2])])[None].astype(np.float32)
        decay.append(event_statistics(stack, 1.33, w)["decay"][0])
    assert decay[1] == pytest.approx(decay[0], abs=0.03)


def test_model_thresholds_have_the_scales_bins() -> None:
    """Weak events are less sharply measured, so their thresholds are higher in either unit."""
    for scale in SCALES:
        thr, count = model_thresholds(FAST, 1.33, False, 0.1, n=3000, strength_scale=scale)
        assert len(thr) == len(SCALES[scale].bins) - 1 == len(count)
        assert thr[0] > thr[-1] > 1.0
