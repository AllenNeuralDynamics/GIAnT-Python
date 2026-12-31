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
    _along,
    _links,
    noise_law,
    normal_score,
    on_a_flank,
    strength,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
    gauss_filter,
    gaussian_kernel,
    localize_sources,
    temporal_filter,
)
from giant_python.extraction.raster.null import (
    _dark_null_values,
    null_movie_valid,
    spatial_kernel,
    temporal_kernel,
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


@pytest.mark.parametrize("skew", [-0.05, -0.2, -0.5])
def test_normal_score_of_noise_skewed_to_the_low_side(skew: float) -> None:
    """A surround can turn the skewness: the upper tail is then lighter than the normal's."""
    u = np.array([-3.0, 0.0, 2.0, 3.0, 3.5])
    exact = stats.norm.isf(stats.pearson3.sf(u, skew))
    np.testing.assert_allclose(normal_score(u, np.full(5, skew)), exact, atol=0.02, rtol=0.035)


def test_normal_score_rises_with_the_value_beyond_what_the_noise_can_reach() -> None:
    """Noise of skewness -2 ends at 1 SD, that of -0.5 at 4: no value above is weaker."""
    u = np.linspace(-2, 30, 641)
    for skew in (-2.0, -0.5, -0.05):
        z = normal_score(u, np.full(u.size, skew))
        assert np.all(np.diff(z) >= 0)
        assert np.all(z[u >= 1] >= u[u >= 1])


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


@pytest.mark.parametrize("surround", [False, True])
def test_the_filters_weights_are_those_of_the_images_filter(surround: bool) -> None:
    """At the image's borders too, which both filters continue outwards, one after the other."""
    valid = np.ones((26, 21), bool)
    valid[5:9, 7:10] = False
    index = np.full(valid.shape, -1)
    index[valid] = np.arange(valid.sum())
    unit = np.zeros((valid.sum(), *valid.shape), np.float32)
    unit[(np.arange(valid.sum()), *np.nonzero(valid))] = 1
    sigma = 0.8
    want = gauss_filter(unit, sigma)
    kernel = gaussian_kernel(sigma)
    reach = len(kernel) // 2
    first = [_along(n, kernel, border=True) for n in valid.shape]
    filters = [(1.0, *first)]
    if surround:
        want = want - gauss_filter(want, 5 * sigma)
        kernel = gaussian_kernel(5 * sigma)
        reach += len(kernel) // 2
        wide = [_along(n, kernel, border=True) @ f for n, f in zip(valid.shape, first)]
        filters.append((-1.0, *wide))
    got = _links(index, np.argwhere(valid), filters, (reach, reach)).toarray()
    np.testing.assert_allclose(got.T, want[:, valid], atol=1e-6)


def _trial(frames: int = 4000, border: bool = False) -> dict:
    """Return a field with sharp edges of brightness and holes, and correlated noise.

    The pixels with data reach the image's edges if ``border``.

    Returns
    -------
    dict
        The arguments of :func:`noise_law` but the localization's.
    """
    rng = np.random.default_rng(0)
    b = np.full((40, 46), 0.3)
    b[:, 18:24] = 30.0
    b[20:23, :] = 3.0
    b *= rng.uniform(0.7, 1.4, b.shape)
    valid = np.full(b.shape, border)
    valid[7:33, 8:38] = True
    valid[11:16, 11:15] = valid[26:, 28:31] = valid[17, 26:34] = False
    kernels = {
        "kr": spatial_kernel(0.35),
        "kc": spatial_kernel(0.3),
        "kt": temporal_kernel(0.3, 0.05),
    }
    w2 = np.prod([(k**2).sum() for k in kernels.values()])
    b = np.repeat(b[valid][None], frames, 0).astype(np.float32)
    v = np.repeat(rng.uniform(0.8, 1.2, b.shape[1])[None], frames, 0).astype(np.float32)
    noise_var = 0.6 * b * v + np.float32(0.05)
    return {
        "noise": {**kernels, "W2": w2, "q": 1.3, "gain": 0.6},
        "baseline": b,
        "var_factor": v,
        "std": np.sqrt(noise_var + 0.02),
        "noise_var": noise_var,
        "valid": valid,
    }


@pytest.mark.parametrize(("surround", "border"), [(False, False), (True, False), (True, True)])
def test_noise_law_is_that_of_the_null_draws_at_every_pixel(surround: bool, border: bool) -> None:
    """Also beside bright structures, where the kernel mixes, and beside pixels without data."""
    q = _trial(border=border)
    p = RasterLocalizationParams(tau_s=0.024, align_hz=80.0, surround=surround)
    m2 = m3 = 0
    for seed in range(4):
        z = null_movie_valid(
            q["baseline"],
            q["var_factor"],
            q["std"],
            np.zeros(q["std"].shape, bool),
            q["valid"],
            q["noise"],
            seed,
            noise_var=q["noise_var"],
        )
        temporal_filter(z, p.tau_frames)
        movie = np.zeros((len(z), *q["valid"].shape), np.float32)
        movie[:, q["valid"]] = z
        g = gauss_filter(movie, p.sigma_px)
        if surround:
            g = g - gauss_filter(g, 5 * p.sigma_px)
        g = g[100:-100, q["valid"]].astype(float)
        m2, m3 = m2 + (g**2).mean(0) / 4, m3 + (g**3).mean(0) / 4
    law = noise_law(**q, params=p)
    np.testing.assert_allclose(law.sd[q["valid"]], np.sqrt(m2), rtol=0.05)
    skew = m3 / m2**1.5
    off = law.skew[q["valid"]] - skew
    assert abs(off.mean()) < 0.03
    assert off.std() < 0.1  # the draws' own scatter; the skewness is 0.1-1.2 over the field
    assert np.corrcoef(law.skew[q["valid"]], skew)[0, 1] > 0.9
    assert np.isnan(law.sd[~q["valid"]]).all()


def test_noise_law_of_draws_on_a_crop_is_the_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extra draws of dark pixels run on a crop; so do their images of SD and skewness."""
    from giant_python.extraction.raster import localization

    q = _trial(60)
    p = RasterLocalizationParams(
        tau_s=0.024, align_hz=80.0, surround=False, censor="record", null_draws=1
    )
    law = noise_law(**q, params=p)
    given = []

    def score(
        z: np.ndarray, nan_v: np.ndarray, valid: np.ndarray, *_: object, **kw: dict
    ) -> np.ndarray:
        """Keep what the scoring is given.

        Returns
        -------
        ndarray
            Zeros.
        """
        given.append((valid, kw["censor"]["law"]))
        return np.zeros(valid.shape)

    monkeypatch.setattr(localization, "activity_score_tiled", score)
    dark = np.zeros(q["valid"].shape, bool)
    dark[24:26, 25:27] = True
    _dark_null_values(
        dark,
        np.zeros((1, *dark.shape)),
        q["baseline"],
        q["var_factor"],
        q["std"],
        None,
        np.flatnonzero(q["valid"]),
        q["noise"],
        q["noise_var"],
        p,
        None,
        np.zeros(q["std"].shape, bool),
        {"role": "null", "law": law},
    )
    valid, crop = given[0]
    assert valid.shape != dark.shape
    assert crop.sd.shape == crop.skew.shape == valid.shape
    np.testing.assert_array_equal(np.isfinite(crop.sd), valid)
    assert crop.sd[valid].max() <= np.nanmax(law.sd)


def test_event_windows_follow_the_decay() -> None:
    """Two frames each for a fast sensor; for a slow one its decay, at the same relative times."""
    assert event_windows(FAST) == (2, 3, 5)
    assert event_windows(0.5) == (2, 3, 5)
    assert event_windows(SLOW) == (12, 18, 30)
    assert event_windows(SLOW, "sd") == (2, 3, 5)  # the seeding of before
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


def test_a_maximum_that_a_stronger_event_mostly_explains_is_on_its_flank() -> None:
    """The shape an event leaves is subtracted at the weaker maxima, near it in space and time."""
    p = RasterLocalizationParams(tau_s=0.153, align_hz=80.0, surround=False)
    tau, wide = p.tau_frames, 4 * p.sigma_px**2
    at = np.array([[20.0, 20], [21, 20], [20, 22], [20, 20], [20, 40], [21, 20]])
    frame = np.array([100, 118, 112, 400, 106, 106])
    value = np.array([30.0, 0, 0, 5, 5, 0])
    value[1] = 30 * np.exp(-18 / tau - 1 / wide) + 8  # an event of 8, more than half of the value
    value[2] = 30 * np.exp(-12 / tau - 4 / wide) + 8 * np.exp(-6 / tau - 5 / wide) + 1
    value[5] = 0.9 * 30 * np.exp(-6 / tau - 1 / wide)  # less than what is left there
    flank = on_a_flank(frame, at, value, value, p)
    np.testing.assert_array_equal(flank, [False, False, True, False, False, True])
    assert on_a_flank(frame[:0], at[:0], value[:0], value[:0], p).size == 0


def test_weaker_maxima_do_not_change_which_are_on_a_flank() -> None:
    """So a plan may use records made from a lower strength on."""
    rng = np.random.default_rng(5)
    p = RasterLocalizationParams(tau_s=0.153, align_hz=80.0, surround=False)
    n = 600
    frame, at = np.sort(rng.integers(0, 900, n)), rng.uniform(0, 25, (n, 2))
    u = rng.uniform(3.0, 9.0, n)
    value = u * rng.uniform(0.5, 2.0, n)  # the noise differs between the pixels
    strong = u >= 4
    all_of_them = on_a_flank(frame, at, value, u, p)[strong]
    alone = on_a_flank(frame[strong], at[strong], value[strong], u[strong], p)
    assert 0.1 < alone.mean() < 0.9
    np.testing.assert_array_equal(all_of_them, alone)


def test_a_slow_sensors_large_events_give_one_event_each() -> None:
    """A large slow event is above the cut for many frames, but it is recorded once."""
    rng = np.random.default_rng(3)
    shape = np.exp(-(np.hypot(*(np.mgrid[:30, :30] - 15)) ** 2) / (2 * 1.33**2))
    onsets = np.arange(150, 1500, 150)
    t = np.arange(1600)[:, None] - onsets
    course = np.where(t >= 0, np.exp(-np.maximum(t, 0) / SLOW), 0).sum(1)
    base = np.full((1600, 30, 30), 20.0)
    movie = rng.poisson(base + 60 * course[:, None, None] * shape).astype(np.float32)
    p = RasterLocalizationParams(
        tau_s=SLOW / 80,
        align_hz=80.0,
        censor="record",
        censor_u=4.0,
        censor_wide_u=5.3,
        censor_strength="calibrated",
        censor_scope="recording",
        surround=False,
    )
    c = localize_sources(movie, None, p, base.astype(np.float32), find_peaks=False).info["censor"]
    near = np.hypot(c["row"] - 15, c["col"] - 15) < 4
    flank = near & (np.abs(c["frame"][:, None] - onsets).min(1) > 3)
    assert (near & ~flank).sum() == onsets.size
    assert flank.sum() <= 2  # of the noise's own
