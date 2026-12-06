"""Tests of the localization's shape censor (prototype)."""

import numpy as np
import pytest

from giant_python.extraction.raster.censor import (
    event_statistics,
    image_moments,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
    localize_sources,
)


def _gauss(P, r, c, s):
    """A Gaussian of SD ``s`` at ``(r, c)`` on a ``P`` x ``P`` grid."""
    rr, cc = np.mgrid[:P, :P]
    return np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * s * s))


def test_point_event_statistics():
    """A noiseless point event: width about sigma, sharpness about 0.34,
    decay ratio of the sensor's exponential."""
    P, s, tau = 11, 1.33, 1.92
    img = _gauss(P, 5, 5, s)
    stack = np.stack([img * np.exp(-k / tau) for k in range(5)])[None]
    st = event_statistics(stack.astype(np.float32), s)
    assert st["m_major"][0] == pytest.approx(s, abs=0.15)
    assert st["m_minor"][0] == pytest.approx(s, abs=0.15)
    assert st["sharp"][0] == pytest.approx(0.34, abs=0.03)
    expect = (np.exp(-3 / tau) + np.exp(-4 / tau)) / (1 + np.exp(-1 / tau))
    assert st["decay"][0] == pytest.approx(expect, rel=1e-3)
    assert st["amp"][0] == pytest.approx(
        np.mean([1, np.exp(-1 / tau)]), rel=1e-3
    )


def test_spike_is_sharp_and_two_sources_are_wide():
    """One bright pixel is far sharper than a point event; two point events
    3 px apart have a larger major-axis moment than one."""
    P, s = 11, 1.33
    spike = np.zeros((1, 5, P, P), np.float32)
    spike[0, 0, 5, 5] = 10.0
    st = event_statistics(spike, s)
    assert st["sharp"][0] > 3.0
    assert st["decay"][0] == pytest.approx(0.0)
    one = _gauss(P, 5, 5, s)[None]
    two = (_gauss(P, 5, 3.5, s) + _gauss(P, 5, 6.5, s))[None]
    m1, _, _ = image_moments(one)
    m2, n2, _ = image_moments(two)
    assert m2[0] > m1[0] + 0.3
    assert n2[0] == pytest.approx(m1[0], abs=0.15)


def test_censor_off_and_record_leave_the_score_unchanged():
    """With the option off the score is the default code path; the record
    mode adds statistics and leaves the activity image bit for bit."""
    rng = np.random.default_rng(0)
    T, R, C = 300, 24, 26
    base = np.full((T, R, C), 40.0, np.float32)
    movie = rng.poisson(base).astype(np.float32)
    movie[100:104, 10:13, 12:15] += 60.0
    p0 = RasterLocalizationParams()
    p1 = RasterLocalizationParams(censor="record", censor_u=3.0)
    a = localize_sources(movie, None, p0, base.copy(), find_peaks=False)
    b = localize_sources(movie, None, p1, base.copy(), find_peaks=False)
    assert np.array_equal(a.act_im, b.act_im, equal_nan=True)
    assert "censor" not in a.info
    rec = b.info["censor"]
    assert rec["u"].size > 0 and np.all(rec["u"] >= 3.0)
    assert rec["censored"].max() == 0


def test_params_reject_censor_with_soft_threshold():
    """The censor needs the squared-maxima score and a known rule."""
    with pytest.raises(ValueError):
        RasterLocalizationParams(censor="narrow", score="soft_threshold")
    with pytest.raises(ValueError):
        RasterLocalizationParams(censor="bad")


def test_silo_params_censor_off_keeps_the_stage_settings():
    """Off (the default), the censor's fields do not enter the localize
    stage's settings, so stage files made before them stay current; on,
    they do."""
    from giant_python.models.params import SiloParams

    off = SiloParams(baseline_source="network").stage_settings("localize")
    assert not any(k.startswith("localization_censor") for k in off)
    on = SiloParams(
        baseline_source="network", localization_censor="both"
    ).stage_settings("localize")
    assert on["localization_censor"] == "both"


def test_silo_params_reject_bad_censor_settings():
    """SiloParams checks the censor's options when it is made."""
    from giant_python.models.params import SiloParams

    for bad in (
        dict(localization_censor="bad"),
        dict(localization_censor="both", localization_censor_level=2.0),
        dict(
            localization_censor="wide",
            localization_censor_calibration="file",
        ),
        dict(localization_censor_null="yes"),
    ):
        with pytest.raises(ValueError):
            SiloParams(baseline_source="network", **bad)


def test_params_reject_non_finite_censor_thresholds():
    """A NaN decay threshold would censor every sharp maximum."""
    with pytest.raises(ValueError):
        RasterLocalizationParams(censor="narrow", censor_decay=float("nan"))


def test_threshold_file_contents_enter_the_stage_settings(tmp_path):
    """With file thresholds, editing the file changes the localize
    stage's settings, so its outputs are redone."""
    from giant_python.models.params import SiloParams

    f = tmp_path / "thr.json"
    f.write_text('{"u_edges": [4, 1e9], "m_major": [1.5]}')
    p = SiloParams(
        baseline_source="network",
        localization_censor="wide",
        localization_censor_calibration="file",
        localization_censor_thresholds=str(f),
    )
    first = p.stage_settings("localize")
    assert "localization_censor_thresholds_sha256" in first
    f.write_text('{"u_edges": [4, 1e9], "m_major": [1.6]}')
    assert p.stage_settings("localize") != first


def test_maxima_record_written_whole_and_removed_when_absent(tmp_path):
    """The record replaces any earlier one in one step and is removed when
    a localization has none, so it never describes another run."""
    from giant_python.pipeline.silo import (
        maxima_record_path,
        write_maxima_record,
    )

    loc = tmp_path / "path1_trial0001.h5"
    state = {"u": np.array([8.0], np.float32), "sd_u": 1.0, "counts": {}}
    write_maxima_record(loc, state)
    rec = maxima_record_path(loc)
    assert rec.name == "path1_trial0001_maxima.npz"
    assert np.load(rec)["u"].tolist() == [8.0]
    assert not list(tmp_path.glob("*.partial"))
    write_maxima_record(loc, None)
    assert not rec.exists()
