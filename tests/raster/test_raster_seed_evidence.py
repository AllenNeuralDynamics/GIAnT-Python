"""Tests of the evidence test's settings, its seed heights and the seeding's amplitude rule.

Also that plans and solve jobs written with the null seed thresholds (removed 2026-12-11) still
load.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster.peaks import get_act_im_peaks
from giant_python.extraction.raster.plan import (
    PlanParams,
    _saved_params,
    removed_seed_acceptance,
)
from giant_python.models.params import SiloParams


def test_silo_params_evidence_test() -> None:
    """The evidence test is off by default with both baselines.

    It was on with the network's (min_source_event_rate 2 per minute) until its seeding
    became the precision map, and reaches only the collect stage's settings when on.
    """
    default = SiloParams()
    assert default.min_source_snr == 0 and default.min_source_event_rate == 0
    assert "min_source_snr" not in default.stage_settings("collect")
    assert "min_source_event_rate" not in default.stage_settings("collect")
    net = SiloParams(baseline_source="network")
    assert net.min_source_snr == 0 and net.min_source_event_rate == 0
    assert "min_source_event_rate" not in net.stage_settings("collect")
    rate = SiloParams(baseline_source="network", min_source_event_rate=2.0)
    assert rate.stage_settings("collect")["min_source_event_rate"] == 2.0
    assert "min_source_event_rate" not in rate.stage_settings("plan")
    on = SiloParams(min_source_snr=2.0, min_source_event_rate=1.5)
    assert on.stage_settings("collect")["min_source_snr"] == 2.0
    assert on.to_matlab(2, 80.0)["minSourceSNR"] == 2.0
    assert on.to_matlab(2, 80.0)["minSourceEventRate"] == 1.5
    for bad in ({"min_source_snr": -1.0}, {"min_source_event_rate": -1}):
        with pytest.raises(ValueError):
            SiloParams(**bad)


def test_seed_heights() -> None:
    """A source's seed height: the second-largest 3 x 3 value around its pixel.

    In robust SDs above the image's median (NaN left out).
    """
    from giant_python.extraction.raster.peaks import _MAD_SCALE
    from giant_python.extraction.raster.seeding import seed_heights

    rng = np.random.default_rng(3)
    im = rng.standard_normal((40, 50))
    mu = np.median(im)
    sigma = np.median(np.abs(im - mu)) / _MAD_SCALE
    im[10, 10], im[10, 11] = 50.0, 9.0 * sigma + mu  # second largest: 9 SDs
    im[0, 0], im[0, 1], im[1, 0], im[1, 1] = 40.0, 30.0, np.nan, np.nan
    h = seed_heights(im, np.array([10, 0, 25]), np.array([10, 0, 30]))
    # the planted values barely move the image's median and MAD
    vals = im[np.isfinite(im)]
    mu = np.median(vals)
    sigma = np.median(np.abs(vals - mu)) / _MAD_SCALE
    win = np.sort(im[24:27, 29:32].ravel())
    np.testing.assert_allclose(
        h, [(im[10, 11] - mu) / sigma, (30.0 - mu) / sigma, (win[-2] - mu) / sigma]
    )
    assert np.isnan(seed_heights(np.full((5, 5), np.nan), [2], [2])).all()
    assert np.isnan(seed_heights(np.ones((5, 5)), [2], [2])).all()


def test_silo_params_evidence_margin() -> None:
    """The evidence test judges sources seeded below peak_th + 2 by default.

    The margin enters the collect hash and the params struct only when the
    test is on, so MATLAB's settings keep both.
    """
    m = SiloParams()
    assert m.evidence_margin == 2.0 and not m.evidence_test
    assert "evidence_margin" not in m.stage_settings("collect")
    assert "evidenceMargin" not in m.to_matlab(2, 80.0)
    assert not SiloParams(baseline_source="network").evidence_test
    # the Gaussian seeding with the test on (the network's defaults until 2026-12-11)
    gauss = dict(peak_method="getactimpeaks", min_source_event_rate=2.0)
    net = SiloParams(baseline_source="network", **gauss)
    assert net.evidence_test and net.evidence_judge_below == 5.0
    assert net.stage_settings("collect")["evidence_margin"] == 2.0
    assert net.to_matlab(2, 80.0)["evidenceMargin"] == 2.0
    # seeds from the recorded events are not the activity image's: every source is judged
    for method in (None, "precision_map"):
        events = SiloParams(
            baseline_source="network", min_source_event_rate=2.0, peak_method=method
        )
        assert events.evidence_test and events.evidence_judge_below is None
    every = SiloParams(baseline_source="network", evidence_margin=None, **gauss)
    assert every.evidence_judge_below is None
    assert every.to_matlab(2, 80.0)["evidenceMargin"] == np.inf
    assert every.stage_settings("collect") != net.stage_settings("collect")
    with pytest.raises(ValueError):
        SiloParams(evidence_margin=-1.0)


def test_amplitude_rule_pixel_keeps_sharp_peaks() -> None:
    """The 'pixel' amplitude rule keeps sharp peaks that MATLAB's test drops.

    MATLAB's final test (a 2 x 2 pixel mean of the Gaussian) drops a sharp
    peak whose own pixel is well above the threshold; 'pixel' keeps it, and
    drops a peak whose own pixel is below.
    """
    from giant_python.extraction.raster.peaks import _finish

    theta = np.array([[0.9, 10.0, 10.0, 0.3], [0.1, 20.0, 20.0, 0.3]])
    excl = np.zeros((30, 30), bool)
    assert _finish(theta, 0.22, excl, False).shape[0] == 0
    kept = _finish(theta, 0.22, excl, False, "pixel")
    np.testing.assert_allclose(kept[:, 1:3], [[9.0, 9.0]])
    with pytest.raises(ValueError):
        get_act_im_peaks(np.zeros((10, 10)), 3.0, amplitude_rule="area")
    with pytest.raises(ValueError):
        PlanParams(seed_amplitude_rule="area")
    p = SiloParams(seed_amplitude_rule="pixel")
    assert p.plan_params().seed_amplitude_rule == "pixel"
    assert "seed_amplitude_rule" in p.stage_settings("plan")
    assert "seed_amplitude_rule" not in SiloParams().stage_settings("plan")


def test_pixel_rule_uses_the_fits_pixel_edges() -> None:
    """Beside a gap in the imaged columns the fits' pixel is wider.

    The 'pixel' rule integrates the same wider pixel.
    """
    from giant_python.extraction.raster.peaks import _finish, _pixel_bounds

    finite = np.ones((20, 20), bool)
    finite[:, 11:14] = False  # a gap of 3 columns right of column 10
    (ylo, yhi), (xlo, xhi) = _pixel_bounds(finite)
    np.testing.assert_allclose([ylo[5], yhi[5]], [5.5, 6.5])
    assert xhi[10] - xlo[10] == pytest.approx(2.5)  # midpoint to column 15
    theta = np.array([[0.3, 10.0, 11.4, 0.6]])  # 1-based centre in col 11
    excl = np.zeros((20, 20), bool)
    unit = _finish(theta, 0.22, excl, False, "pixel")
    wide = _finish(theta, 0.22, excl, False, "pixel", 0.0, ((ylo, yhi), (xlo, xhi)))
    assert unit.shape[0] == 0 and wide.shape[0] == 1


def test_plans_and_jobs_with_the_removed_null_thresholds_load() -> None:
    """A plan or a solve job written with the null seed thresholds still loads.

    The removed fields are left out (a plan keeps its seeds; a solve does not depend on them).
    """
    from dataclasses import asdict

    from giant_python.pipeline.silo_solve import job_params

    saved = asdict(PlanParams())
    saved.update(seed_acceptance="null", seed_false_per_field=2.0)
    assert PlanParams(**_saved_params(json.dumps(saved))) == PlanParams()
    params = asdict(SiloParams())
    params.update(seed_acceptance="null", seed_false_per_field=2.0, localization_keep_null=True)
    assert job_params({"params": params}) == SiloParams()


def test_collect_refuses_plans_seeded_with_the_removed_null_thresholds(tmp_path: Path) -> None:
    """A plan seeded with the null thresholds is named, so collection can refuse it.

    The evidence test judged all of its sources; today it would exempt the strong ones.
    """
    from dataclasses import asdict

    for value, expected in (("null", "null"), ("null_sd", "null_sd"), ("image", None)):
        saved = asdict(PlanParams())
        saved.update(seed_acceptance=value)
        f = tmp_path / f"plan_{value}.h5"
        with h5py.File(f, "w") as h:
            h.attrs["params"] = json.dumps(saved)
        assert removed_seed_acceptance(f) == expected
    f = tmp_path / "plan_new.h5"
    with h5py.File(f, "w") as h:
        h.attrs["params"] = json.dumps(asdict(PlanParams()))
    assert removed_seed_acceptance(f) is None
