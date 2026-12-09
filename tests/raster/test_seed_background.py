"""The HDBSCAN seeding's background test (hdbscan_threshold='background')
and its weights, against the bootstrap null's recorded maxima."""

from dataclasses import asdict

import numpy as np
import pytest
from scipy import stats

from giant_python.extraction.raster.censor import record_arrays
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
)
from giant_python.extraction.raster.plan import PlanParams, plan_path
from giant_python.extraction.raster.seed_clusters import (
    BRIGHTNESS_BANDS,
    brightness_bands,
    cluster_seeds,
    event_weights,
    excess_tail,
    null_events,
    smallest_significant,
)
from giant_python.models.params import SiloParams

from .test_seed_clusters import _cloud, _events, _join

pytest.importorskip("fast_hdbscan")

BG = dict(peak_method="hdbscan", hdbscan_threshold="background")


def test_precision_weights_rise_as_u2_and_level_off():
    """1 at the cut, about u**2 for weak events, flat for bright ones."""
    p = PlanParams(hdbscan_weight="precision")
    u = np.array([6.0, 7.0, 12.0, 40.0, 400.0])
    w = event_weights(u, 6.0, p)
    assert w[0] == pytest.approx(1.0)
    assert np.all(np.diff(w) > 0)
    f2, c = 0.3**2, 6.0
    assert w[-1] == pytest.approx((f2 + 1.0) / (f2 + (c / 400) ** 2))
    assert w[3] / w[0] < 0.25 * (40 / 6) ** 2  # u2 would give 44
    assert w[1] == pytest.approx((7 / 6) ** 2, rel=0.05)
    np.testing.assert_allclose(
        event_weights(u, 6.0, PlanParams()), (u / 6.0) ** 2
    )


def test_excess_tail_is_the_poisson_tail_for_unit_weights():
    """Events of weight 1 (variance equal to the mean): the tail of a
    Poisson count; an empty background leaves nothing below anything."""
    for mean in (0.3, 2.0, 15.0):
        for k in (1, 3, 8, 30):
            assert excess_tail(k, mean, mean) == pytest.approx(
                stats.poisson.sf(k - 1, mean), rel=1e-6, abs=1e-300
            )
    assert excess_tail(1.0, 0.0, 0.0) == 0.0
    assert excess_tail(0.0, 0.0, 0.0) == 1.0


def test_smallest_significant_weight():
    """The least weight whose tail is at most alpha, by bisection."""
    for mean, var in ((0.5, 0.6), (4.0, 6.0), (40.0, 55.0)):
        w = smallest_significant(mean, var, 1e-4)
        assert excess_tail(w, mean, var) <= 1e-4
        assert excess_tail(w * 0.98, mean, var) > 1e-4


def test_brightness_bands_are_quantiles():
    """Equal counts per band over the finite pixels, -1 elsewhere."""
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 1, (40, 50))
    img[:3] = np.nan
    band = brightness_bands(img)
    assert np.all(band[:3] == -1)
    counts = np.bincount(band[band >= 0], minlength=BRIGHTNESS_BANDS)
    assert counts.size == BRIGHTNESS_BANDS
    assert counts.max() - counts.min() <= 1
    order = np.argsort(img[3:].ravel())
    assert np.all(np.diff(band[3:].ravel()[order]) >= 0)


def _scene(rng, trials, shape=(60, 60), rate=0.05):
    """A source at (30, 30) firing 6 events of u 7-9 per trial over
    uniform noise events (u 6-6.6, ``rate`` per pixel per trial), and the
    null: the same noise drawn again."""
    n_noise = rng.poisson(rate * shape[0] * shape[1] * trials)
    noise = _events(
        rng.uniform(0, shape[0] - 1, (n_noise, 2)),
        rng.uniform(6.0, 6.6, n_noise),
    )
    src = _events(_cloud(rng, (30, 30), 6 * trials, 0.6), 0)
    src["u"] = rng.uniform(7.0, 9.0, 6 * trials)
    n_null = rng.poisson(rate * shape[0] * shape[1] * trials)
    null = dict(
        pos=rng.uniform(0, shape[0] - 1, (n_null, 2)),
        u=rng.uniform(6.0, 6.6, n_null),
        draws=1,
        cut=6.0,
    )
    return _join(src, noise), null


@pytest.mark.parametrize("weight", ["u2", "precision"])
def test_background_test_keeps_one_source_for_every_session_size(weight):
    """Sessions of 5 to 40 trials of the same scene: one seed, at the
    source, at every size; HDBSCAN's sizes grow with the background (the
    fixed sizes stay at 8)."""
    act = np.zeros((60, 60))
    p = PlanParams(hdbscan_weight=weight, **BG)
    sizes = []
    for trials in (5, 10, 20, 40):
        rng = np.random.default_rng(trials)
        ev, null = _scene(rng, trials)
        seeds, info = cluster_seeds(ev, act, None, p, 6.0, None, null)
        assert len(seeds) == 1, trials
        assert np.hypot(seeds[0, 1] - 30, seeds[0, 2] - 30) < 0.5
        sizes.append(info["min_cluster_size"])
        assert info["cluster_accepted"].sum() >= 1
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]


def test_background_test_leaves_pure_noise_nearly_empty():
    """Noise events and a null of the same noise: about
    hdbscan_false_per_field (1) false clusters per path at most, over
    paths of 5 and 40 trials."""
    act = np.zeros((60, 60))
    p = PlanParams(**BG)
    false = 0
    for i in range(12):
        rng = np.random.default_rng(100 + i)
        ev, null = _scene(rng, 5 if i % 2 else 40)
        ev = {k: v[6 * (5 if i % 2 else 40) :] for k, v in ev.items()}
        ev["rows"] = np.arange(len(ev["u"]))
        seeds, _ = cluster_seeds(ev, act, None, p, 6.0, None, null)
        false += len(seeds)
    assert false <= 12


def test_brightness_bands_follow_where_the_noise_is():
    """Noise only on the bright half of the field: with the brightness
    bands its rate there is the bright half's, so the background test
    keeps the source in the dark half and no clump of the noise; without
    bands (one rate over the field) the noise's clumps pass."""
    rng = np.random.default_rng(3)
    act = np.zeros((60, 60))
    bright = np.zeros((60, 60))
    bright[:, 30:] = 1.0
    bright += rng.uniform(0, 1e-3, bright.shape)

    def noise(n):
        """Events scattered over the bright half."""
        return np.column_stack([rng.uniform(0, 59, n), rng.uniform(30, 59, n)])

    ev = _join(
        _events(_cloud(rng, (20, 12), 25, 0.5), 7.5),
        _events(noise(1800), rng.uniform(6.0, 6.6, 1800)),
    )
    null = dict(
        pos=noise(1800), u=rng.uniform(6.0, 6.6, 1800), draws=1, cut=6.0
    )
    p = PlanParams(**BG)
    seeds, _ = cluster_seeds(ev, act, None, p, 6.0, bright, null)
    assert len(seeds) == 1
    assert np.hypot(seeds[0, 1] - 20, seeds[0, 2] - 12) < 0.5
    flat, _ = cluster_seeds(ev, act, None, p, 6.0, None, null)
    assert len(flat) > len(seeds)


def test_background_test_counts_no_neighbour_events():
    """Two sources 2.5 px apart: each cluster's test weight and count are
    those of its own and the unclustered events within test_px of its
    members' centroid, never the neighbour's (some of which lie in its
    disc)."""
    rng = np.random.default_rng(7)
    act = np.zeros((60, 60))
    ev, null = _scene(rng, 20)
    other = _events(_cloud(rng, (30, 32.5), 120, 0.6), 0)
    other["u"] = rng.uniform(7.0, 9.0, 120)
    ev = _join(ev, other)
    p = PlanParams(hdbscan_weight="precision", **BG)
    _, info = cluster_seeds(ev, act, None, p, 6.0, None, null)
    labels, w = info["label"], info["weight"]
    n = len(info["cluster_test_weight"])
    assert n >= 2
    px = np.rint(ev["pos"]).astype(int)
    borrowed = 0
    for j in range(n):
        m = labels == j
        cen = (w[m, None] * ev["pos"][m]).sum(0) / w[m].sum()
        near = np.hypot(*(px - np.rint(cen)).T) <= p.hdbscan_test_px + 1e-9
        mine = near & ((labels == j) | (labels < 0))
        assert info["cluster_test_weight"][j] == pytest.approx(w[mine].sum())
        assert info["cluster_test_events"][j] == np.count_nonzero(mine)
        borrowed += np.count_nonzero(near & (labels >= 0) & (labels != j))
    assert borrowed > 0  # the neighbours' discs do overlap


class _Identity:
    """A warp that leaves every trial where it is."""

    def __init__(self, n):
        """Every trial aligned."""
        self.aligned = np.ones(n, bool)
        self.affine = np.tile([[1.0, 0, 0], [0, 1.0, 0]], (n, 1, 1))

    def coords(self, t, r, c):
        """Identity mapping of trial ``t``'s coordinates."""
        return np.asarray(r, float), np.asarray(c, float)


def _null_record(rows, cols, narrow, draws=1):
    """A null record of maxima at ``rows, cols`` (``narrow`` flags)."""
    n = len(rows)
    return dict(
        null_draws=np.asarray(draws),
        null_row=np.asarray(rows, np.int32),
        null_col=np.asarray(cols, np.int32),
        null_cen_dr=np.full(n, 0.25),
        null_cen_dc=np.full(n, -0.25),
        null_u=np.full(n, 6.5, np.float32),
        # the statistics of the narrow rule (sharp > 0.8, decay < 0.3)
        null_sharp=np.where(narrow, 0.9, 0.5),
        null_decay=np.where(narrow, 0.1, 0.5),
        # the flags as localized (the plan applies the rule itself)
        null_narrow=np.zeros(n, bool),
    )


def test_null_events_of_the_combined_trials_without_narrow_ones():
    """Centroids in the consensus frame, only the combined trials, the
    narrow rule's maxima left out (by the current settings, not the
    localized flags); None when a combined trial has no null record or
    none with the decay."""
    lp = RasterLocalizationParams(censor="both", censor_scope="recording")
    records = [
        _null_record([5, 6], [7, 8], [False, True]),
        _null_record([9], [10], [False]),
        _null_record([11], [12], [False]),
    ]
    censor = dict(records=records, params=lp)
    out = null_events(censor, _Identity(3), np.zeros((3, 2)), [0, 2])
    np.testing.assert_allclose(out["pos"], [[5.25, 6.75], [11.25, 11.75]])
    assert out["draws"] == 1 and out["cut"] == 6.0
    # the plan's own sharpness threshold (plan-only in the recording scope)
    lp_sharp = RasterLocalizationParams(
        censor="both", censor_scope="recording", censor_sharp=0.95
    )
    out = null_events(
        dict(records=records, params=lp_sharp),
        _Identity(3),
        np.zeros((3, 2)),
        [0, 2],
    )
    assert len(out["u"]) == 3
    del records[2]["null_decay"]
    assert null_events(censor, _Identity(3), np.zeros((3, 2)), [0, 2]) is None
    records[2] = dict(u=np.zeros(0))
    assert null_events(censor, _Identity(3), np.zeros((3, 2)), [0, 2]) is None
    lp_wide = RasterLocalizationParams(censor="wide", censor_scope="recording")
    censor = dict(records=records[:2], params=lp_wide)
    out = null_events(censor, _Identity(2), np.zeros((2, 2)), [0])
    assert len(out["u"]) == 2  # the narrow rule is off


def test_record_arrays_carry_the_null_maxima():
    """``null_*`` arrays concatenated over the draws, and none without a
    recorded null."""
    m = dict(
        draw=np.zeros(2, np.int16),
        frame=np.array([3, 4], np.int32),
        row=np.array([1, 2], np.int32),
        col=np.array([5, 6], np.int32),
        u=np.array([6.1, 7.0], np.float32),
        narrow=np.array([False, True]),
        cen_dr=np.zeros(2),
        cen_dc=np.zeros(2),
        sharp=np.zeros(2),
        decay=np.full(2, 0.5),
        m_major=np.ones(2),
        m_minor=np.ones(2),
        theta=np.zeros(2),
    )
    m2 = {k: v[:1] for k, v in m.items()}
    m2["draw"] = np.ones(1, np.int16)
    out = record_arrays(dict(null_maxima=[m, m2], null_draws=2))
    assert int(out["null_draws"]) == 2
    np.testing.assert_array_equal(out["null_row"], [1, 2, 1])
    np.testing.assert_array_equal(out["null_draw"], [0, 0, 1])
    np.testing.assert_array_equal(out["null_decay"], [0.5, 0.5, 0.5])
    assert not any(k.startswith("null_") for k in record_arrays({}))


def test_background_test_needs_the_bootstrap_null():
    """The test needs the bootstrap null, whose maxima the localization
    then records (and only then)."""
    kw = dict(
        peak_method="hdbscan",
        localization_censor="both",
        localization_censor_scope="recording",
        hdbscan_threshold="background",
    )
    with pytest.raises(ValueError, match="bootstrap"):
        SiloParams(**kw, localization_null="none")
    p = SiloParams(**kw, localization_null="bootstrap")
    assert p.localization_censor_record_null is True
    assert p.localization_params(80.0).censor_record_null is True
    assert p.stage_settings("localize")["localization_censor_record_null"]
    with pytest.raises(ValueError, match="record_null"):
        SiloParams(
            **kw,
            localization_null="bootstrap",
            localization_censor_record_null=False,
        )
    fixed = SiloParams(
        peak_method="hdbscan",
        localization_censor="both",
        localization_censor_scope="recording",
    )
    assert fixed.localization_censor_record_null is False
    assert "localization_censor_record_null" not in fixed.stage_settings(
        "localize"
    )


def _plan_censor(with_null):
    """The plan test's scene (test_seed_clusters) with its recorded events
    and, optionally, a null of the same noise."""
    from giant_python.extraction.raster.censor_recording import (
        pooled_thresholds,
    )

    from .test_censor_recording import _events as rec_events
    from .test_raster_plan import SHIFTS, SOURCES, _synthetic_trials

    trials = _synthetic_trials()
    shape = trials[0].act_im.shape
    rng = np.random.default_rng(4)
    records = []
    for t in range(5):
        pos = np.vstack(
            [_cloud(rng, s + SHIFTS[t], 8, 0.25) for s in SOURCES]
            + [rng.uniform([8, 8], [56, 76], (30, 2))]
        )
        u = np.r_[rng.uniform(8, 10, 8 * len(SOURCES)), np.full(30, 6.0)]
        m = np.full(len(u), 1.4)
        rec = rec_events(pos[:, 0], pos[:, 1], u, m, m - 0.02)
        rec["weight"] = np.full(shape, 0.01, np.float32)
        if with_null:
            npos = rng.uniform([8, 8], [56, 76], (30, 2))
            rec.update(
                _null_record(
                    np.floor(npos[:, 0]), np.floor(npos[:, 1]), [False] * 30
                )
            )
            rec["null_u"] = np.full(30, 6.0, np.float32)
        records.append(rec)
    lp = RasterLocalizationParams(censor="both", censor_scope="recording")
    censor = dict(
        records=records, pooled=pooled_thresholds(records, lp), params=lp
    )
    return trials, censor, SOURCES


def test_plan_seeds_with_the_background_test():
    """Through plan_path with the null's maxima recorded: a seed at each
    of the scene's sources and the test's information; without them the
    plan stops."""
    trials, censor, sources = _plan_censor(True)
    details = {}
    plan = plan_path(
        trials,
        params=PlanParams(hdbscan_weight="precision", **BG),
        censor=censor,
        details=details,
    )
    assert len(plan.source_rows) == len(sources)
    info = details["seed_info"]
    assert info["hdbscan_null_events"] > 0
    assert info["hdbscan_cluster_accepted"].sum() >= len(sources)
    trials, censor, _ = _plan_censor(False)
    with pytest.raises(ValueError, match="bootstrap null"):
        plan_path(trials, params=PlanParams(**BG), censor=censor)


def test_localization_records_the_null_maxima():
    """Recording scope with censor_record_null: the bootstrap null's strong
    maxima in the censor's state and its record (``null_*``); the data's
    record and the calibrated activity image as without them."""
    from giant_python.extraction.raster.localization import localize_sources

    rng = np.random.default_rng(7)
    T, R, C = 400, 24, 30
    base = np.full((T, R, C), 5.0, np.float32)
    movie = rng.poisson(base).astype(np.float32)
    movie[200, 12, 15] += 80.0
    out = {}
    for flag in (True, False):
        p = RasterLocalizationParams(
            surround=False,
            null="bootstrap",
            censor="both",
            censor_scope="recording",
            censor_record_null=flag,
        )
        out[flag] = localize_sources(
            movie, None, p, base.copy(), find_peaks=False
        )
    on, off = out[True].info["censor"], out[False].info["censor"]
    assert "null_maxima" not in off
    assert on["null_draws"] == 1 and len(on["null_maxima"]) == 1
    rec = record_arrays(on)
    assert rec["null_u"].size > 0 and np.all(rec["null_u"] >= 6.0)
    assert rec["null_row"].shape == rec["null_cen_dr"].shape
    assert rec["null_decay"].shape == rec["null_u"].shape
    np.testing.assert_array_equal(on["u"], off["u"])
    np.testing.assert_array_equal(out[True].act_im, out[False].act_im)


def test_recorded_nulls_have_a_seed_per_trial_path(monkeypatch):
    """With the null's maxima recorded (the background test) each
    trial-path's null gets its own seeds (trial_null_seed), as with
    localization_keep_null; without either all share the base seed."""
    from giant_python.extraction.raster import trial as trial_mod
    from giant_python.pipeline import silo

    class _Seen(Exception):
        """Raised with the null seed the localization got."""

    def fake_localize_trial(moco_dir, movie, num_channels, lp, **kw):
        """Stops the localization, reporting its null seed."""
        raise _Seen(lp.null_seed)

    monkeypatch.setattr(trial_mod, "localize_trial", fake_localize_trial)

    def seed(params, unit):
        """The null seed of one trial-path job."""
        job = dict(
            unit=unit,
            params=asdict(params),
            moco_dir="",
            movie="",
            num_channels=1,
            baseline_dir=None,
            align_hz=80.0,
            fit_peaks=False,
        )
        with pytest.raises(_Seen) as got:
            silo._localize_job(job)
        return got.value.args[0]

    kw = dict(
        peak_method="hdbscan",
        localization_censor="both",
        localization_censor_scope="recording",
        localization_null="bootstrap",
    )
    bg = SiloParams(**kw, hdbscan_threshold="background")
    assert bg.localization_censor_record_null
    base = bg.localization_null_seed
    seeds = {seed(bg, (d, t)) for d in range(2) for t in range(3)}
    assert len(seeds) == 6 and base not in seeds
    assert seed(bg, (1, 2)) == silo.trial_null_seed(
        base, 1, 2, draws=bg.localization_null_draws
    )
    fixed = SiloParams(**kw)
    assert {seed(fixed, (d, 0)) for d in range(2)} == {base}


def test_plan_settings_hold_only_the_settings_in_use():
    """The plan's settings (its hash) and the check of a plan's seeding
    take only the clustering settings that its features, weight and
    threshold use, and never localization_censor_record_null (a record's
    contents, which the plan reads)."""
    from dataclasses import replace

    from giant_python.pipeline.silo import check_plan_seeding

    censor = dict(
        localization_censor="both",
        localization_censor_scope="recording",
        localization_null="bootstrap",
    )
    # a recording-scope plan without HDBSCAN: as before record_null existed
    gaip = SiloParams(**censor)
    assert "localization_censor_record_null" not in gaip.stage_settings("plan")
    fixed = SiloParams(**censor, peak_method="hdbscan")
    bg = replace(
        fixed,
        hdbscan_threshold="background",
        hdbscan_weight="precision",
        localization_censor_record_null=True,
    )
    pos = replace(fixed, hdbscan_features="position")
    for p, unused, used in (
        (fixed, "hdbscan_precision_c", "hdbscan_min_cluster_size"),
        (fixed, "hdbscan_test_px", "hdbscan_max_core_px"),
        (bg, "hdbscan_min_cluster_size", "hdbscan_test_px"),
        (bg, "hdbscan_max_core_px", "hdbscan_precision_c"),
        (pos, "hdbscan_shape_scale", "hdbscan_epsilon_px"),
    ):
        for name, same in ((unused, True), (used, False)):
            q = replace(p, **{name: getattr(p, name) * 2})
            assert (
                q.stage_settings("plan") == p.stage_settings("plan")
            ) == same, name

        class _Plan:
            """A plan with these settings."""
            params = p.plan_params()

        check_plan_seeding("plan", _Plan, replace(p, **{unused: 99}))
        with pytest.raises(ValueError, match=used):
            check_plan_seeding("plan", _Plan, replace(p, **{used: 99}))
    assert "localization_censor_record_null" not in bg.stage_settings("plan")


def test_events_from_the_plans_cut():
    """A record made with a lower cut (which the plan accepts) gives the
    clustering and the background only the maxima from the plan's cut on,
    as a localization at that cut would."""
    from giant_python.extraction.raster.seed_clusters import path_events

    low = RasterLocalizationParams(censor="both", censor_scope="recording")
    high = RasterLocalizationParams(
        censor="both", censor_scope="recording", censor_u=8.0
    )
    u = np.array([6.5, 7.5, 9.0])
    rec = dict(
        row=np.array([5, 9, 12]),
        col=np.array([7, 3, 11]),
        cen_dr=np.zeros(3),
        cen_dc=np.zeros(3),
        theta=np.zeros(3),
        sharp=np.full(3, 0.3),
        m_major=np.full(3, 1.4),
        m_minor=np.full(3, 1.38),
    )
    table = dict(
        trial=np.zeros(3, int),
        index=np.arange(3),
        cons_row=rec["row"].astype(float),
        cons_col=rec["col"].astype(float),
        censored=np.zeros(3, np.int8),
        u=u,
    )
    for lp, n in ((low, 3), (high, 1)):
        ev = path_events(
            dict(records=[rec], params=lp),
            table,
            _Identity(1),
            np.zeros((1, 2)),
            [0],
        )
        assert len(ev["u"]) == n and ev["u"].min() >= 6.0
    nulls = [_null_record([5, 6], [7, 8], [False, False])]  # u 6.5
    args = (_Identity(1), np.zeros((1, 2)), [0])
    assert len(null_events(dict(records=nulls, params=low), *args)["u"]) == 2
    out = null_events(dict(records=nulls, params=high), *args)
    assert len(out["u"]) == 0 and out["cut"] == 8.0
