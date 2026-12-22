"""Tests of seeding by the events a maximum has beyond its surroundings (seed_min_own_rate)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from giant_python.extraction.raster import precision_map as pm
from giant_python.extraction.raster.plan import (
    _PRECISION_MAP_FIELDS,
    PlanParams,
    _saved_params,
)
from giant_python.models.params import SiloParams
from giant_python.pipeline.silo import check_plan_seeding

SHAPE = (48, 64)
TRIALS = 12
SITES = np.array([[12.3, 14.2], [12.0, 40.4], [30.6, 20.1], [35.2, 48.7], [20.4, 55.3]])
NONE = np.zeros((0, 2))
AT = [20.0, 31.0]
EVERYWHERE = np.ones((40, 50), bool)


def _band(sd: float) -> np.ndarray:
    """Return a dendrite: a band along the row 24, 1 on its axis.

    Returns
    -------
    ndarray
        The image.
    """
    row = np.arange(SHAPE[0])[:, None]
    return np.broadcast_to(np.exp(-0.5 * ((row - 24.0) / sd) ** 2), SHAPE).copy()


def _ripple() -> np.ndarray:
    """Return a field that varies by 0.3 (SD) around 1 from place to place.

    Returns
    -------
    ndarray
        The image.
    """
    r = ndimage.gaussian_filter(np.random.default_rng(3).normal(size=SHAPE), 1.5)
    return np.clip(1.0 + 0.3 * r / r.std(), 0.3, None)


def _scene(
    glow: np.ndarray, sites: np.ndarray, rates: object, minutes: float, seed: int = 0
) -> dict[str, np.ndarray]:
    """Draw a path's events: a glow (events / px² / min) and point sources (events / min) on it.

    Returns
    -------
    dict of ndarray
        pos, u and trial, as decide_path's table has them.
    """
    rng = np.random.default_rng(seed)
    total = minutes * TRIALS
    n = rng.poisson(glow * total)
    row, col = np.nonzero(n)
    row, col = np.repeat(row, n[row, col]), np.repeat(col, n[row, col])
    pos = [np.column_stack([row, col]) + rng.uniform(-0.5, 0.5, (row.size, 2))]
    u = [6.0 + rng.exponential(1.0, row.size)]
    for at, rate in zip(sites, np.broadcast_to(rates, len(sites))):
        k = rng.poisson(rate * total)
        s = 6.0 + rng.exponential(4.0, k)
        sd = np.sqrt(0.3**2 + pm.event_variance(s))
        pos.append(at + rng.standard_normal((k, 2)) * sd[:, None])
        u.append(s)
    pos, u = np.vstack(pos), np.concatenate(u)
    inside = (pos > -0.5).all(1) & (pos < np.array(SHAPE) - 0.5).all(1)
    pos, u = pos[inside], u[inside]
    return {
        "cons_row": pos[:, 0], "cons_col": pos[:, 1], "u": u,
        "trial": rng.integers(0, TRIALS, len(u)), "censored": np.zeros(len(u), int),
    }  # fmt: skip


def _seeds(
    table: dict,
    minutes: float,
    info: dict | None = None,
    act: np.ndarray | None = None,
    **settings: object,
) -> np.ndarray:
    """Seed a synthetic path.

    Returns
    -------
    ndarray
        The seeds.
    """
    act = np.ones(SHAPE) if act is None else act
    settings = {"min_own_rate": 0.35} | settings
    return pm.precision_map_seeds(
        table, 6.0, np.repeat(act[None], TRIALS, axis=0), np.arange(TRIALS),
        [np.zeros(int(minutes * 60 * 80), bool)] * TRIALS, 80.0, act, None, info=info, **settings,
    )  # fmt: skip


def _found(seeds: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Return which sites have a seed within 0.7 px.

    Returns
    -------
    ndarray of bool
        One per site.
    """
    if len(seeds) == 0:
        return np.zeros(len(sites), bool)
    return np.hypot(*(seeds[:, None, 1:3] - sites[None]).transpose(2, 0, 1)).min(0) < 0.7


def _own(
    by_pixel: np.ndarray,
    height: float = 2.0,
    n: int = 100,
    at: list = AT,
    imaged: np.ndarray = EVERYWHERE,
) -> float:
    """Return the own rate of a maximum of a given height with n equal events at it.

    Returns
    -------
    float
        The rate.
    """
    L = np.kron(by_pixel, np.ones((pm.GRID, pm.GRID)))
    pos = np.repeat([at], n, axis=0).reshape(-1, 2)
    return pm.own_rate(L, np.array([at]), np.array([height]), pos, np.full(n, 0.1), imaged)[0]


def test_own_rate_of_a_known_map() -> None:
    """The height less two standard errors, less what the map keeps on both sides."""
    flat = np.full((40, 50), 0.4)
    row, col = np.indices((40, 50)) - np.array(AT, int)[:, None, None]
    assert _own(flat) == pytest.approx(1.6 - 0.4)  # 100 events: the error is a tenth
    assert _own(flat, n=400) == pytest.approx(1.8 - 0.4)
    assert _own(flat, height=50.0, n=4) == pytest.approx(-0.4)  # four say nothing
    assert np.isnan(_own(flat, n=0))
    # along a dendrite the dendrite counts, whichever way it runs
    assert _own(np.where(np.abs(row) <= 1, 1.0, flat)) == pytest.approx(1.6 - 1.0)
    assert _own(np.where(np.abs(row - col) <= 1, 1.0, flat)) == pytest.approx(1.6 - 1.0)
    slanted = np.abs(row - np.tan(np.pi / 8) * col) <= 0.8  # between two of 4 lines, on one of 8
    assert _own(np.where(slanted, 1.0, flat)) == pytest.approx(1.6 - 1.0)
    # a busy place on one side only does not
    assert _own(np.where(col > 0, 1.0, flat)) == pytest.approx(1.6 - 0.4)


def test_sides_that_were_not_imaged() -> None:
    """They say nothing: the other side decides alone, and with none there is no own rate."""
    row, col = np.indices((40, 50)) - np.array(AT, int)[:, None, None]
    dendrite = np.where(np.abs(row) <= 1, 1.0, 0.4)
    assert _own(dendrite, imaged=col < 2) == pytest.approx(1.6 - 1.0)
    assert np.isnan(_own(dendrite, imaged=np.hypot(row, col) < 2))
    # beyond the image there is nothing, not its opposite edge: a dendrite that ends in the middle
    short = np.where(col < -5, dendrite, 0.4)
    assert _own(short, at=[20.0, 0.0]) == pytest.approx(1.6 - 1.0)
    # 8 of a side's 9 samples are imaged: it counts, with the mean of those
    thin = np.where(row == 0, np.where(col > 0, 0.8, 1.0), 0.4)
    assert _own(thin, imaged=col < 4) == pytest.approx(1.6 - 0.8)


def test_events_count_by_what_they_add_to_the_height() -> None:
    """The error is that of as many equal events as would scatter as much as the height does."""
    at = np.array(AT)
    # 50 events of variance 0.1 at the maximum and 50 of variance 0.4 a pixel to its right. What
    # the map does not draw there does not count: 1000 events more than 3.5 SDs away, and 1000
    # whose trial did not image the maximum's pixel
    pos = at + np.repeat([[0, 0], [0, 1], [1.11, 0], [0.6, 0]], [50, 50, 1000, 1000], axis=0)
    var = np.repeat([0.1, 0.4, 0.1, 0.1], [50, 50, 1000, 1000])
    trial = np.repeat([0, 1], [1100, 1000])
    coverage = np.stack([EVERYWHERE, EVERYWHERE])
    coverage[1, 20, 31] = False
    g = np.array([1 / 0.1, np.exp(-0.5 / 0.4) / 0.4])
    n = 50 * g.sum() ** 2 / (g**2).sum()
    L = np.full((40 * pm.GRID, 50 * pm.GRID), 0.4)
    own = pm.own_rate(L, at[None], np.array([2.0]), pos, var, EVERYWHERE, coverage, trial)
    assert own[0] == pytest.approx(2.0 * (1 - 2 / np.sqrt(n)) - 0.4)


@pytest.mark.parametrize("sd", [0.6, 1.0, 1.5, 3.0, 7.0])
def test_a_dendrite_without_synapses_gives_no_seeds(sd: float) -> None:
    """However thin it is and however long it is watched; its synapses are found."""
    glow = _band(sd)
    for minutes in (0.5, 5.0, 15.0):
        table = _scene(glow, NONE, 0, minutes, seed=int(minutes))
        assert len(_seeds(table, minutes)) == 0
    sites = np.array([[24.2, 15.3], [24.4, 44.8], [27.5, 30.3]])
    seeds = _seeds(_scene(glow, sites, 4.0, 5.0), 5.0)
    assert _found(seeds, sites).all() and len(seeds) == 3


def test_an_uneven_glow_gives_no_seeds_with_time() -> None:
    """A glow that varies from place to place exceeds a fixed height, not its surroundings."""
    glow = 0.8 * (0.2 + 0.8 * _band(7.0)) * _ripple()
    for minutes in (0.5, 5.0, 12.0):
        table = _scene(glow, NONE, 0, minutes, seed=int(minutes))
        assert len(_seeds(table, minutes)) == 0
    assert len(_seeds(table, minutes, min_own_rate=None, trial_exponent=0.0)) > 0


def test_a_synapse_is_judged_alike_on_dim_and_bright_tissue() -> None:
    """What counts are its own events, not those of the glow under it."""
    info = {}
    seeds = _seeds(_scene(0.1 + 1.4 * _band(7.0), SITES, 3.5, 5.0), 5.0, info)
    assert _found(seeds, SITES).all() and len(seeds) == len(SITES)
    assert info["threshold"] is None and info["seeds"] == len(SITES)


def test_more_time_finds_weaker_synapses() -> None:
    """A weak synapse has too few events to be sure of at first and enough later."""
    glow = np.full(SHAPE, 0.1)
    found = [
        np.mean([
            _found(_seeds(_scene(glow, SITES[:1], 2.5, m, seed=k), m), SITES[:1]).any()
            for k in range(6)
        ])
        for m in (0.2, 5.0)
    ]  # fmt: skip
    assert found[0] < 0.5 and found[1] == 1.0
    # a lone pair of events in empty tissue is no seed
    pair = {
        "cons_row": np.array([20.0, 20.1]), "cons_col": np.array([30.0, 30.0]),
        "u": np.array([12.0, 12.0]), "trial": np.array([0, 1]), "censored": np.zeros(2, int),
    }  # fmt: skip
    assert len(_seeds(pair, 0.05)) == 0


def test_pixels_imaged_for_half_of_the_time_are_surroundings() -> None:
    """Though no source is seeded where a trial did not image; the map there is a rate as well."""
    act = np.repeat(np.ones(SHAPE)[None], TRIALS, axis=0)
    act[:5, :, 32:] = np.nan  # five trials of twelve stop at column 32,
    act[:6, :, 40:] = np.nan  # six at column 40,
    act[:7, :, 50:] = np.nan  # seven at column 50
    combined = np.where(np.isfinite(act).all(0), 1.0, np.nan)
    seen = []
    real = pm.own_rate
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pm, "own_rate", lambda *a: seen.append(a[5]) or real(*a))
        pm.precision_map_seeds(
            _scene(_band(1.0), NONE, 0, 5.0), 6.0, act, np.arange(TRIALS),
            [np.zeros(2000, bool)] * TRIALS, 80.0, combined, None, min_own_rate=0.35,
        )  # fmt: skip
    assert seen[0][:, :50].all() and not seen[0][:, 50:].any()


def test_a_shoulder_needs_a_rate_of_its_own_and_its_own_test() -> None:
    """Two close synapses are two seeds, unless the shoulder fails one of the two tests."""
    sites = np.array([[24.2, 30.1], [24.2, 31.9]])
    table = _scene(np.full(SHAPE, 0.1), sites, (6.0, 4.0), 5.0)
    info = {}
    seeds = _seeds(table, 5.0, info)
    assert len(seeds) == 2 and _found(seeds, sites).all()
    assert info["maxima"] == info["shoulders"] == info["shoulder_seeds"] == 1
    # its source must be needed (seed_shoulder_gain)
    seeds = _seeds(table, 5.0, info, shoulder_gain=np.inf)
    assert len(seeds) == 1 and _found(seeds, sites)[0]
    assert info["shoulders"] == 1 and info["shoulder_seeds"] == 0
    # it must stand out from its surroundings by the limit: the lower of the two does not
    L = pm.precision_map(
        SHAPE, np.column_stack([table["cons_row"], table["cons_col"]]), table["u"], table["trial"],
        np.ones((TRIALS, *SHAPE), bool), np.full(TRIALS, 5.0), np.arange(TRIALS),
    )  # fmt: skip
    pos = np.column_stack([table["cons_row"], table["cons_col"]])
    rc, height, prominent = pm.map_maxima(L, shoulders=True)
    own = pm.own_rate(L, rc, height, pos, pm.event_variance(table["u"]), np.ones(SHAPE, bool))
    lower = own[np.hypot(*(rc - sites[1]).T).argmin()]
    assert not prominent[np.hypot(*(rc - sites[1]).T).argmin()]
    assert 0.35 < lower < own[np.hypot(*(rc - sites[0]).T).argmin()]
    seeds = _seeds(table, 5.0, info, min_own_rate=1.01 * lower)
    assert len(seeds) == 1 and _found(seeds, sites)[0]
    assert info["shoulders"] == info["shoulder_seeds"] == 0


def test_the_plan_seeds_by_the_setting() -> None:
    """The own rate reaches the seeding through the plan."""
    from giant_python.extraction.raster.censor_recording import pooled_thresholds
    from giant_python.extraction.raster.localization import RasterLocalizationParams
    from giant_python.extraction.raster.plan import TrialImages, plan_path

    table = _scene(0.3 * _band(7.0), SITES, 5.0, 5.0, seed=7)
    pos = np.column_stack([table["cons_row"], table["cons_col"]])
    records = []
    for t in range(TRIALS):
        k = table["trial"] == t
        at = np.rint(pos[k]).astype(int)
        n = len(at)
        records.append(dict(
            frame=np.arange(n), row=at[:, 0], col=at[:, 1], u=table["u"][k].astype(np.float32),
            value=np.full(n, 10.0, np.float32), sharp=np.full(n, 0.5), decay=np.full(n, 0.4),
            amp=np.ones(n), offset=np.zeros(n), m_major=np.full(n, 1.4), m_minor=np.full(n, 1.15),
            theta=np.zeros(n), cen_dr=pos[k, 0] - at[:, 0], cen_dc=pos[k, 1] - at[:, 1],
            weight=np.full(SHAPE, 0.01, np.float32),
        ))  # fmt: skip
    rng = np.random.default_rng(4)
    bright = 100 * _band(7.0) + 60.0 * (_ripple() > 1.0) + 20.0
    trials = [
        TrialImages(
            np.stack([bright, bright], axis=2) + rng.normal(0, 0.1, (*SHAPE, 2)),
            0.001 * np.abs(rng.normal(size=SHAPE)),
            discard=np.zeros(24000, bool),
        )
        for _ in range(TRIALS)
    ]
    p = RasterLocalizationParams(null="bootstrap", censor="both", censor_scope="recording")
    censor = dict(records=records, pooled=pooled_thresholds(records, p), params=p)
    for rate, found in ((0.35, True), (50.0, False)):
        settings = PlanParams(
            peak_method="precision_map", inter_trial_alignment="rigid", seed_min_own_rate=rate
        )
        details = {}
        plan = plan_path(trials, params=settings, censor=censor, details=details)
        assert details["seed_info"]["threshold"] is None
        assert (_found(plan.seeds, SITES) == found).all()


def test_settings() -> None:
    """The own rate is off by default, leaves the plan's settings alone then, and is checked."""
    name = "seed_min_own_rate"
    dev = SiloParams(baseline_source="network")
    assert dev.seed_min_own_rate is None and name not in dev.stage_settings("plan")
    p = replace(dev, seed_min_own_rate=0.4)
    assert p.stage_settings("plan")[name] == 0.4 and p.plan_params().seed_min_own_rate == 0.4
    assert p.stage_settings("localize") == dev.stage_settings("localize")  # no new localization
    assert p.to_matlab(2, 80.0)["seedMinOwnRate"] == 0.4
    for wrong in (0.0, -1.0, True, "a", np.nan, np.inf):
        with pytest.raises(ValueError, match=name):
            SiloParams(baseline_source="network", seed_min_own_rate=wrong)
        with pytest.raises(ValueError, match=name):
            PlanParams(seed_min_own_rate=wrong)
    # plans made before it were seeded by the threshold, and other plans are written without it
    saved = PlanParams(**_saved_params('{"peak_method": "precision_map"}'))
    assert saved.seed_min_own_rate is None
    assert name in _PRECISION_MAP_FIELDS
    # a plan says what it was seeded with, in the words --set takes
    for made, asked, said in ((p, dev, "0.4"), (dev, p, "null")):
        plan = SimpleNamespace(params=made.plan_params())
        check_plan_seeding("plan", plan, made)
        with pytest.raises(ValueError, match=f"--set {name}={said}"):
            check_plan_seeding("plan", plan, asked)


def test_what_it_replaces_has_no_effect_with_an_own_rate() -> None:
    """Changing it then neither outdates a plan nor blocks collecting it."""
    dev = SiloParams(baseline_source="network")
    p = replace(dev, seed_min_own_rate=0.4)
    replaced = {"seed_threshold": 2.0, "seed_trial_exponent": 0.0}
    for name, value in replaced.items():
        assert replace(p, **{name: value}).stage_settings("plan") == p.stage_settings("plan")
        assert replace(dev, **{name: value}).stage_settings("plan") != dev.stage_settings("plan")
        check_plan_seeding(
            "plan", SimpleNamespace(params=p.plan_params()), replace(p, **{name: value})
        )
        with pytest.raises(ValueError, match=name):
            check_plan_seeding(
                "plan", SimpleNamespace(params=dev.plan_params()), replace(dev, **{name: value})
            )
    # a plan by the threshold, collected with an own rate: that is what is said first
    plan = SimpleNamespace(params=replace(dev, seed_threshold=2.0).plan_params())
    with pytest.raises(ValueError, match="--set seed_min_own_rate=null"):
        check_plan_seeding("plan", plan, p)
