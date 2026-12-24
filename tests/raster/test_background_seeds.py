"""Tests of the local-background seeding (peak_method="local_background")."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from giant_python.extraction.raster import background_seeds as bs
from giant_python.extraction.raster import precision_map as pm
from giant_python.models.params import SiloParams

from .test_precision_map import _table

SHAPE = (60, 80)
MINUTES = 10
CUT = 6.0
DISCARD = [np.zeros(4800, bool) for _ in range(MINUTES)]  # one minute per trial at 80 Hz


def _strengths(rng: np.random.Generator, n: int, source_like: float) -> np.ndarray:
    """Draw strengths: this share like a source's own, the others like the background's.

    Returns
    -------
    ndarray of shape (n,)
        The strengths.
    """
    edges = np.r_[bs.STRENGTH_EDGES[:-1], 8.0] * CUT
    out = np.zeros(n)
    own = rng.random(n) < source_like
    for m, p in ((own, bs.SOURCE_STRENGTHS), (~own, bs.BACKGROUND_STRENGTHS)):
        k = rng.choice(len(p), m.sum(), p=p / p.sum())
        out[m] = rng.uniform(edges[k], edges[k + 1])
    return out


def _events(
    rng: np.random.Generator, sources: list, rate: np.ndarray | float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Draw sources (row, col, events) over a background rate (events / px² / min).

    Returns
    -------
    pos, u : ndarray
        The events' places and strengths.
    """
    rate = np.broadcast_to(np.asarray(rate, float), SHAPE)
    n = rng.poisson(rate * MINUTES)
    row, col = np.repeat(np.indices(SHAPE).reshape(2, -1), n.ravel(), axis=1)
    pos = [np.stack([row, col], 1) + rng.uniform(-0.5, 0.5, (row.size, 2))]
    u = [_strengths(rng, row.size, 0.0)]
    for y, x, count in sources:
        k = rng.poisson(count)
        s = _strengths(rng, k, bs.SOURCE_LIKE)
        sd = np.sqrt(bs.CORE_SD_PX**2 + pm.event_variance(s))[:, None]
        pos.append(np.array([y, x]) + sd * rng.standard_normal((k, 2)))
        u.append(s)
    return np.vstack(pos), np.concatenate(u)


def _seed(pos: np.ndarray, u: np.ndarray, soma: np.ndarray | None = None, **kw: object) -> tuple:
    """Seed events that every trial imaged everywhere.

    Returns
    -------
    seeds : ndarray of shape (n, 2)
        The seeds' places.
    info : dict
        The seeding's numbers.
    """
    info: dict = {}
    table = _table(pos, u, np.arange(len(u)) % MINUTES)
    seeds = bs.background_seeds(
        table,
        CUT,
        np.zeros((MINUTES, *SHAPE)),
        np.arange(MINUTES),
        DISCARD,
        80.0,
        np.zeros(SHAPE),
        soma,
        info=info,
        **kw,
    )
    return seeds[:, 1:3], info


def _band(rate: float, row: float = 30.0, sd: float = 1.0) -> np.ndarray:
    """Return a horizontal glowing dendrite on a dark field.

    Returns
    -------
    ndarray of SHAPE
        Events / px² / min.
    """
    y = np.arange(SHAPE[0])[:, None]
    return 0.02 + rate * np.exp(-0.5 * ((y - row) / sd) ** 2) * np.ones((1, SHAPE[1]))


def test_strength_shares_are_distributions() -> None:
    """The two strength tables have one share per bin and sum to one."""
    for p in (bs.BACKGROUND_STRENGTHS, bs.SOURCE_STRENGTHS):
        assert len(p) == len(bs.STRENGTH_EDGES) - 1
        assert p.sum() == pytest.approx(1.0, abs=0.01)


def test_the_capped_strengths_of_a_source_sum_to_one() -> None:
    """The cap takes no events from a source's expected count."""
    shares = bs.BACKGROUND_STRENGTHS / bs.BACKGROUND_STRENGTHS.sum()
    ratio = bs.strength_ratios()
    assert shares @ ratio == pytest.approx(1.0)
    assert shares @ (1 + bs.SOURCE_LIKE * (ratio - 1)) == pytest.approx(1.0)
    free = bs.SOURCE_STRENGTHS / bs.BACKGROUND_STRENGTHS
    assert ratio.max() < min(1.2 * bs.MAX_RATIO, free.max())
    assert (np.diff(ratio) >= 0).all()


def test_render_is_close_to_the_events_own_gaussians() -> None:
    """The map by classes of variance agrees with one Gaussian per event."""
    rng = np.random.default_rng(0)
    pos, u = _events(rng, [(20, 20, 80), (40.3, 50.7, 40)])
    n = len(u)
    coverage = np.ones((1, *SHAPE), bool)
    exact = pm.precision_map(SHAPE, pos, u, np.zeros(n, int), coverage, np.ones(1), np.array([0]))
    quick = bs.render(SHAPE, pos, pm.event_variance(u))
    assert quick.sum() * pm.GRID_STEP**2 == pytest.approx(n, rel=0.02)
    peak = exact > 0.3 * exact.max()
    assert quick[peak] == pytest.approx(exact[peak], rel=0.04)


def test_render_leaves_out_events_outside_the_image() -> None:
    """An event beyond the edge is not drawn on it."""
    pos, var = np.array([[20.0, 20.0], [-3.0, 20.0], [20.0, SHAPE[1] + 1.0]]), np.full(3, 0.4)
    assert np.array_equal(bs.render(SHAPE, pos, var), bs.render(SHAPE, pos[:1], var[:1]))
    assert not bs.render(SHAPE, pos[1:], var[1:]).any()


def test_no_seed_on_background_alone() -> None:
    """Neither an even background nor a glowing dendrite is a source."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        for rate in (0.02, 0.5, _band(1.5)):
            assert len(_seed(*_events(rng, [], rate))[0]) == 0


def test_sources_are_found_where_they_are() -> None:
    """Sources in dark tissue are found, a pair 1.75 px apart as two."""
    rng = np.random.default_rng(1)
    truth = [(15, 15, 25), (20, 60, 200), (45, 40, 100), (45, 41.75, 100)]
    seeds, info = _seed(*_events(rng, truth))
    assert len(seeds) == len(truth)
    assert cKDTree(seeds).query([t[:2] for t in truth])[0].max() < 0.4
    assert info["kept"] == info["seeds"] == 4 and sum(info["found"]) >= 4


def test_a_source_must_exceed_its_own_dendrite() -> None:
    """The same dim source counts in dark tissue and not on a dendrite that glows as much."""
    dim, bright = 14, 120
    found = np.zeros(3)
    for seed in range(4):
        rng = np.random.default_rng(seed)
        sources = [(30, 20, dim), (10, 20, dim), (30, 60, bright)]
        seeds = _seed(*_events(rng, sources, _band(2.0)))[0]
        d = cKDTree(seeds).query([s[:2] for s in sources])[0]
        found += d < 1
    on_dendrite, in_the_dark, bright_on_dendrite = found
    assert on_dendrite == 0
    assert in_the_dark >= 3
    assert bright_on_dendrite == 4


def test_long_recordings_do_not_make_uneven_dendrites_into_sources() -> None:
    """A place 30% brighter than its dendrite gains nothing, with any number of events."""
    y, x = np.indices(SHAPE)
    spot = 1 + 0.3 * np.exp(-0.5 * ((y - 30) ** 2 + (x - 40) ** 2) / 0.6**2)
    rng = np.random.default_rng(3)
    assert len(_seed(*_events(rng, [], 20 * _band(1.5) * spot))[0]) == 0


def test_strong_events_are_better_evidence() -> None:
    """The same places are a source with a source's strengths and none with the background's."""
    rng = np.random.default_rng(4)
    pos, u = _events(rng, [(30, 40, 12)], 0.05)
    near = np.hypot(*(pos - [30, 40]).T) < 2
    weak = np.where(near, CUT * 1.02, u)
    kw = dict(own=False, uneven=0.0)
    gain = []
    for s in (u, weak):
        model = bs.EventModel(pos, s, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
        gain.append(model.gains(np.array([[30.0, 40.0]]), **kw)[0][0])
    assert gain[0] > gain[1] + 5


def test_the_gain_is_the_likelihood_ratio() -> None:
    """Without the allowance, a place's gain is the log-likelihood ratio of its best source."""
    rng = np.random.default_rng(5)
    pos, u = _events(rng, [(30, 40, 30)], 0.1)
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    place = np.array([[30.0, 40.0]])
    gain, count = model.gains(place, uneven=0.0)
    d2 = ((pos - place) ** 2).sum(1)
    near = d2 < bs.GAIN_RADIUS_PX**2
    f = bs.profile_density(d2, model.var, bs.PROFILE) * model._ratio / model._total
    v = model._variances
    # the share of a source's events inside the radius, by integration
    r = np.arange(0.005, bs.GAIN_RADIUS_PX, 0.01)
    inside = np.mean([
        (bs.profile_density(r**2, np.full(len(r), q), bs.PROFILE) * 2 * np.pi * r).sum() * 0.01
        for q in v
    ])
    n = np.arange(0.5, 80, 0.05)
    best = np.array([np.log1p(k * f[near]).sum() - k * inside for k in n])
    assert gain[0] == pytest.approx(best.max(), abs=0.01)
    assert count[0] == pytest.approx(n[best.argmax()], abs=0.1)


def test_a_lower_gain_finds_more() -> None:
    """The one setting trades weak sources against false ones."""
    rng = np.random.default_rng(6)
    pos, u = _events(rng, [(y, x, 6) for y in range(8, 56, 8) for x in range(8, 76, 8)], 0.05)
    n = [_seed(pos, u, gain=g)[1]["kept"] for g in (3.0, 5.0, 12.0)]
    assert n[0] > n[1] > n[2]


def test_no_seed_in_the_soma_or_outside_the_image() -> None:
    """Seeds need an imaged pixel outside the soma; too narrow ones are removed."""
    rng = np.random.default_rng(7)
    pos, u = _events(rng, [(20, 20, 80), (40, 60, 80)])
    soma = np.zeros(SHAPE, bool)
    soma[10:30, 10:30] = True
    seeds, _ = _seed(pos, u, soma=soma)
    assert len(seeds) == 1 and seeds[0] == pytest.approx([40, 60], abs=0.4)
    empty, info = _seed(np.zeros((0, 2)), np.zeros(0))
    assert empty.shape == (0, 2) and info["seeds"] == 0


def test_a_source_at_the_edge_of_the_image_is_found() -> None:
    """The map peaks outside the common image when fewer trials imaged there."""
    rng = np.random.default_rng(8)
    pos, u = _events(rng, [(19.7, 40.0, 150)], 0.0)
    trial = np.arange(len(u)) % MINUTES
    act = np.zeros((MINUTES, *SHAPE))
    act[1:, :20] = np.nan  # the rows above 20 were imaged by one trial only
    keep = (pos[:, 0] > 19.5) | (trial == 0)
    act_im = np.zeros(SHAPE)
    act_im[:20] = np.nan
    table = _table(pos[keep], u[keep], trial[keep])
    args = (CUT, act, np.arange(MINUTES), DISCARD, 80.0, act_im, None)
    seeds = bs.background_seeds(table, *args)
    assert len(seeds) == 1 and seeds[0, 1:3] == pytest.approx([19.8, 40.0], abs=0.4)


def test_seeds_need_the_trials_discarded_frames() -> None:
    """A combined trial without its discarded frames is refused, as for the precision map."""
    table = _table(np.zeros((1, 2)), 10.0, 0)
    with pytest.raises(ValueError, match="discarded frames"):
        bs.background_seeds(
            table, CUT, np.zeros((1, 5, 5)), np.array([0]), [None], 80.0, np.zeros((5, 5)), None
        )


def test_plan_seeds_from_the_local_background() -> None:
    """Through plan_path, events recorded at one place give one seed, and the plan says how."""
    from giant_python.extraction.raster.censor_recording import pooled_thresholds
    from giant_python.extraction.raster.localization import RasterLocalizationParams
    from giant_python.extraction.raster.plan import PlanParams, plan_path

    from .test_censor_recording import _events as record
    from .test_raster_plan import SHIFTS, SOURCES, _synthetic_trials

    trials = _synthetic_trials()
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    rng = np.random.default_rng(4)
    records = []
    for shift in SHIFTS:
        at = SOURCES[2] + shift + rng.normal(0, 0.2, (40, 2))
        m = rng.normal(1.40, 0.04, 40)
        rec = record(at[:, 0], at[:, 1], 12.0, m, m - 0.02)
        rec["weight"] = np.full(trials[0].act_im.shape, 0.01, np.float32)
        records.append(rec)
    censor = dict(records=records, pooled=pooled_thresholds(records, p), params=p)
    params = PlanParams(peak_method="local_background")
    details: dict = {}
    plan = plan_path(trials, params=params, censor=censor, details=details)
    assert details["seed_info"]["seeds"] == 1 and details["seed_info"]["gain"] == bs.SEED_GAIN
    table = details["censor"]
    at = [np.mean(table["cons_row"]), np.mean(table["cons_col"])]
    assert plan.seeds[0, 1:3] == pytest.approx(at, abs=0.3)
    with pytest.raises(ValueError, match="recording-scope censor"):
        plan_path(trials, params=params)


def test_plan_files_keep_only_the_settings_their_seeding_used() -> None:
    """A plan records seed_gain with this method only, and reads back with it."""
    import json
    from dataclasses import asdict

    from giant_python.extraction.raster import plan as pl

    for method, has, lacks in (
        ("local_background", "seed_gain", "seed_threshold"),
        ("precision_map", "seed_threshold", "seed_gain"),
    ):
        params = pl._used_params(pl.PlanParams(peak_method=method, seed_max_narrow_share=0.4))
        assert has in params and lacks not in params
        assert params["seed_max_narrow_share"] == 0.4
        back = pl.PlanParams(**pl._saved_params(json.dumps(params)))
        assert asdict(back) == asdict(pl.PlanParams(peak_method=method, seed_max_narrow_share=0.4))


def test_the_gain_reaches_the_plan_and_its_hash() -> None:
    """seed_gain is a setting of the plan stage, of this seeding only."""
    from types import SimpleNamespace

    from giant_python.pipeline.silo import check_plan_seeding

    network = SiloParams(baseline_source="network")
    p = replace(network, peak_method="local_background")
    assert p.seed_gain == bs.SEED_GAIN == p.plan_params().seed_gain
    plan = p.stage_settings("plan")
    assert plan["seed_gain"] == 6.0 and plan["seed_max_narrow_share"] == 0.5
    assert "seed_threshold" not in plan
    assert "seed_gain" not in network.stage_settings("plan")
    other = replace(p, seed_gain=7)
    assert other.stage_settings("plan") != plan
    assert other.stage_settings("localize") == p.stage_settings("localize")
    assert p.to_matlab(2, 80.0)["seedGain"] == 6.0
    assert "seedGain" not in network.to_matlab(2, 80.0)
    assert p.evidence_judge_below is None
    saved = SimpleNamespace(params=p.plan_params())
    check_plan_seeding("plan", saved, p)
    check_plan_seeding("plan", saved, replace(p, seed_threshold=2.0))  # not used
    with pytest.raises(ValueError, match="seed_gain=6"):
        check_plan_seeding("plan", saved, other)
    for bad in (-1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="seed_gain"):
            replace(p, seed_gain=bad)
    with pytest.raises(ValueError, match="recording-scope"):
        SiloParams(peak_method="local_background")


def test_one_long_source_is_not_two(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source 3.5 px long is one, although it looks like two; two sources 2 px apart are two."""
    long, two = [], []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        long.append(_events(rng, [(30.0, x, 60) for x in np.linspace(38.25, 41.75, 13)]))
        two.append(_events(rng, [(30.0, 39.0, 110), (30.0, 41.0, 110)]))
    assert [len(_seed(*x)[0]) for x in long] == [1, 1, 1, 1]
    assert [len(_seed(*x)[0]) for x in two] == [2, 2, 2, 2]
    monkeypatch.setattr(bs, "PAIR_PX", 0.0)
    assert sum(len(_seed(*x)[0]) for x in long) > 5


def test_joining_moves_the_source_to_the_middle() -> None:
    """The one source that replaces a pair lies between them and has their events."""
    rng = np.random.default_rng(2)
    pos = np.array([30.0, 40.0]) + rng.normal(0, [0.2, 0.7], (150, 2))
    field, weak = _events(rng, [])
    u = np.r_[_strengths(rng, 150, bs.SOURCE_LIKE), weak]
    model = bs.EventModel(
        np.vstack([pos, field]), u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool)
    )
    model.centres = model._found = np.array([[30.0, 39.2], [30.0, 40.8]])
    model.counts = np.array([75.0, 75.0])
    model.fit()
    assert model.join(5.0) and model.joined == 1
    assert model.centres == pytest.approx(np.array([[30.0, 40.0]]), abs=0.15)
    assert model.counts[0] == pytest.approx(150, rel=0.15)
    assert not model.join(5.0)


def test_joining_looks_at_every_close_pair() -> None:
    """A split beside a third source is joined although its halves are not nearest neighbours."""
    rng = np.random.default_rng(1)
    long = [(30.0, x, 60) for x in np.linspace(41.85, 45.35, 13)]
    pos, u = _events(rng, [(30.0, 41.0, 600), *long])
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    model.centres = np.array([[30.0, 41.0], [30.0, 42.5], [30.0, 44.7]])
    model._found = model.centres.copy()
    model.counts = np.array([600.0, 390.0, 390.0])
    model.fit()
    beside, halves = np.diff(model.centres[:, 1])
    assert beside < halves < bs.PAIR_PX
    assert model.join(5.0) and len(model.centres) == 2
    assert model.centres[:, 1] == pytest.approx([41.2, 44.1], abs=0.3)


def test_the_fit_ends_with_the_intensity_of_its_centres() -> None:
    """After a short fit that moved the sources, each event has the terms of those near it now."""
    rng = np.random.default_rng(4)
    pos, u = _events(rng, [(30.0, 40.0, 200)], 0.5)
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    model.centres = model._found = np.array([[30.4, 40.2]])
    model.counts = np.array([200.0])
    model.fit(bs.REFIT_ITERATIONS)
    near = np.hypot(*(pos - model.centres[0]).T) < bs.FIT_RADIUS_PX
    alone = model._background_at_events()[0]
    assert (model._total[near] > alone[near]).all()
    assert (model._total[~near] == alone[~near]).all()


def test_a_pair_is_taken_out_only_where_the_fit_counted_it() -> None:
    """Without two sources, what is left at the events is the background, not less."""
    rng = np.random.default_rng(4)
    pos, u = _events(rng, [(30.0, 40.0, 400), (30.0, 42.0, 400)], 0.5)
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    model.centres = np.array([[30.0, 40.0], [30.0, 42.0]])
    model._found = model.centres.copy()
    model.counts = np.array([400.0, 400.0])
    model.fit()
    e, rest = model._without(np.array([0, 1]))
    apart = np.hypot(*(pos[e, None] - model.centres[None]).transpose(2, 0, 1))
    assert (apart.max(1) > bs.FIT_RADIUS_PX).sum() > 20  # near one of the two only
    alone = np.maximum(model._background_at_events()[0][e], 0.02 * model._total[e])
    assert rest == pytest.approx(alone, rel=1e-9)


def test_the_background_follows_the_imaging_time() -> None:
    """Where fewer trials imaged a part, its events are fewer and its rates the same."""
    rng = np.random.default_rng(9)
    minutes = np.full(SHAPE, 10.0)
    minutes[:, :40] = 1.0
    n = rng.poisson(3.0 * minutes)
    row, col = np.repeat(np.indices(SHAPE).reshape(2, -1), n.ravel(), axis=1)
    pos = np.stack([row, col], 1) + rng.uniform(-0.5, 0.5, (row.size, 2))
    model = bs.EventModel(pos, _strengths(rng, len(pos), 0.0), CUT, minutes, np.ones(SHAPE, bool))
    inner = np.zeros(SHAPE, bool)
    inner[6:-6, 6:-6] = True
    border = inner & (np.abs(np.arange(SHAPE[1]) - 39.5) < 4)
    # the densest of eight lines, so above the rate everywhere, and not more at the border
    assert model.background[border].mean() < 1.25 * model.background[inner].mean()
    assert model.background[border].max() < 8
    fine = np.repeat(np.repeat(border, pm.GRID, 0), pm.GRID, 1)
    assert model.map[fine].mean() == pytest.approx(3.0, rel=0.1)
    model.search()
    model.keep(bs.SEED_GAIN)
    assert len(model.centres) == 0


def test_the_search_is_never_stricter_than_the_setting() -> None:
    """A gain below the search's own bar lowers that bar too."""
    rng = np.random.default_rng(6)
    pos, u = _events(rng, [(y, x, 4) for y in range(8, 56, 8) for x in range(8, 76, 8)], 0.05)
    found = [sum(_seed(pos, u, gain=g)[1]["found"]) for g in (1.0, 3.0, 5.0)]
    assert found[0] > found[1] == found[2]
