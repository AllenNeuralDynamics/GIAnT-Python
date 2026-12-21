"""Tests of the precision-map seeding (peak_method="precision_map")."""

import numpy as np
import pytest

from giant_python.extraction.raster import precision_map as pm


def _table(
    pos: np.ndarray, u: float, trial: np.ndarray, censored: np.ndarray | None = None
) -> dict:
    """Return a censor table with events at ``pos`` (consensus frame).

    Returns
    -------
    dict
        cons_row, cons_col, u, trial and censored, as decide_path's table.
    """
    pos = np.asarray(pos, float).reshape(-1, 2)
    n = pos.shape[0]
    return {
        "cons_row": pos[:, 0],
        "cons_col": pos[:, 1],
        "u": np.broadcast_to(np.asarray(u, float), (n,)).copy(),
        "trial": np.broadcast_to(np.asarray(trial, int), (n,)).copy(),
        "censored": np.zeros(n, int) if censored is None else np.asarray(censored, int),
    }


def _union_find_maxima(L: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the maxima and prominences of a map by union-find (the reference).

    Returns
    -------
    rc : ndarray
        Maxima, px.
    height, prominence : ndarray
        Their heights and prominences (height minus the saddle to higher ground, or minus
        ``floor``).
    """
    gh, gw = L.shape
    flat = L.ravel()
    cand = np.flatnonzero(flat > floor)
    order = cand[np.argsort(-flat[cand], kind="stable")]
    parent = -np.ones(flat.size, int)
    peak = -np.ones(flat.size, int)
    prom = np.full(flat.size, -1.0)

    def root(k: int) -> int:
        """Return the root of k's component.

        Returns
        -------
        int
            The root.
        """
        while parent[k] != k:
            k = parent[k]
        return k

    for idx in order:
        i, j = divmod(int(idx), gw)
        roots = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                if (di or dj) and 0 <= ii < gh and 0 <= jj < gw and parent[ii * gw + jj] >= 0:
                    r = root(ii * gw + jj)
                    if r not in roots:
                        roots.append(r)
        if not roots:
            parent[idx] = peak[idx] = idx
            continue
        best = max(roots, key=lambda r: flat[peak[r]])
        for r in roots:
            if r != best:
                prom[peak[r]] = flat[peak[r]] - flat[idx]
                parent[r] = best
        parent[idx] = best
    for k in range(flat.size):
        if parent[k] == k:
            prom[peak[k]] = flat[peak[k]] - floor
    pk = np.flatnonzero(prom >= 0)
    rc = -0.5 + (np.column_stack(np.divmod(pk, gw)) + 0.5) * pm.GRID_STEP
    return rc, flat[pk], prom[pk]


def test_event_variance_follows_the_strength_law_with_a_floor() -> None:
    """Weak events are less precise; strong ones reach the floor."""
    v = pm.event_variance(np.array([6.0, 12.0, 1000.0]))
    floor, c = pm.STRENGTH_LAW
    assert v[0] == pytest.approx(floor**2 + (c / 6.0) ** 2)
    assert v[0] > v[1]
    assert v[2] == pytest.approx(pm.VARIANCE_FLOOR)


def test_threshold_falls_with_the_number_of_trials() -> None:
    """The threshold is its value at five trials, scaled by (5 / trials)^0.3."""
    assert pm.threshold_at(1.1, 5) == pytest.approx(1.1)
    assert pm.threshold_at(1.1, 40) == pytest.approx(1.1 * (5 / 40) ** 0.3)
    assert pm.threshold_at(1.1, 40) == pytest.approx(0.5895, abs=1e-4)
    with pytest.raises(ValueError):
        pm.threshold_at(1.1, 0)


def test_threshold_exponent_sets_how_it_falls_with_the_trials() -> None:
    """Exponent 0 keeps the five-trial rate at any session length; the default is 0.3."""
    assert pm.threshold_at(1.1, 40, 0.0) == pytest.approx(1.1)
    assert pm.threshold_at(1.1, 40, 0.15) == pytest.approx(1.1 * (5 / 40) ** 0.15)
    assert pm.threshold_at(1.1, 40, pm.TRIAL_EXPONENT) == pm.threshold_at(1.1, 40)


def _shoulder_case() -> tuple:
    """Return a source with a shoulder of its own 30 strong events 2.2 px away.

    The precision map's positional arguments: the table first, the seeding's after.

    Returns
    -------
    tuple
        The table and the rest of :func:`precision_map_seeds`' positional arguments.
    """
    trials = 5
    shape = (20, 24)
    rng = np.random.default_rng(7)
    main = rng.normal([10.0, 10.0], 0.9, (600, 2))
    shoulder = rng.normal([10.0, 12.2], 0.3, (30, 2))
    pos = np.vstack([main, shoulder])
    u = np.r_[np.full(600, 8.0), np.full(30, 20.0)]
    return (
        _table(pos, u, np.arange(pos.shape[0]) % trials),
        6.0,
        np.zeros((trials,) + shape),
        np.arange(trials),
        [np.zeros(4800, bool) for _ in range(trials)],  # one minute at 80 Hz
        80.0,
        np.zeros(shape),
        None,
        1.1,
    )


def test_shoulder_gain_and_merge_radius_are_settings() -> None:
    """The shoulder test's gain and the merge radius come from the call; defaults unchanged."""
    case = _shoulder_case()
    default = pm.precision_map_seeds(*case)
    explicit = pm.precision_map_seeds(
        *case,
        trial_exponent=pm.TRIAL_EXPONENT,
        shoulder_gain=pm.SHOULDER_GAIN,
        merge_px=pm.MERGE_PX,
    )
    np.testing.assert_array_equal(default, explicit)
    assert default.shape == (2, 4)  # the source and its shoulder
    # an infinite gain tests no shoulder; so does a merge radius beyond the shoulder's 2.2 px
    info: dict = {}
    off = pm.precision_map_seeds(*case, info, shoulder_gain=np.inf)
    assert off.shape == (1, 4) and info["shoulder_seeds"] == 0
    assert off[0, 1:3] == pytest.approx(default[0, 1:3])
    assert pm.precision_map_seeds(*case, merge_px=3.0).shape == (1, 4)
    assert pm.precision_map_seeds(*case, shoulder_gain=1e9).shape == (1, 4)


def test_merge_radius_decides_between_two_close_sources() -> None:
    """Two sources 1.6 px apart are both seeded at 1.25 px; at 2 px only the higher one."""
    trials = 5
    shape = (20, 24)
    rng = np.random.default_rng(11)
    a = rng.normal([10.0, 10.0], 0.2, (80, 2))
    b = rng.normal([10.0, 11.6], 0.2, (60, 2))
    pos = np.vstack([a, b])
    args = (
        _table(pos, 20.0, np.arange(pos.shape[0]) % trials),
        6.0,
        np.zeros((trials,) + shape),
        np.arange(trials),
        [np.zeros(4800, bool) for _ in range(trials)],
        80.0,
        np.zeros(shape),
        None,
        1.1,
    )
    both = pm.precision_map_seeds(*args)
    assert both.shape == (2, 4)
    one = pm.precision_map_seeds(*args, merge_px=2.0)
    assert one.shape == (1, 4)
    assert one[0, 1:3] == pytest.approx([10.0, 10.0], abs=0.3)  # the higher of the two


def test_prominence_share_decides_which_maxima_are_prominent() -> None:
    """Two bumps 6 px apart: both prominent at a share of 0.25, the lower a shoulder at 0.5."""
    yy, xx = np.mgrid[0:40, 0:60].astype(float)

    def bump(c: float, height: float) -> np.ndarray:
        """Return a Gaussian bump of SD 2 px centred at row 20 and column ``c``.

        Returns
        -------
        ndarray
            The bump on the 40 x 60 grid.
        """
        return height * np.exp(-((yy - 20.0) ** 2 + (xx - c) ** 2) / 8.0)

    L = bump(25.0, 10.0) + bump(31.0, 8.0) + 0.06
    for share, prominent in ((pm.PROMINENCE_SHARE, 2), (0.25, 2), (0.5, 1)):
        rc, height, flag = pm.map_maxima(L, shoulders=True, share=share)
        assert len(rc) == 2 and int(flag.sum()) == prominent
    np.testing.assert_array_equal(pm.map_maxima(L)[0], pm.map_maxima(L, share=0.1)[0])
    # a share too small for 1 - share to differ from 1 still gives a positive dynamic
    rc, height, flag = pm.map_maxima(L, shoulders=True, share=1e-20)
    assert len(rc) == 2 and flag.all()


def test_prominence_share_is_a_setting_of_the_seeding() -> None:
    """A strip of events 8 px long is one prominent maximum at a share of 0.25.

    At the default share its lumps are prominent; at 0.25 the others are shoulders for the
    likelihood test.
    """
    trials = 5
    shape = (24, 36)
    rng = np.random.default_rng(3)
    pos = np.column_stack([rng.normal(12.0, 0.5, 600), rng.uniform(12.0, 20.0, 600)])
    args = (
        _table(pos, 20.0, np.arange(pos.shape[0]) % trials),
        6.0,
        np.zeros((trials,) + shape),
        np.arange(trials),
        [np.zeros(4800, bool) for _ in range(trials)],
        80.0,
        np.zeros(shape),
        None,
        1.1,
    )
    lumpy: dict = {}
    np.testing.assert_array_equal(
        pm.precision_map_seeds(*args, lumpy), pm.precision_map_seeds(*args, prominence_share=0.1)
    )
    one: dict = {}
    pm.precision_map_seeds(*args, one, prominence_share=0.25)
    assert lumpy["maxima"] == 4 and lumpy["shoulders"] == 0
    assert one["maxima"] == 1 and one["shoulders"] == 3
    # without the shoulders' test the larger share leaves the strip one seed
    assert pm.precision_map_seeds(*args, shoulder_gain=np.inf).shape == (4, 4)
    tight = pm.precision_map_seeds(*args, shoulder_gain=np.inf, prominence_share=0.25)
    assert tight.shape == (1, 4)


def test_plan_params_check_the_map_settings() -> None:
    """Negative or NaN values are refused; only the shoulder gain may be infinite."""
    from giant_python.extraction.raster.plan import PlanParams

    p = PlanParams(peak_method="precision_map")
    assert (
        p.seed_trial_exponent,
        p.seed_shoulder_gain,
        p.seed_map_merge_px,
        p.seed_prominence_share,
    ) == (pm.TRIAL_EXPONENT, pm.SHOULDER_GAIN, pm.MERGE_PX, pm.PROMINENCE_SHARE)
    assert PlanParams(seed_shoulder_gain=np.inf).seed_shoulder_gain == np.inf
    assert PlanParams(seed_trial_exponent=0).seed_trial_exponent == 0.0
    for name, bad in (
        ("seed_trial_exponent", -0.1),
        ("seed_trial_exponent", np.inf),
        ("seed_shoulder_gain", -1.0),
        ("seed_shoulder_gain", np.nan),
        ("seed_map_merge_px", np.inf),
        ("seed_map_merge_px", True),
        ("seed_prominence_share", 0.0),
        ("seed_prominence_share", 1.0),
        ("seed_prominence_share", np.nan),
        ("seed_prominence_share", True),
    ):
        with pytest.raises(ValueError, match=name):
            PlanParams(**{name: bad})
    assert PlanParams(seed_prominence_share=0.25).seed_prominence_share == 0.25


def test_plans_saved_before_the_map_settings_read_with_the_old_constants() -> None:
    """A saved plan without the map settings was seeded with today's defaults' constants."""
    import json

    from giant_python.extraction.raster.plan import PlanParams, _saved_params

    saved = _saved_params(json.dumps({"peak_method": "precision_map", "seed_threshold": 1.1}))
    p = PlanParams(**saved)
    assert (
        p.seed_trial_exponent,
        p.seed_shoulder_gain,
        p.seed_map_merge_px,
        p.seed_prominence_share,
    ) == (0.3, 40.0, 1.25, 0.1)


def test_render_matches_the_direct_sum() -> None:
    """The chunked render equals each event's Gaussian summed at the cell centres."""
    rng = np.random.default_rng(1)
    shape = (12, 15)
    pos = rng.uniform([1, 1], [11, 14], (30, 2))
    var = rng.uniform(0.07, 0.6, 30)
    out = pm.render_events(shape, pos, var)
    gy = -0.5 + (np.arange(shape[0] * pm.GRID) + 0.5) * pm.GRID_STEP
    gx = -0.5 + (np.arange(shape[1] * pm.GRID) + 0.5) * pm.GRID_STEP
    want = np.zeros_like(out)
    for (r, c), v in zip(pos, var):
        q = ((gy[:, None] - r) ** 2 + (gx[None, :] - c) ** 2) / v
        g = np.exp(-0.5 * q) / (2 * np.pi * v)
        # each Gaussian is drawn out to 3.5 SDs, within its window
        rad = pm.KERNEL_RADIUS_SD * np.sqrt(v)
        rows = (gy >= -0.5 + np.trunc((r - rad + 0.5) / pm.GRID_STEP) * pm.GRID_STEP) & (
            gy < r + rad + 0.5
        )
        cols = (gx >= -0.5 + np.trunc((c - rad + 0.5) / pm.GRID_STEP) * pm.GRID_STEP) & (
            gx < c + rad + 0.5
        )
        want += np.where(rows[:, None] & cols[None, :] & (q < 12.25), g, 0.0)
    assert np.allclose(out, want)
    # the Gaussians integrate to about one event each
    assert out.sum() * pm.GRID_STEP**2 == pytest.approx(30, rel=0.02)


def test_events_count_only_where_their_trial_imaged() -> None:
    """An event adds nothing on pixels its own trial did not image."""
    shape = (10, 10)
    coverage = np.ones((2, 10, 10), bool)
    coverage[0, :, 5:] = False  # trial 0 did not image the right half
    pos = np.array([[5.0, 4.6], [5.0, 4.6]])
    out = pm.render_events(shape, pos, np.array([0.5, 0.5]), coverage, np.array([0, 1]))
    alone = pm.render_events(shape, pos[1:], np.array([0.5]))
    right = np.repeat(np.repeat(~coverage[0], pm.GRID, 0), pm.GRID, 1)
    assert np.allclose(out[right], alone[right])  # only trial 1's event there
    assert np.allclose(out[~right], 2 * alone[~right])


def test_map_is_a_rate_over_each_pixels_imaging_time() -> None:
    """Many events at one place give their number over the imaging time and the kernel area."""
    shape = (20, 20)
    n = 60
    pos = np.tile([[10.0, 10.0]], (n, 1))
    u = np.full(n, 1000.0)  # at the variance floor
    trial = np.arange(n) % 3
    coverage = np.ones((3,) + shape, bool)
    minutes = np.array([0.5, 0.5, 1.0])
    L = pm.precision_map(shape, pos, u, trial, coverage, minutes, np.arange(3))
    peak = n / (2 * np.pi * pm.VARIANCE_FLOOR) / minutes.sum()
    # the cell centres sit an eighth of a pixel off the events
    off = np.exp(-0.5 * 2 * (pm.GRID_STEP / 2) ** 2 / pm.VARIANCE_FLOOR)
    assert L.max() == pytest.approx(peak * off, rel=1e-9)


def test_pixels_imaged_by_few_trials_are_not_inflated() -> None:
    """Pixels imaged by few trials are not inflated.

    At the edge of the imaged area, a pixel imaged by one trial of many does not take the
    tails of the other trials' events over its own small imaging time.
    """
    shape = (12, 12)
    trials = 20
    coverage = np.zeros((trials,) + shape, bool)
    coverage[:, :, :8] = True
    coverage[0, :, 8:10] = True  # only trial 0 imaged columns 8-9
    rng = np.random.default_rng(0)
    pos = np.column_stack([np.full(200, 6.0), rng.normal(7.0, 0.3, 200)])
    trial = np.arange(200) % trials
    trial[trial == 0] = 1  # trial 0 holds no event
    L = pm.precision_map(
        shape, pos, np.full(200, 8.0), trial, coverage, np.ones(trials), np.arange(trials)
    )
    fringe = np.repeat(np.repeat(coverage[0] & ~coverage[1], pm.GRID, 0), pm.GRID, 1)
    assert L[fringe].max() == 0.0
    rc, height = pm.map_maxima(L)
    assert len(rc) == 1 and rc[0, 1] < 7.6


def test_prominent_maxima_match_union_find() -> None:
    """The h-maxima of the log map are the prominent union-find maxima.

    Those are the maxima whose prominence is at least ``PROMINENCE_SHARE`` of their height.
    """
    rng = np.random.default_rng(2)
    shape = (16, 20)
    pos = rng.uniform([1, 1], [15, 19], (120, 2))
    L = pm.render_events(shape, pos, pm.event_variance(rng.uniform(6, 30, 120)))
    rc, height = pm.map_maxima(L)
    ref_rc, ref_h, ref_p = _union_find_maxima(L, pm.MAP_FLOOR)
    keep = ref_p >= pm.PROMINENCE_SHARE * ref_h
    order = np.lexsort((rc[:, 1], rc[:, 0]))
    ref_order = np.lexsort((ref_rc[keep, 1], ref_rc[keep, 0]))
    assert np.allclose(rc[order], ref_rc[keep][ref_order])
    assert np.allclose(height[order], ref_h[keep][ref_order])
    # some maxima fail the prominence test
    assert keep.sum() < keep.size


def _shoulder_events(n_shoulder: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a broad bright source at (10, 10) and ``n_shoulder`` strong events 2.2 px away.

    Returns
    -------
    pos : ndarray of shape (n, 2)
        The events, px.
    var : ndarray of shape (n,)
        Their localization variances.
    """
    rng = np.random.default_rng(7)
    main = rng.normal([10.0, 10.0], 0.9, (600, 2))
    shoulder = rng.normal([10.0, 12.2], 0.3, (n_shoulder, 2))
    u = np.r_[np.full(600, 8.0), np.full(n_shoulder, 20.0)]
    return np.vstack([main, shoulder]), pm.event_variance(u)


def test_a_shoulder_beside_a_brighter_source_is_not_prominent() -> None:
    """A cluster 2.2 px from a brighter, broader source is a shoulder, not a prominent maximum.

    Its dip to the saddle is 3-10% of its height.
    """
    pos, var = _shoulder_events(30)
    L = pm.render_events((20, 24), pos, var)
    ref_rc, ref_h, ref_p = _union_find_maxima(L, pm.MAP_FLOOR)
    k = int(np.argmin(np.hypot(*(ref_rc - [10.0, 12.2]).T)))
    assert 0.03 < ref_p[k] / ref_h[k] < pm.PROMINENCE_SHARE
    assert len(pm.map_maxima(L)[0]) == 1
    rc, height, prominent = pm.map_maxima(L, shoulders=True)
    assert len(rc) == 2 and prominent.sum() == 1
    assert np.hypot(*(rc[~prominent][0] - ref_rc[k])) < 0.01


def test_a_shoulder_with_its_own_events_is_kept() -> None:
    """30 strong events 2.2 px from a broad source gain far more than the threshold."""
    pos, var = _shoulder_events(30)
    imaged = np.ones((20, 24), bool)
    gain, taken = pm.shoulder_gain(
        pos, var, np.array([[10.0, 10.0]]), np.array([10.0, 12.2]), imaged
    )
    assert gain > 2 * pm.SHOULDER_GAIN and taken > 20
    kept = pm.keep_shoulders(np.array([[10.0, 10.0]]), np.array([[10.0, 12.2]]), pos, var, imaged)
    assert kept.tolist() == [0]


def test_a_source_tail_is_not_a_shoulder_seed() -> None:
    """Without events of its own, a place on a source's flank gains only noise."""
    pos, var = _shoulder_events(0)
    imaged = np.ones((20, 24), bool)
    gain, _ = pm.shoulder_gain(pos, var, np.array([[10.0, 10.0]]), np.array([10.0, 12.2]), imaged)
    assert gain < pm.SHOULDER_GAIN / 4
    assert (
        pm.keep_shoulders(np.array([[10.0, 10.0]]), np.array([[10.0, 12.2]]), pos, var, imaged).size
        == 0
    )


def test_mixture_fit_climbs_with_mixed_precision() -> None:
    """With unequal event variances the fit never lowers the likelihood and reaches the truth's.

    The events come from one source of variance 0.3 px² widened by variances 0.03-1.2 px²;
    the densities are normalized on the window (3 px about the source).
    """
    rng = np.random.default_rng(3)
    v = rng.uniform(0.03, 1.2, 800)
    x = rng.normal(0.0, 1.0, (800, 2)) * np.sqrt(v + 0.3)[:, None] + [5.0, 5.0]
    cells = pm._window_cells(np.array([[5.0, 5.0]]), np.ones((12, 12), bool))
    inside = np.hypot(*(x - [5.0, 5.0]).T) <= pm.SHOULDER_RADIUS_PX
    x, v = x[inside], v[inside]
    trace: list = []
    loglik, taken, _ = pm._mixture_fit(
        x, v, np.array([[5.2, 4.9]]), cells, np.array([False]), trace
    )
    assert np.all(np.diff(trace) >= -1e-9)
    cls, vb = pm._variance_classes(v)
    truth = pm._source_objective(
        np.array([5.0, 5.0]), np.r_[0.3], x, cls, vb, np.ones(len(x)), cells
    )
    assert loglik >= truth[0] - 1e-6
    assert taken[0] > 0.99 * len(x)


@pytest.mark.parametrize("seed_col", [11.6, 10.6])
def test_a_source_clipped_by_the_imaged_area_is_no_shoulder(seed_col: float) -> None:
    """One broad source on the edge of the imaged area gains nothing from a second source.

    Its events beyond the edge are never recorded; normalized on the window, the single
    source explains the rest. Its seed may start at the true centre (11.6) or at the
    recorded events' mean (10.6, inward): the fit moves it back out.
    """
    rng = np.random.default_rng(11)
    ev = rng.normal([10.0, 11.6], 1.2, (3000, 2))
    imaged = np.ones((20, 24), bool)
    imaged[:, 12:] = False
    pos = ev[np.floor(ev[:, 1] + 0.5) < 12]
    var = pm.event_variance(np.full(len(pos), 8.0))
    seed = np.array([[10.0, seed_col]])
    shoulders = np.array([[10.0, 9.4], [10.0, 9.0], [8.0, 10.5], [10.0, 8.6]])
    for shoulder in shoulders:
        gain, _ = pm.shoulder_gain(pos, var, seed, shoulder, imaged)
        assert -1e-6 <= gain < pm.SHOULDER_GAIN / 4
    assert pm.keep_shoulders(seed, shoulders, pos, var, imaged).size == 0
    cells = pm._window_cells(seed, imaged)
    inside = pm._on_imaged(pos, imaged) & (np.hypot(*(pos - seed[0]).T) <= pm.SHOULDER_RADIUS_PX)
    _, _, (_, mu, _) = pm._mixture_fit(pos[inside], var[inside], seed, cells, np.array([False]))
    assert mu[0] == pytest.approx([10.0, 11.6], abs=0.2)


def test_shoulder_test_uses_only_imaged_events() -> None:
    """Events on pixels outside the imaged area do not enter a shoulder's test."""
    pos, var = _shoulder_events(30)
    imaged = np.ones((20, 24), bool)
    imaged[:, 12:] = False  # the shoulder's events lie on unimaged pixels
    gain, taken = pm.shoulder_gain(
        pos, var, np.array([[10.0, 10.0]]), np.array([10.0, 12.2]), imaged
    )
    assert gain < pm.SHOULDER_GAIN


def test_plan_seeds_a_shoulder_with_its_own_events() -> None:
    """End to end: a shoulder of 30 strong events becomes a seed; a source's bare flank does not.

    The seeding info counts the shoulders tested and the ones kept.
    """
    trials = 5
    shape = (20, 24)
    act_aligned = np.zeros((trials,) + shape)
    discard = [np.zeros(4800, bool) for _ in range(trials)]  # one minute at 80 Hz
    act_im = np.zeros(shape)
    rng = np.random.default_rng(7)
    main = rng.normal([10.0, 10.0], 0.9, (600, 2))
    shoulder = rng.normal([10.0, 12.2], 0.3, (30, 2))
    pos = np.vstack([main, shoulder])
    u = np.r_[np.full(600, 8.0), np.full(30, 20.0)]
    info: dict = {}
    seeds = pm.precision_map_seeds(
        _table(pos, u, np.arange(pos.shape[0]) % trials),
        6.0,
        act_aligned,
        np.arange(trials),
        discard,
        80.0,
        act_im,
        None,
        1.1,
        info,
    )
    assert seeds.shape == (2, 4)
    assert seeds[0, 1:3] == pytest.approx([10.0, 10.0], abs=0.3)  # the brighter source first
    assert seeds[1, 1:3] == pytest.approx([10.0, 12.2], abs=0.3)
    assert info["maxima"] == 1 and info["shoulders"] >= 1
    assert info["shoulder_seeds"] == 1 and info["seeds"] == 2
    # without the shoulder's own events, nothing beside the source becomes a seed
    info = {}
    seeds = pm.precision_map_seeds(
        _table(main, 8.0, np.arange(600) % trials),
        6.0,
        act_aligned,
        np.arange(trials),
        discard,
        80.0,
        act_im,
        None,
        1.1,
        info,
    )
    assert seeds.shape == (1, 4) and info["shoulder_seeds"] == 0


def test_shoulders_are_tested_from_the_merge_distance_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shoulder is tested only from ``MERGE_PX`` (1.25 px) from every seed on.

    One 1.4 px from a seed is tested; one 1.2 px from it is not.
    """
    tested: list = []

    def gain(pos, var, neighbours, shoulder, imaged, tree=None):  # noqa: ANN001, ANN202
        """Record the shoulder and report no gain.

        Returns
        -------
        tuple
            (0.0, 0.0).
        """
        tested.append(tuple(np.round(shoulder, 2)))
        return 0.0, 0.0

    monkeypatch.setattr(pm, "shoulder_gain", gain)
    assert pm.MERGE_PX == 1.25
    pos, var = _shoulder_events(30)
    imaged = np.ones((20, 24), bool)
    seeds = np.array([[10.0, 10.0]])
    pm.keep_shoulders(seeds, np.array([[10.0, 11.4], [11.2, 10.0]]), pos, var, imaged)
    assert tested == [(10.0, 11.4)]


def test_a_shoulder_beside_a_seed_is_skipped() -> None:
    """A shoulder closer than MERGE_PX to a seed is not tested."""
    pos, var = _shoulder_events(30)
    imaged = np.ones((20, 24), bool)
    seeds = np.array([[10.0, 10.0], [10.0, 11.4]])
    assert pm.keep_shoulders(seeds, np.array([[10.0, 12.2]]), pos, var, imaged).size == 0


def test_mean_shift_moves_a_seed_onto_its_events() -> None:
    """Three steps move a seed half a pixel off its events onto their weighted mean."""
    pos = np.array([[5.0, 5.0], [5.2, 5.0], [4.8, 5.0]])
    out = pm.mean_shift(np.array([[5.5, 5.0]]), pos, np.full(3, 0.3))
    assert out[0] == pytest.approx([5.0, 5.0], abs=0.02)
    assert pm.mean_shift(np.zeros((0, 2)), pos, np.full(3, 0.3)).shape == (0, 2)


def test_mean_shift_keeps_a_precise_maximum_beside_a_broad_one() -> None:
    """A few precise events keep their seed 2 px from many broad ones (no collapse)."""
    rng = np.random.default_rng(3)
    precise = np.tile([[10.0, 10.0]], (10, 1))
    broad = np.array([10.0, 12.0]) + rng.normal(0.0, 0.05, (500, 2))
    pos = np.vstack([precise, broad])
    var = np.concatenate([
        np.full(10, pm.event_variance(np.array([100.0]))[0]),
        pm.event_variance(np.full(500, 6.0)),
    ])
    out = pm.mean_shift(np.array([[10.0, 10.0], [10.0, 12.0]]), pos, var)
    assert out[0] == pytest.approx([10.0, 10.0], abs=0.1)
    assert out[1] == pytest.approx([10.0, 12.0], abs=0.1)
    assert len(pm.merge_seeds(out, np.array([25.0, 118.0]))) == 2


def test_place_and_merge() -> None:
    """Badly placed seeds are dropped, and a seed near a higher one is merged into it.

    Seeds off the image, on unimaged pixels or in the soma are dropped.
    """
    act = np.ones((6, 6))
    act[0, 0] = np.nan
    soma = np.zeros((6, 6), bool)
    soma[5, 5] = True
    rc = np.array([[0.2, 0.1], [5.0, 5.4], [-0.6, 3.0], [3.0, 3.0]])
    assert pm.place_ok(rc, act, soma).tolist() == [False, False, False, True]
    keep = pm.merge_seeds(np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]), np.array([1.0, 3.0, 2.0]))
    assert keep.tolist() == [1]


def test_seeds_follow_the_threshold() -> None:
    """A cluster above the threshold is seeded, a sparser one below it is not.

    Censored events and trials the plan does not combine count for nothing.
    """
    shape = (20, 30)
    trials = 5
    act_aligned = np.zeros((trials,) + shape)
    discard = [np.zeros(4800, bool) for _ in range(trials)]  # one minute at 80 Hz
    rng = np.random.default_rng(3)
    dense = rng.normal([6.0, 8.0], 0.3, (60, 2))
    sparse = rng.normal([12.0, 20.0], 0.3, (6, 2))
    pos = np.vstack([dense, sparse])
    trial = np.arange(pos.shape[0]) % trials
    table = _table(pos, 10.0, trial)
    act_im = np.zeros(shape)
    info = {}
    seeds = pm.precision_map_seeds(
        table, 6.0, act_aligned, np.arange(trials), discard, 80.0, act_im, None, 1.1, info
    )
    assert seeds.shape == (1, 4)
    assert seeds[0, 1:3] == pytest.approx([6.0, 8.0], abs=0.3)
    assert np.isnan(seeds[0, 3])
    assert info["seeds"] == 1 and info["events"] == pos.shape[0]
    assert info["threshold"] == pytest.approx(1.1)
    # the same events censored, or of trials not combined, give no seed
    none = pm.precision_map_seeds(
        _table(pos, 10.0, trial, censored=np.ones(pos.shape[0])),
        6.0,
        act_aligned,
        np.arange(trials),
        discard,
        80.0,
        act_im,
        None,
    )
    assert none.shape == (0, 4)
    assert pm.precision_map_seeds(
        table, 6.0, act_aligned, np.array([], int), discard, 80.0, act_im, None
    ).shape == (0, 4)
    # a lower threshold seeds the sparse cluster too
    low = pm.precision_map_seeds(
        table, 6.0, act_aligned, np.arange(trials), discard, 80.0, act_im, None, 0.05
    )
    assert len(low) == 2


def test_seeds_need_the_trials_discarded_frames() -> None:
    """Without a combined trial's discarded frames its imaging time is unknown."""
    with pytest.raises(ValueError, match="discarded frames"):
        pm.precision_map_seeds(
            _table([[1.0, 1.0]], 10.0, 0),
            6.0,
            np.zeros((1, 4, 4)),
            np.array([0]),
            [None],
            80.0,
            np.zeros((4, 4)),
            None,
        )


def test_plan_seeds_from_the_precision_map() -> None:
    """Through plan_path, events recorded at one place in every trial give one seed there.

    Each trial's events are in its own frame; they meet in the consensus frame. The precision
    map needs the recording-scope censor.
    """
    from giant_python.extraction.raster.censor_recording import pooled_thresholds
    from giant_python.extraction.raster.localization import RasterLocalizationParams
    from giant_python.extraction.raster.plan import PlanParams, plan_path

    from .test_censor_recording import _events
    from .test_raster_plan import SHIFTS, SOURCES, _synthetic_trials

    trials = _synthetic_trials()
    shape = trials[0].act_im.shape
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    rng = np.random.default_rng(4)
    records = []
    for t, shift in enumerate(SHIFTS):
        at = SOURCES[2] + shift + rng.normal(0, 0.2, (40, 2))
        m = rng.normal(1.40, 0.04, 40)
        rec = _events(at[:, 0], at[:, 1], 12.0, m, m - 0.02)
        rec["weight"] = np.full(shape, 0.01, np.float32)
        records.append(rec)
    censor = dict(records=records, pooled=pooled_thresholds(records, p), params=p)
    params = PlanParams(peak_method="precision_map", seed_threshold=1.1)
    details = {}
    plan = plan_path(trials, params=params, censor=censor, details=details)
    assert details["seed_info"]["seeds"] == 1
    table = details["censor"]
    at = [np.mean(table["cons_row"]), np.mean(table["cons_col"])]  # the events' consensus place
    assert np.ptp(table["cons_row"]) < 2 and np.ptp(table["cons_col"]) < 2
    assert plan.seeds[0, 1:3] == pytest.approx(at, abs=0.3)
    assert plan.seeds[0, 0] >= details["seed_info"]["threshold"]
    with pytest.raises(ValueError, match="recording-scope censor"):
        plan_path(trials, params=params)


def _seed_test_case() -> tuple:
    """Three clusters for the narrow test: mostly narrow maxima, some narrow ones, none.

    Returns
    -------
    tuple
        (table, the clusters' centres, shape, act_aligned, discard).
    """
    rng = np.random.default_rng(5)
    centres = np.array([[8.0, 10.0], [20.0, 30.0], [8.0, 30.0]])
    parts = []
    # A: 40 kept events and 60 narrow-censored maxima (narrow share 0.6)
    parts.append((rng.normal(centres[0], 0.3, (40, 2)), 10.0, 0))
    parts.append((rng.normal(centres[0], 0.3, (60, 2)), 7.0, 1))
    # B: 60 kept events and 40 narrow-censored maxima (0.4)
    parts.append((rng.normal(centres[1], 0.3, (60, 2)), 9.0, 0))
    parts.append((rng.normal(centres[1], 0.3, (40, 2)), 7.0, 1))
    # C: 40 kept events
    parts.append((rng.normal(centres[2], 0.3, (40, 2)), 12.0, 0))
    pos = np.vstack([p[0] for p in parts])
    n = pos.shape[0]
    table = _table(
        pos,
        np.concatenate([np.full(len(p[0]), p[1]) for p in parts]),
        np.arange(n) % 5,
        np.concatenate([np.full(len(p[0]), p[2]) for p in parts]),
    )
    shape = (30, 40)
    act_aligned = np.zeros((5,) + shape)
    discard = [np.zeros(4800, bool) for _ in range(5)]  # one minute each at 80 Hz
    return table, centres, shape, act_aligned, discard


def test_seed_event_stats_count_the_narrow_maxima_around_each_seed() -> None:
    """Narrow share of all maxima near a seed; trials not combined count for nothing."""
    table, centres, *_ = _seed_test_case()
    s = pm.seed_event_stats(centres, table, np.arange(5), 6.0)
    assert s["n_maxima"].tolist() == [100, 100, 40]
    assert s["n_events"].tolist() == [40, 60, 40]
    assert s["narrow_share"] == pytest.approx([0.6, 0.4, 0.0])
    none = pm.seed_event_stats(centres, table, np.array([], int), 6.0)
    assert none["n_maxima"].tolist() == [0, 0, 0] and np.isnan(none["narrow_share"]).all()
    # maxima below the strength cut or farther than SEED_TEST_RADIUS_PX belong to no seed
    assert pm.seed_event_stats(centres, table, np.arange(5), 11.0)["n_maxima"].tolist() == [
        0,
        0,
        40,
    ]
    far = pm.seed_event_stats(centres + 3.0, table, np.arange(5), 6.0)
    assert far["n_maxima"].sum() == 0
    assert pm.seed_event_stats(np.zeros((0, 2)), table, np.arange(5), 6.0)["n_maxima"].size == 0


def test_narrow_seeds_removes_seeds_above_the_share() -> None:
    """Above the share a seed goes; 1 turns the test off; a seed without maxima stays."""
    table, centres, *_ = _seed_test_case()
    s = pm.seed_event_stats(centres, table, np.arange(5), 6.0)
    assert pm.narrow_seeds(s).tolist() == [True, False, False]
    assert pm.narrow_seeds(s, 0.3).tolist() == [True, True, False]
    assert not pm.narrow_seeds(s, 1.0).any()
    empty = dict(s, narrow_share=np.full(3, np.nan))
    assert not pm.narrow_seeds(empty).any()


def test_narrow_test_removes_seeds_before_the_solve() -> None:
    """precision_map_seeds applies the narrow test to its final seeds and counts what it removes."""
    table, centres, shape, act_aligned, discard = _seed_test_case()
    args = (table, 6.0, act_aligned, np.arange(5), discard, 80.0, np.zeros(shape), None, 1.1)
    info = {}
    off = pm.precision_map_seeds(*args, info, max_narrow_share=1.0)
    assert len(off) == 3 and info["narrow_removed"] == 0
    info = {}
    on = pm.precision_map_seeds(*args, info)
    assert on.shape == (2, 4)
    assert info["narrow_removed"] == 1 and info["seeds"] == 2
    assert np.abs(on[:, 1:3] - centres[0]).max(axis=1).min() > 1.0


def test_plan_params_check_the_narrow_test() -> None:
    """The narrow test is on at 0.5 by default, and old plans read with it off."""
    import json

    from giant_python.extraction.raster.plan import PlanParams, _saved_params

    assert PlanParams(peak_method="precision_map").seed_max_narrow_share == 0.5
    for bad in (0.0, 1.5, True, "0.5", np.nan):
        with pytest.raises(ValueError, match="seed_max_narrow_share"):
            PlanParams(seed_max_narrow_share=bad)
    saved = PlanParams(**_saved_params(json.dumps({"peak_method": "precision_map"})))
    assert saved.seed_max_narrow_share == 1.0


def test_window_masses_factor_into_rows_and_columns() -> None:
    """A window's Gaussian masses and their centre gradients equal the cell-by-cell sums."""
    rng = np.random.default_rng(11)
    imaged = rng.random((30, 30)) > 0.1
    centres = np.array([[12.3, 14.8], [15.1, 13.2]])
    win = pm._window_cells(centres, imaged)
    plain = np.asarray(win).copy()
    assert hasattr(win, "keep") and not hasattr(plain, "keep")
    vb = np.array([0.02, 0.1, 0.4])
    for mu in (np.array([12.9, 14.1]), np.array([10.0, 17.5])):
        s2 = np.array([0.0, 0.3, 2.0])
        np.testing.assert_allclose(
            pm._log_mass(mu, s2, vb, win), pm._log_mass(mu, s2, vb, plain), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            pm._log_mass_grad(mu, 0.3, vb, win),
            pm._log_mass_grad(mu, 0.3, vb, plain),
            rtol=1e-10,
            atol=1e-14,
        )


def _shoulder_field() -> tuple:
    """Return six broad sources, each with a strong shoulder 2.2 px away, and the candidates.

    The candidates, highest first: each source's real shoulder (kept); a place on its other flank
    (a tail: not kept) and one 3 px beyond its real shoulder, both within ``SHOULDER_NEIGHBOUR_PX``
    of that shoulder (tested with it as a neighbour); and a place 4 px out on the other flank,
    farther than that from it (its neighbour is the source's seed alone).

    Returns
    -------
    tuple
        (seeds, shoulders, pos, var, imaged).
    """
    rng = np.random.default_rng(13)
    centres = np.array(
        [[12.0, 12.0 + 20.0 * k] for k in range(3)] + [[36.0, 12.0 + 20.0 * k] for k in range(3)]
    )
    pos, u = [], []
    for c in centres:
        pos += [rng.normal(c, 0.9, (600, 2)), rng.normal(c + [0.0, 2.2], 0.3, (30, 2))]
        u += [np.full(600, 8.0), np.full(30, 20.0)]
    real = centres + [0.0, 2.2]
    tails = centres - [0.0, 2.2]
    beyond = centres + [0.0, 5.2]
    far = centres - [0.0, 4.0]
    shoulders = np.vstack([real, tails, beyond, far])
    pos, u = np.vstack(pos), np.concatenate(u)
    return centres, shoulders, pos, pm.event_variance(u), np.ones((50, 72), bool)


def _spawned_workers(workers: int, initargs: tuple) -> object:
    """Start spawned shoulder-testing workers without comparing their BLAS threads.

    The comparison needs threadpoolctl or /proc/self/maps, which a test machine may lack; the
    shoulder tests give the same results here whatever the threads.

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor
        The pool.
    """
    import concurrent.futures as cf
    import multiprocessing

    return cf.ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=pm._shoulder_init,
        initargs=initargs,
    )


def test_shoulders_tested_in_workers_keep_the_same_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Workers test every shoulder ahead; the ordered pass retests only beside kept shoulders.

    The kept shoulders are those of testing one after another; in this process only the
    shoulders within ``SHOULDER_NEIGHBOUR_PX`` of a shoulder kept before them are tested again;
    the others' tests from the workers are used.
    """
    seeds, shoulders, pos, var, imaged = _shoulder_field()
    one = pm.keep_shoulders(seeds, shoulders, pos, var, imaged)
    assert one.tolist() == list(range(6))  # the real shoulders; no tail, nothing beyond
    calls = []
    real = pm.shoulder_gain

    def spy(*args: object) -> tuple:
        """Count the tests made in this process.

        Returns
        -------
        tuple
            The real test's (gain, taken).
        """
        calls.append(args[3])
        return real(*args)

    monkeypatch.setattr(pm, "SHOULDER_PARALLEL_MIN", 2)
    monkeypatch.setattr(pm, "shoulder_gain", spy)
    monkeypatch.setattr(pm, "_start_workers", _spawned_workers)  # without the BLAS check
    two = pm.keep_shoulders(seeds, shoulders, pos, var, imaged, workers=2)
    assert two.tolist() == one.tolist()
    # tested here again: the tails and the places beyond, near a kept shoulder; not the far ones
    assert np.array_equal(np.array(calls), shoulders[6:18])


def test_shoulders_are_tested_here_when_workers_would_not_pay_or_errors_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Below SHOULDER_PARALLEL_MIN shoulders, or with numpy errors that call, no worker starts."""
    seeds, shoulders, pos, var, imaged = _shoulder_field()
    started = []
    monkeypatch.setattr(pm, "_start_workers", lambda *a: started.append(a) or None)
    assert pm.keep_shoulders(seeds, shoulders, pos, var, imaged, workers=4).tolist() == list(
        range(6)
    )
    assert not started  # 24 shoulders: fewer than SHOULDER_PARALLEL_MIN
    monkeypatch.setattr(pm, "SHOULDER_PARALLEL_MIN", 2)
    with np.errstate(all="call", call=lambda *a: None):  # restores the callback too
        assert pm.keep_shoulders(seeds, shoulders, pos, var, imaged, workers=4).size == 6
    assert not started
    pm.keep_shoulders(seeds, shoulders, pos, var, imaged, workers=4)
    assert started and started[0][0] == 4  # no pool: tested here, the same seeds


def test_a_shoulder_task_returns_its_warnings_and_error() -> None:
    """A worker's test gives its result, the warnings it gave and the error it ended with."""
    seeds, shoulders, pos, var, imaged = _shoulder_field()
    pm._shoulder_init(pos, var, imaged)
    try:
        result, caught, error = pm._shoulder_task((seeds[:1], shoulders[0], np.geterr()))
        assert error is None and result == pm.shoulder_gain(
            pos, var, seeds[:1], shoulders[0], imaged
        )
        result, caught, error = pm._shoulder_task((seeds[:1], np.array([1.0]), np.geterr()))
        assert result is None and isinstance(error, Exception)
    finally:
        pm._SHOULDER_DATA = None


def test_workers_must_be_a_positive_integer() -> None:
    """keep_shoulders and precision_map_seeds check their workers whatever the data."""
    seeds, shoulders, pos, var, imaged = _shoulder_field()
    table, _, shape, act_aligned, discard = _seed_test_case()
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError):
            pm.keep_shoulders(seeds, shoulders[:1], pos, var, imaged, workers=bad)
        with pytest.raises(ValueError):  # no combined trial: nothing to seed, still checked
            pm.precision_map_seeds(
                table,
                6.0,
                act_aligned,
                np.array([], int),
                discard,
                80.0,
                np.zeros(shape),
                None,
                workers=bad,
            )


def test_a_test_from_the_workers_replays_its_warnings_then_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test used from the workers gives its warnings, then its error, where the pass reaches it.

    A test made unusable by a shoulder kept before it gives neither: that shoulder is tested
    again here. The workers are threads of this process with a stand-in for the task.
    """
    import concurrent.futures as cf
    import warnings

    seeds, shoulders, pos, var, imaged = _shoulder_field()

    def task(args: tuple) -> tuple:
        """Fail on the first far place and on the first tail; test the others for real.

        Returns
        -------
        tuple
            (result, warnings, error) as the workers' task.
        """
        neighbours, c, _ = args
        if np.array_equal(c, shoulders[18]):  # far from any kept shoulder: used
            return (0.0, 0.0), [(UserWarning("far test"), __file__, 1)], RuntimeError("far error")
        if np.array_equal(c, shoulders[6]):  # beside a kept shoulder: tested again
            return (1e9, 1e9), [(UserWarning("tail test"), __file__, 2)], RuntimeError("tail")
        return pm.shoulder_gain(pos, var, neighbours, c, imaged), [], None

    monkeypatch.setattr(pm, "SHOULDER_PARALLEL_MIN", 2)
    monkeypatch.setattr(pm, "_start_workers", lambda workers, initargs: cf.ThreadPoolExecutor(2))
    monkeypatch.setattr(pm, "_shoulder_task", task)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="far error"):
            pm.keep_shoulders(seeds, shoulders, pos, var, imaged, workers=2)
    messages = [str(w.message) for w in caught]
    assert "far test" in messages and "tail test" not in messages
