"""Tests of the precision map's second round (residual re-seeding)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from giant_python.extraction.raster import precision_map as pm
from giant_python.extraction.raster import residual_seeds as rs

PROFILE = (0.3**2, 1.2**2, 0.3)
"""A real-like single-source profile: core SD 0.3 px, halo SD 1.2 px holding 30%."""


def _source(rng: np.random.Generator, centre: np.ndarray, n: int, u: float = 10.0) -> np.ndarray:
    """Return ``n`` events of strength ``u`` from a source of :data:`PROFILE` at ``centre``.

    Returns
    -------
    ndarray of shape (n, 2)
        The events, px.
    """
    v = pm.event_variance(np.full(n, u))
    halo = rng.random(n) < PROFILE[2]
    sd = np.sqrt(np.where(halo, PROFILE[1], PROFILE[0]) + v)
    return np.asarray(centre, float) + rng.normal(size=(n, 2)) * sd[:, None]


def _field(seed: int = 0, n_sources: int = 12, n: int = 500) -> tuple:
    """Return isolated sources on a grid 12 px apart, with 300 uniform background events.

    Returns
    -------
    pos : ndarray of shape (m, 2)
        The events, px.
    var : ndarray of shape (m,)
        Their localization variances.
    centres : ndarray of shape (n_sources, 2)
        The sources, px.
    shape : tuple of int
        The field.
    """
    rng = np.random.default_rng(seed)
    cols = 4
    centres = np.array([
        [8.0 + 12.0 * (i // cols), 8.0 + 12.0 * (i % cols)] for i in range(n_sources)
    ])
    shape = (int(centres[:, 0].max()) + 9, int(centres[:, 1].max()) + 9)
    parts = [_source(rng, c, n) for c in centres]
    parts.append(rng.uniform([0.0, 0.0], shape, (300, 2)))
    pos = np.vstack(parts)
    return pos, pm.event_variance(np.full(len(pos), 10.0)), centres, shape


def test_profile_density_is_a_density() -> None:
    """The profile's density integrates to one for any localization variance."""
    yy, xx = np.mgrid[-12:12:0.05, -12:12:0.05]
    d2 = yy**2 + xx**2
    for v in (0.05, 0.3, 1.0):
        mass = rs.profile_density(d2, v, PROFILE).sum() * 0.05**2
        assert mass == pytest.approx(1.0, abs=1e-3)


def test_session_profile_recovers_the_sources_profile() -> None:
    """Isolated bright sources give back their core, halo and the halo's share."""
    pos, var, centres, _ = _field()
    profile, info = rs.session_profile(pos, var, centres)
    assert info["sources"] == len(centres)
    assert info["core_px"] == pytest.approx(0.3, abs=0.1)
    assert info["halo_px"] == pytest.approx(1.2, abs=0.35)
    assert info["halo_share"] == pytest.approx(0.3, abs=0.12)
    assert profile == pytest.approx((
        info["core_px"] ** 2,
        info["halo_px"] ** 2,
        info["halo_share"],
    ))


def test_session_profile_falls_back_with_too_few_sources() -> None:
    """Fewer than three isolated bright sources give the default profile."""
    pos, var, centres, _ = _field(n_sources=2)
    profile, info = rs.session_profile(pos, var, centres)
    assert profile == rs.DEFAULT_PROFILE and info == {"sources": 2}
    assert rs.session_profile(np.zeros((0, 2)), np.zeros(0), centres)[0] == rs.DEFAULT_PROFILE


def test_session_profile_falls_back_when_the_centre_is_empty() -> None:
    """Sources with no event in the innermost annulus give the default profile, not an error."""
    rng = np.random.default_rng(2)
    centres = np.array([[8.0, 8.0 + 12.0 * i] for i in range(4)])
    parts = []
    for c in centres:  # 40 events on a ring 0.5-1.4 px out: none within 0.25 px
        r = rng.uniform(0.5, 1.4, 40)
        a = rng.uniform(0, 2 * np.pi, 40)
        parts.append(c + np.column_stack([r * np.cos(a), r * np.sin(a)]))
    pos = np.vstack(parts)
    var = pm.event_variance(np.full(len(pos), 10.0))
    profile, info = rs.session_profile(pos, var, centres)
    assert profile == rs.DEFAULT_PROFILE and info == {"sources": 4}


def test_session_profile_falls_back_without_a_peak() -> None:
    """A centre less dense than the annuli 4-5 px out gives the default profile, not an error.

    Each source: one event within 0.25 px, 40 on a ring 0.5-1.4 px out and 256 on a ring 4.5 px
    out (the fit's starting floor would exceed its upper bound).
    """
    rng = np.random.default_rng(4)
    centres = np.array([[12.0, 12.0 + 16.0 * i] for i in range(4)])
    parts = []
    for c in centres:
        parts.append(c[None] + [[0.1, 0.0]])
        for r_lo, r_hi, n in ((0.5, 1.4, 40), (4.5, 4.5, 256)):
            r = rng.uniform(r_lo, r_hi, n)
            a = rng.uniform(0, 2 * np.pi, n)
            parts.append(c + np.column_stack([r * np.cos(a), r * np.sin(a)]))
    pos = np.vstack(parts)
    var = pm.event_variance(np.full(len(pos), 10.0))
    profile, info = rs.session_profile(pos, var, centres)
    assert profile == rs.DEFAULT_PROFILE and info == {"sources": 4}


def test_fit_recovers_the_sources_counts_and_centres() -> None:
    """Started 0.5 px off, the fit finds each source's centre and its events.

    The background takes the rest, and the intensity is that of the returned parameters.
    """
    pos, var, centres, shape = _field(n_sources=8)
    imaged = np.ones(shape, bool)
    fit = rs.fit_sources(pos, var, centres + 0.5, imaged, PROFILE)
    assert np.hypot(*(fit.centres - centres).T).max() < 0.15
    np.testing.assert_allclose(fit.counts, 500, rtol=0.1)
    assert fit.background == pytest.approx(len(pos) - fit.counts.sum(), rel=1e-6)
    assert fit.iterations <= rs.EM_ITERATIONS
    lam = np.zeros(len(pos))
    for c, n in zip(fit.centres, fit.counts):
        lam += (
            n
            * rs.profile_density(((pos - c) ** 2).sum(1), var, PROFILE)
            * (np.hypot(*(pos - c).T) <= rs.RADIUS_PX)
        )
    pr, pc = (np.clip(np.floor(pos[:, k] + 0.5).astype(int), 0, shape[k] - 1) for k in (0, 1))
    floor = rs.BACKGROUND_FLOOR * fit.background / imaged.sum()
    lam += np.maximum(fit.background_map[pr, pc], floor)
    np.testing.assert_allclose(fit.intensity, lam, rtol=1e-9)


def test_fit_intensity_uses_the_returned_centres_pairs() -> None:
    """Started 2 px off, the returned intensity is that of the returned centres.

    Each event counts the sources within ``RADIUS_PX`` of them: the pairs are found again at
    the end.
    """
    pos, var, centres, shape = _field(n_sources=8)
    imaged = np.ones(shape, bool)
    fit = rs.fit_sources(pos, var, centres + [2.0, 0.0], imaged, PROFILE)
    lam = np.zeros(len(pos))
    for c, n in zip(fit.centres, fit.counts):
        near = np.hypot(*(pos - c).T) <= rs.RADIUS_PX
        lam += n * rs.profile_density(((pos - c) ** 2).sum(1), var, PROFILE) * near
    pr, pc = (np.clip(np.floor(pos[:, k] + 0.5).astype(int), 0, shape[k] - 1) for k in (0, 1))
    floor = rs.BACKGROUND_FLOOR * fit.background / imaged.sum()
    lam += np.maximum(fit.background_map[pr, pc], floor)
    np.testing.assert_allclose(fit.intensity, lam, rtol=1e-9)


def test_background_has_a_floor_outside_the_imaged_area() -> None:
    """Events on pixels outside the imaged area get at least the background's floor.

    A near-zero background would give them enormous weight in the score map.
    """
    pos, var, centres, shape = _field(n_sources=8)
    imaged = np.ones(shape, bool)
    imaged[:, : shape[1] // 2] = False
    fit = rs.fit_sources(pos, var, centres, imaged, PROFILE)
    outside = pos[:, 1] + 0.5 < shape[1] // 2
    floor = rs.BACKGROUND_FLOOR * fit.background / imaged.sum()
    assert np.all(fit.intensity[outside] >= floor * (1 - 1e-12))
    assert np.all(fit.background_map[~imaged] == 0)


def test_score_map_matches_the_direct_sum() -> None:
    """The binned score map equals the weighted events' profiles summed at the cells.

    Within 2% where it is at least a twentieth of its peak, and 1% of the peak everywhere: the
    filters' kernels are truncated at 3.5 SDs and normalized on the grid.
    """
    rng = np.random.default_rng(3)
    shape = (10, 12)
    pos = rng.uniform([2, 2], [8, 10], (60, 2))
    var = pm.event_variance(np.full(60, 10.0))  # one class of variance: the binning is exact
    lam = rng.uniform(0.5, 2.0, 60)
    S = rs.score_map(pos, var, lam, shape, PROFILE, 0.25)
    cells = np.argwhere(np.ones(S.shape, bool))
    cc = -0.5 + (cells + 0.5) * 0.25
    # the binning moves each event to its cell's centre
    snapped = -0.5 + (np.floor((pos + 0.5) / 0.25) + 0.5) * 0.25
    direct = np.zeros(len(cc))
    for p, v, w in zip(snapped, var, 1 / lam):
        direct += w * rs.profile_density(((cc - p) ** 2).sum(1), v, PROFILE)
    got = S[cells[:, 0], cells[:, 1]]
    big = direct >= 0.05 * direct.max()
    assert np.max(np.abs(got - direct)[big] / direct[big]) < 0.02
    assert np.max(np.abs(got - direct)) < 0.01 * direct.max()


def test_gain_is_large_only_where_events_are_unexplained() -> None:
    """With the sources fitted, a hidden neighbour gains far more than its place without one."""
    rng = np.random.default_rng(5)
    pos, var, centres, shape = _field(n_sources=8)
    flank = centres[0] + [0.0, 2.5]
    hidden = _source(rng, flank, 120)
    imaged = np.ones(shape, bool)
    tree_with = np.vstack([pos, hidden])
    var_with = pm.event_variance(np.full(len(tree_with), 10.0))
    fit = rs.fit_sources(tree_with, var_with, centres, imaged, PROFILE)
    gain, count = rs.source_gain(
        tree_with, var_with, fit.intensity, flank, PROFILE, cKDTree(tree_with)
    )
    assert gain > rs.SECOND_ROUND_GAIN and count > 60
    fit0 = rs.fit_sources(pos, var, centres, imaged, PROFILE)
    gain0, _ = rs.source_gain(pos, var, fit0.intensity, flank, PROFILE, cKDTree(pos))
    assert gain0 < 10


def _round_case(hidden: int = 120, seed: int = 0) -> tuple:
    """Return the arguments of :func:`~.residual_seeds.second_round` for a field.

    The field has a hidden neighbour 2.5 px from its first source (none when ``hidden`` is 0).

    Returns
    -------
    tuple
        (pos, var, seeds, L, threshold, exposure, placeable, imaged, merge_px) and the
        neighbour's place.
    """
    rng = np.random.default_rng(seed + 100)
    pos, var, centres, shape = _field(seed=seed, n_sources=8)
    flank = centres[0] + [0.0, 2.5]
    if hidden:
        pos = np.vstack([pos, _source(rng, flank, hidden)])
        var = pm.event_variance(np.full(len(pos), 10.0))
    minutes = 5.0
    L = pm.render_events(shape, pos, var) / minutes
    imaged = np.ones(shape, bool)
    act = np.zeros(shape)
    args = (
        pos,
        var,
        centres,
        L,
        1.1,
        np.full(shape, minutes),
        lambda rc: pm.place_ok(rc, act, None),
        imaged,
        pm.MERGE_PX,
    )
    return args, flank


def test_second_round_finds_a_hidden_neighbour_and_nothing_else() -> None:
    """A neighbour with a fifth of a source's events 2.5 px away is found where it is.

    A field without one gets no second-round seed. The info records the round.
    """
    args, flank = _round_case()
    info: dict = {}
    rc, gains = rs.second_round(*args, info=info)
    assert len(rc) == 1 and np.hypot(*(rc[0] - flank)) < 0.4
    assert gains[0] >= rs.SECOND_ROUND_GAIN
    assert info["second_round_seeds"] == 1 and info["second_round_gains"] == [gains[0]]
    assert info["second_round_candidates"] >= 1 and info["profile"]["sources"] == 8
    empty, _ = _round_case(hidden=0)
    rc0, _ = rs.second_round(*empty)
    assert rc0.shape == (0, 2)


def test_second_round_settings() -> None:
    """An infinite gain is no second round, and the same inputs give the same seeds.

    A merge radius beyond the neighbour's distance leaves it untested.
    """
    args, flank = _round_case()
    info: dict = {}
    rc, gains = rs.second_round(*args, gain=np.inf, info=info)
    assert rc.shape == (0, 2) and gains.shape == (0,) and info["second_round_seeds"] == 0
    a, _ = rs.second_round(*args)
    b, _ = rs.second_round(*args)
    np.testing.assert_array_equal(a, b)
    assert rs.ANCHOR_PX == 1.0
    # a merge radius beyond the neighbour's distance leaves it untested
    far = args[:-1] + (3.0,)
    assert rs.second_round(*far)[0].shape == (0, 2)
