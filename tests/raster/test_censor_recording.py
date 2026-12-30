"""Tests of the censor decided on a whole recording (prototype)."""

from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.extraction.raster.censor_recording import (
    PATTERN_ONE,
    PATTERN_TWO,
    PATTERN_UNCLEAR,
    censored_images,
    decide_path,
    pooled_thresholds,
    to_consensus,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
)

from .test_raster_silo_stages import fake  # noqa: F401


def _events(
    rows: npt.ArrayLike,
    cols: npt.ArrayLike,
    u: npt.ArrayLike,
    m_major: npt.ArrayLike,
    m_minor: npt.ArrayLike,
    theta: float = 0.0,
    sharp: float = 0.3,
    decay: float = 0.4,
) -> dict[str, np.ndarray]:
    """Make recorded maxima at ``(rows, cols)`` (their centroids there).

    Returns
    -------
    dict[str, np.ndarray]
        The maxima's fields, one value per maximum.
    """
    n = len(rows)

    def full(x: npt.ArrayLike) -> np.ndarray:
        """``x`` repeated for every event.

        Returns
        -------
        np.ndarray
            ``x`` as floats, one per event.
        """
        return np.broadcast_to(np.asarray(x, float), (n,)).copy()

    return dict(
        row=np.asarray(rows, int),
        col=np.asarray(cols, int),
        u=full(u).astype(np.float32),
        value=full(10.0).astype(np.float32),
        m_major=full(m_major),
        m_minor=full(m_minor),
        cen_dr=np.asarray(rows, float) % 1,
        cen_dc=np.asarray(cols, float) % 1,
        theta=full(theta),
        sharp=full(sharp),
        decay=full(decay),
    )


def _concat(*parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One record from several groups of events.

    Returns
    -------
    dict[str, np.ndarray]
        The events of all groups, with a weight of 0.01 at every pixel.
    """
    rec = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rec["weight"] = np.full((80, 80), 0.01, np.float32)
    return rec


def _background(rng: np.random.Generator, n: int = 400) -> dict[str, np.ndarray]:
    """Point events spread over the field.

    They are the recording's point population for the thresholds.

    Returns
    -------
    dict[str, np.ndarray]
        The events, as made by `_events`.
    """
    r = rng.uniform(5, 75, n)
    c = rng.uniform(5, 75, n)
    m = rng.normal(1.40, 0.04, n)
    return _events(np.floor(r), np.floor(c), rng.uniform(9, 30, n), m, m - 0.02)


def test_pooled_thresholds_pool_every_record() -> None:
    """The recording's thresholds come from all its records together, the narrow maxima left out."""
    rng = np.random.default_rng(0)
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    a, b = _background(rng, 200), _background(rng, 200)
    noise = _events([5] * 50, [5] * 50, 12, 3.0, 1.0, sharp=2.0, decay=0.1)
    pooled = pooled_thresholds([_concat(a, noise), None, _concat(b)], p)
    m = np.r_[a["m_major"], b["m_major"]]
    assert pooled["n"] == 400
    assert 1.40 < pooled["thr"][3] < 1.40 + 3 * np.std(m)
    assert np.all(np.abs(pooled["m_point"][2:6] - 1.40) < 0.03)


def test_to_consensus_inverts_the_warp() -> None:
    """Positions of a trial's frame go to the consensus points the warp maps onto them."""
    shifts = np.array([[0.0, 0.0], [1.5, -2.0]])
    warp = TrialWarp.from_shifts(shifts)
    pos = np.array([[10.0, 20.0], [33.3, 41.7]])
    cons = to_consensus(warp, shifts, 1, pos)
    r, c = warp.coords(1, cons[:, 0], cons[:, 1])
    np.testing.assert_allclose(np.column_stack([r, c]), pos, atol=1e-9)


def test_pattern_censors_two_sources_and_spares_one_large_source() -> None:
    """The pattern censors the joint event of two sources and spares one large source.

    A wide event with point-like events at both ends of its axis (two
    sources) is censored; wide events whose recording shows them centred
    on one place (one large source) are kept; a wide event with nothing
    around it is censored by its width; narrow ones by the narrow rule;
    point events never.
    """
    rng = np.random.default_rng(1)
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    bg = _background(rng)
    # two sources 3.5 px apart along the columns at (20, 20): private point
    # events at the ends, one joint (wide, elongated) event between them
    ends = _events([20] * 6, [18, 18, 18, 21, 22, 22], 15, 1.4, 1.38)
    joint = _events([20], [20], 20, 2.0, 1.4, theta=np.pi / 2)
    # one large source at (50, 50): wide events, all centred there
    large = _events([50] * 6, [50] * 6, 20, 2.0, 1.9, theta=np.pi / 2)
    alone = _events([65], [20], 20, 2.0, 1.4, theta=0.0)
    narrow = _events([10], [60], 12, 1.4, 1.4, sharp=2.0, decay=0.1)
    rec = _concat(bg, ends, joint, large, alone, narrow)
    shifts = np.zeros((1, 2))
    pooled = pooled_thresholds([rec], p)
    d = decide_path([rec], TrialWarp.from_shifts(shifts), shifts, pooled, p)
    code, tab = d["codes"][0], d["table"]
    n_bg = bg["u"].size
    i_joint = n_bg + 6
    i_large = np.arange(i_joint + 1, i_joint + 7)
    i_alone, i_narrow = i_joint + 7, i_joint + 8
    assert tab["pattern"][i_joint] == PATTERN_TWO and code[i_joint] == 2
    assert np.all(tab["pattern"][i_large] == PATTERN_ONE)
    assert np.all(code[i_large] == 0)
    assert tab["pattern"][i_alone] == PATTERN_UNCLEAR and code[i_alone] == 2
    assert code[i_narrow] == 1
    assert np.mean(code[:n_bg] > 0) < 0.15


def test_censored_images_remove_squared_values_through_the_weights() -> None:
    """A censored maximum takes its squared value times its pixel's weight out of its trial's image.

    Nothing else changes.
    """
    rec = _concat(_events([3, 4], [5, 6], 12, 1.4, 1.4))
    act = np.ones((2, 80, 80))
    out = censored_images(act, [rec, None], [np.array([2, 0], np.int8), None])
    assert out[0, 3, 5] == pytest.approx(1.0 - 100 * 0.01, abs=1e-6)
    out[0, 3, 5] = 1.0
    assert np.array_equal(out, act)


def _narrow_record(
    shape: tuple[int, ...], r: int, c: int, n_points: int = 200, seed: int = 0
) -> dict[str, np.ndarray]:
    """Make a recording-scope record of one trial.

    Point events spread over the field and one sharp, fast maximum at
    ``(r, c)`` (value 10, weight 0.01 everywhere).

    Returns
    -------
    dict[str, np.ndarray]
        The record.
    """
    rng = np.random.default_rng(seed)
    pr = rng.integers(8, shape[0] - 8, n_points)
    pc = rng.integers(8, shape[1] - 8, n_points)
    m = rng.normal(1.40, 0.04, n_points)
    pts = _events(pr, pc, rng.uniform(9, 30, n_points), m, m - 0.02)
    spike = _events([r], [c], 12, 1.4, 1.4, sharp=2.0, decay=0.1)
    rec = {k: np.concatenate([pts[k], spike[k]]) for k in pts}
    rec["weight"] = np.full(shape, 0.01, np.float32)
    return rec


def test_plan_censors_recorded_maxima_of_combined_trials() -> None:
    """Through plan_path, the narrow maxima of combined trials are censored and recorded.

    A narrow maximum of a combined trial leaves the activity image (by its
    weighted squared value) and the plan's censor table records it; a trial
    the plan does not combine takes no part.
    """
    from giant_python.extraction.raster.plan import (
        PlanParams,
        _censor_aligned,
        plan_path,
    )

    from .test_raster_plan import _synthetic_trials

    trials = _synthetic_trials()
    shape = trials[0].act_im.shape
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    records = [_narrow_record(shape, 20, 40, seed=t) for t in range(5)]
    censor = dict(records=records, pooled=pooled_thresholds(records, p), params=p)
    plain = plan_path(trials, params=PlanParams(peak_th=12.0))
    details = {}
    cens = plan_path(trials, params=PlanParams(peak_th=12.0), censor=censor, details=details)
    table = details["censor"]
    spikes = table["narrow"] & (table["u"] == 12)
    assert spikes.sum() == 5
    diff = cens.act_im - plain.act_im
    r, c = np.unravel_index(np.nanargmin(diff), diff.shape)
    assert np.nanmin(diff) < 0 and abs(r - 20) <= 3 and abs(c - 40) <= 3
    # a trial left out of the combination: no decisions, image unchanged
    act = np.zeros((5,) + shape)
    aligned = act.copy()
    warp = TrialWarp.from_shifts(np.zeros((5, 2)))
    out = {}
    _censor_aligned(
        censor,
        act,
        aligned,
        warp,
        np.zeros((5, 2)),
        False,
        PlanParams(),
        out,
        np.array([0, 1, 2, 3]),
    )
    assert 4 not in set(out["censor"]["trial"].tolist())
    assert np.array_equal(aligned[4], act[4])
    assert aligned[0][20, 40] == pytest.approx(-1.0)


def test_spot_evidence_only_from_the_runs_own_plan(tmp_path: Path) -> None:
    """The spot annotation adds the censor's counts only from the run's own plan.

    The plan file must be the one the summary's path was collected from (its
    recorded ``plan_hash``); a summary that does not record it is not trusted.
    """
    from types import SimpleNamespace

    from giant_python.extraction.raster.spots import SpotSettings
    from giant_python.pipeline.silo_spots import _add_evidence

    pf, summ = tmp_path / "plan.h5", tmp_path / "sum.h5"
    with h5py.File(pf, "w") as h:
        h.attrs["settings_hash"] = "p1"
        g = h.create_group("censor")
        g["cons_row"] = np.array([10.0], np.float32)
        g["cons_col"] = np.array([10.0], np.float32)
        g["candidate"] = np.array([True])
        g["pattern"] = np.array([PATTERN_TWO])
        g["censored"] = np.array([2], np.int8)
    with h5py.File(summ, "w") as h:
        h.create_group("Path1/sources/spots")
    session = SimpleNamespace(plan_file=lambda d: pf)
    args = (np.array([[10.0, 10.0]]), [np.array([0])], SpotSettings())
    for made, why in (("p1", None), ("p0", "made again"), (None, "record")):
        with h5py.File(summ, "a") as h:
            spots = h["Path1/sources/spots"]
            for k in list(spots):
                del spots[k]
            h["Path1"].attrs.pop("plan_hash", None)
            if made is not None:
                h["Path1"].attrs["plan_hash"] = made
        if why is None:
            _add_evidence(session, summ, "Path1", 0, *args)
        else:
            with pytest.warns(UserWarning, match=why):
                _add_evidence(session, summ, "Path1", 0, *args)
        with h5py.File(summ, "r") as h:
            got = "rec_events" in h["Path1/sources/spots"]
        assert got == (why is None)


def test_spot_evidence_counts_the_censor_table(tmp_path: Path) -> None:
    """The spot evidence counts the censor table's maxima per spot.

    Per spot, the recorded maxima within the link distance of its
    sources, and how many were wide, censored, two-cluster or one-cloud.
    """
    from giant_python.extraction.raster.spots import SpotSettings
    from giant_python.pipeline.silo_spots import record_evidence

    f = tmp_path / "path1.h5"
    with h5py.File(f, "w") as h:
        g = h.create_group("censor")
        g["cons_row"] = np.array([10.0, 10.5, 30.0, 30.2], np.float32)
        g["cons_col"] = np.array([10.0, 11.0, 30.0, 29.0], np.float32)
        g["candidate"] = np.array([True, False, True, True])
        g["pattern"] = np.array([PATTERN_TWO, 0, PATTERN_ONE, PATTERN_ONE])
        g["censored"] = np.array([2, 0, 0, 0], np.int8)
    rc = np.array([[10.0, 10.5], [30.0, 29.5]])
    members = [np.array([0]), np.array([1])]
    ev = record_evidence(f, rc, members, SpotSettings())
    assert ev["rec_events"].tolist() == [2, 2]
    assert ev["rec_joint"].tolist() == [1, 0]
    assert ev["rec_two"].tolist() == [1, 0]
    assert ev["rec_one"].tolist() == [0, 2]
    assert record_evidence(tmp_path / "none.h5", rc, members, SpotSettings()) is None


def test_plans_wait_for_every_path_in_the_recording_scope() -> None:
    """With the recording-scope censor no path's plan starts while any path still localizes.

    Its plan pools every path's records. Otherwise each path's plan starts
    once its own trials are done.
    """
    from giant_python.pipeline.silo import _plan_ready

    pending = {0: 0, 1: 2}
    assert _plan_ready(pending, 0, whole=False)
    assert not _plan_ready(pending, 1, whole=False)
    assert not _plan_ready(pending, 0, whole=True)
    assert _plan_ready({0: 0, 1: 0}, 0, whole=True)


def test_read_records_requires_records_of_the_scope(tmp_path: Path) -> None:
    """Pooling for the recording scope refuses a missing record and one made in the trial scope.

    The trial scope's maxima were already left out of the localization.
    Empty records of trials left out are kept as None.
    """
    from giant_python.extraction.raster.censor_recording import read_records

    rec = _concat(_events([3], [4], 12, 1.4, 1.4))
    good, trial, empty = (tmp_path / f"{n}.npz" for n in "abc")
    np.savez(good, scope=np.asarray("recording"), **rec)
    np.savez(trial, scope=np.asarray("trial"), **rec)
    np.savez(empty, left_out=np.asarray(True))
    out = read_records([good, empty, None], scope="recording")
    assert out[0]["u"].size == 1 and out[1] is None and out[2] is None
    with pytest.raises(ValueError, match="scope 'trial'"):
        read_records([good, trial], scope="recording")
    with pytest.raises(ValueError, match="missing"):
        read_records([tmp_path / "none.npz"], scope="recording")
    assert read_records([tmp_path / "none.npz"]) == [None]


def test_narrow_rule_alone_reads_no_thresholds_file() -> None:
    """The narrow rule needs no wide thresholds: a 'file' calibration without a file is not read."""
    rng = np.random.default_rng(2)
    p = RasterLocalizationParams(
        censor="narrow", censor_scope="recording", censor_calibration="file"
    )
    pooled = pooled_thresholds([_concat(_background(rng, 100))], p)
    assert pooled["n"] == 100


def test_consensus_axes_follow_an_affine_warp() -> None:
    """A candidate's axis and half separation are carried into the consensus frame.

    The inverse of the trial's affine map carries them.
    """
    from giant_python.extraction.raster.censor_recording import (
        _consensus_axes,
    )

    phi, s = np.deg2rad(10.0), 1.05
    a = s * np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    affine = np.zeros((1, 2, 3))
    affine[0, :, :2] = a
    affine[0, :, 2] = [2.0, -3.0]
    warp = TrialWarp(affine)
    shifts = np.array([[2.0, -3.0]])
    theta = np.array([0.3, 0.3])
    cen = np.array([[40.0, 40.0], [20.0, 30.0]])
    axis, stretch = _consensus_axes(warp, shifts, 0, cen, theta, np.array([True, False]))
    v = np.linalg.solve(a, [np.cos(0.3), np.sin(0.3)])
    np.testing.assert_allclose(axis[0], v / np.linalg.norm(v), atol=1e-3)
    assert stretch[0] == pytest.approx(1 / s, abs=1e-3)
    assert np.isnan(axis[1]).all() and np.isnan(stretch[1])
    rigid, st = _consensus_axes(
        TrialWarp.from_shifts(shifts), shifts, 0, cen, theta, np.ones(2, bool)
    )
    np.testing.assert_allclose(rigid[0], [np.cos(0.3), np.sin(0.3)])
    np.testing.assert_allclose(st, 1.0)


def test_to_consensus_inverts_a_rotated_affine_plane() -> None:
    """A plane rotated by 90 degrees and scaled is inverted exactly.

    Plain fixed-point steps from the shift diverge on such a plane.
    """
    a = 1.2 * np.array([[0.0, -1.0], [1.0, 0.0]])
    affine = np.zeros((1, 2, 3))
    affine[0, :, :2] = a
    affine[0, :, 2] = [50.0, 5.0]
    warp = TrialWarp(affine)
    pos = np.array([[10.0, 20.0], [33.3, 41.7]])
    cons = to_consensus(warp, np.array([[50.0, 5.0]]), 0, pos)
    r, c = warp.coords(0, cons[:, 0], cons[:, 1])
    np.testing.assert_allclose(np.column_stack([r, c]), pos, atol=1e-9)


def test_short_candidates_are_kept() -> None:
    """A wide candidate with a short implied half separation is kept, without the pattern test.

    Its implied half separation is under PATTERN_MIN_HALF_PX (two sources
    within 1.2 px: no seed could lie between them).
    """
    from giant_python.extraction.raster.censor_recording import (
        PATTERN_SHORT,
    )

    rng = np.random.default_rng(4)
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    bg = _background(rng)
    pooled = pooled_thresholds([_concat(bg)], p)
    k = int(np.searchsorted(pooled["edges"], 15.0, side="right")) - 1
    m = float(pooled["thr"][k]) + 0.005
    assert np.sqrt(m**2 - pooled["m_point"][k] ** 2) < 0.6
    short = _events([40], [40], 15, m, 1.3, theta=0.0)
    rec = _concat(bg, short)
    shifts = np.zeros((1, 2))
    d = decide_path([rec], TrialWarp.from_shifts(shifts), shifts, pooled, p)
    i = bg["u"].size
    assert d["table"]["candidate"][i]
    assert d["table"]["pattern"][i] == PATTERN_SHORT
    assert d["codes"][0][i] == 0


def test_read_records_checks_hash_and_cut(tmp_path: Path) -> None:
    """Records are checked for their localization file's settings hash and the plan's cut.

    A record must carry its localization file's settings hash and hold
    every maximum from the plan's cut; empty records only the hash.
    """
    from giant_python.extraction.raster.censor_recording import read_records

    rec = _concat(_events([3], [4], 12, 1.4, 1.4))
    f, empty = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(
        f,
        scope=np.asarray("recording"),
        cut=np.asarray(6.0),
        settings_hash=np.asarray("h1"),
        **rec,
    )
    np.savez(empty, left_out=np.asarray(True), settings_hash=np.asarray("h2"))
    ok = read_records([f, empty], "recording", hashes=["h1", "h2"], cut=6.0)
    assert ok[0] is not None and ok[1] is None
    with pytest.raises(ValueError, match="does not belong"):
        read_records([f, empty], "recording", hashes=["h1", "old"])
    read_records([f, empty], "recording", strength="sd")
    with pytest.raises(ValueError, match="'sd', not 'calibrated'"):
        read_records([f, empty], "recording", strength="calibrated")
    with pytest.raises(ValueError, match="from strength 6"):
        read_records([f], "recording", hashes=["h1"], cut=4.0)


def test_records_and_plans_follow_their_localizations(
    tmp_path: Path,
    fake: None,  # noqa: F811
) -> None:
    """Each record carries its localization's settings hash and is redone when it does not match.

    A recording-scope plan records every path's localizations and is
    refused once another path is localized again.
    """
    from dataclasses import replace

    from giant_python.pipeline import silo, silo_collect, silo_solve
    from giant_python.pipeline.silo import maxima_record_path, record_hash
    from giant_python.pipeline.silo_session import SiloSession

    from .test_raster_silo_stages import EX, PARAMS, make_session

    s = SiloSession.open(make_session(tmp_path))
    p = replace(
        PARAMS,
        localization_censor="both",
        localization_censor_scope="recording",
    )
    silo.localize(s, p, EX)
    for d in range(s.n_paths):
        for t in range(s.n_trials):
            f = s.localize_file(d, t)
            with h5py.File(f, "r") as h5:
                h = h5.attrs["settings_hash"]
            assert record_hash(maxima_record_path(f)) == h
    assert silo.localize_jobs(s, p) == []
    stale = maxima_record_path(s.localize_file(0, 0))
    with np.load(stale) as z:
        kept = {k: z[k] for k in z.files}
    kept["settings_hash"] = np.asarray("another run")
    np.savez(stale, **kept)
    assert [j["unit"] for j in silo.localize_jobs(s, p)] == [(0, 0)]
    silo.localize(s, p, EX)
    assert silo.plan_one(s, p, 0).exists()
    silo.check_plan_localizations(s, 0)
    # collect records the plan each path came from
    silo.plan(s, p, EX)
    silo.prepare(s, p, EX)
    for job in silo_solve.dispatch(s, p, 1, EX):
        silo_solve.solve_job(job, execution=EX)
    silo_collect.collect(s, p, EX)
    with h5py.File(s.out_dir / "experiment_summary.h5", "r") as h:
        for d in range(s.n_paths):
            with h5py.File(s.plan_file(d), "r") as pf:
                plan_hash = pf.attrs["settings_hash"]
            assert h[f"Path{d + 1}"].attrs["plan_hash"] == plan_hash
    with h5py.File(s.localize_file(1, 0), "a") as h:
        h.attrs["settings_hash"] = "localized again"
    with pytest.raises(ValueError, match="path 2, trial 1"):
        silo.check_plan_localizations(s, 0)


def test_model_calibrated_plan_follows_the_model_inputs(
    tmp_path: Path,
    fake: None,  # noqa: F811
) -> None:
    """With the model calibration the plan's thresholds follow tau_s and the surround.

    A staged plan with other values of these (localizations not redone) is
    a new plan, not the old one reused, and its thresholds are the model's
    for the values given.
    """
    from dataclasses import replace

    from giant_python.pipeline import silo
    from giant_python.pipeline.silo_session import SiloSession

    from .test_raster_silo_stages import EX, PARAMS, make_session

    def read(f: Path) -> tuple[str, np.ndarray]:
        """Return a stage file's settings hash and its censor thresholds.

        Returns
        -------
        tuple of (str, ndarray)
            The hash and the thresholds.
        """
        with h5py.File(f, "r") as h:
            return h.attrs["settings_hash"], h["censor/thresholds/thr"][()]

    s = SiloSession.open(make_session(tmp_path))
    p = replace(
        PARAMS,
        localization_censor="both",
        localization_censor_scope="recording",
        localization_censor_calibration="model",
    )
    silo.localize(s, p, EX)
    h0, thr0 = read(silo.plan_one(s, p, 0))
    for name, new in (
        ("tau_s", 2 * p.tau_s),
        ("localization_surround", not p.localization_surround),
    ):
        q = replace(p, **{name: new})
        assert q.stage_settings("plan") != p.stage_settings("plan")
        h1, thr1 = read(silo.plan_one(s, q, 0))
        assert h1 != h0 and not np.array_equal(thr1, thr0)
        assert read(silo.plan_one(s, p, 0))[0] == h0
    # the other calibrations do not take them into the plan's settings
    for cal in ("self", "model"):
        r = replace(p, localization_censor_calibration=cal)
        r2 = replace(r, tau_s=2 * p.tau_s)
        same = r.stage_settings("plan") == r2.stage_settings("plan")
        assert same == (cal == "self")
    narrow = replace(p, localization_censor="narrow")
    assert narrow.stage_settings("plan") == replace(narrow, tau_s=2 * p.tau_s).stage_settings(
        "plan"
    )
