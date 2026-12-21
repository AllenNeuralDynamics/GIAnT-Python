"""Tests of the localization's shape censor (prototype)."""

from pathlib import Path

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


def _gauss(P: int, r: float, c: float, s: float) -> np.ndarray:
    """Make a Gaussian of SD ``s`` at ``(r, c)`` on a ``P`` x ``P`` grid.

    Returns
    -------
    np.ndarray
        The ``(P, P)`` image (unnormalized, 1 at ``(r, c)``).
    """
    rr, cc = np.mgrid[:P, :P]
    return np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * s * s))


def test_point_event_statistics() -> None:
    """A noiseless point event: width about sigma, sharpness about 0.34.

    Its decay ratio is that of the sensor's exponential.
    """
    P, s, tau = 11, 1.33, 1.92
    img = _gauss(P, 5, 5, s)
    stack = np.stack([img * np.exp(-k / tau) for k in range(5)])[None]
    st = event_statistics(stack.astype(np.float32), s)
    assert st["m_major"][0] == pytest.approx(s, abs=0.15)
    assert st["m_minor"][0] == pytest.approx(s, abs=0.15)
    assert st["sharp"][0] == pytest.approx(0.34, abs=0.03)
    expect = (np.exp(-3 / tau) + np.exp(-4 / tau)) / (1 + np.exp(-1 / tau))
    assert st["decay"][0] == pytest.approx(expect, rel=1e-3)
    assert st["amp"][0] == pytest.approx(np.mean([1, np.exp(-1 / tau)]), rel=1e-3)


def test_decay_needs_all_four_frames() -> None:
    """The decay ratio is measured on the pixels imaged in frames 0, 1, 3 and 4.

    With frame 3 (or 1) missing it would come from the others and read
    faster than it is, and with frame 4 missing slower, so then it is not
    measured (NaN); a pixel never imaged beside the centre only leaves the
    ratio's pixels.
    """
    P, s, tau = 11, 1.33, 1.92
    img = _gauss(P, 5, 5, s)
    full = np.stack([img * np.exp(-k / tau) for k in range(5)])
    stack = np.repeat(full[None], 5, axis=0).astype(np.float32)
    stack[1, 3] = np.nan  # frame 3 discarded
    stack[2, 1, 5, 5] = np.nan  # the centre pixel of frame 1 not imaged
    stack[3, 4] = np.nan  # the trial ends after frame 3
    stack[4, :, 4, 4] = np.nan  # a corner pixel never imaged (rim)
    st = event_statistics(stack, s)
    expect = (np.exp(-3 / tau) + np.exp(-4 / tau)) / (1 + np.exp(-1 / tau))
    assert st["decay"][0] == pytest.approx(expect, rel=1e-3)
    assert np.isnan(st["decay"][1:4]).all()
    assert st["decay"][4] == pytest.approx(expect, rel=1e-3)
    assert np.isfinite(st["m_major"]).all()


def test_spike_is_sharp_and_two_sources_are_wide() -> None:
    """One bright pixel is far sharper than a point event.

    Two point events 3 px apart have a larger major-axis moment than one.
    """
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


def test_censor_off_and_record_leave_the_score_unchanged() -> None:
    """With the option off the score is the default code path.

    The record mode adds statistics and leaves the activity image bit for
    bit.
    """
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


def test_params_reject_censor_with_soft_threshold() -> None:
    """The censor needs the squared-maxima score and a known rule."""
    with pytest.raises(ValueError):
        RasterLocalizationParams(censor="narrow", score="soft_threshold")
    with pytest.raises(ValueError):
        RasterLocalizationParams(censor="bad")


def test_silo_params_censor_off_keeps_the_stage_settings() -> None:
    """Off (the median baseline's default), the censor's fields stay out of the localize stage.

    So stage files made before them stay current; on (the network baseline's default, for the
    precision map), they enter.
    """
    from giant_python.models.params import SiloParams

    off = SiloParams().stage_settings("localize")
    assert not any(k.startswith("localization_censor") for k in off)
    net = SiloParams(baseline_source="network")
    assert (
        net.localization_censor,
        net.localization_censor_scope,
        net.localization_censor_elongation,
    ) == ("both", "recording", True)
    on = net.stage_settings("localize")
    assert on["localization_censor"] == "both"
    assert on["localization_censor_scope"] == "recording"


def test_silo_params_reject_bad_censor_settings() -> None:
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
        # text from --set that is not JSON: never read as true
        dict(localization_censor="both", localization_censor_elongation="False"),
        dict(localization_censor="both", localization_censor_pattern="false"),
        dict(localization_censor_scope="session"),
    ):
        with pytest.raises(ValueError):
            SiloParams(baseline_source="network", **bad)


def test_params_reject_non_finite_censor_thresholds() -> None:
    """A NaN decay threshold, which would censor every sharp maximum, is refused.

    Settings that would censor most maxima are refused too.
    """
    for bad in (
        dict(censor_decay=float("nan")),
        dict(censor_decay=1.5),
        dict(censor_level=0.9),
        dict(censor_u=0.0),
        dict(censor_wide_u=-1.0),
        dict(censor_sharp=-0.1),
    ):
        with pytest.raises(ValueError):
            RasterLocalizationParams(censor="both", **bad)


def test_threshold_file_contents_enter_the_stage_settings(tmp_path: Path) -> None:
    """With file thresholds, editing the file changes the localize stage's settings.

    So its outputs are redone.
    """
    from giant_python.models.params import SiloParams

    f = tmp_path / "thr.json"
    f.write_text('{"u_edges": [4, 1e9], "m_major": [1.5]}')
    p = SiloParams(
        baseline_source="network",
        peak_method="getactimpeaks",
        localization_censor="wide",
        localization_censor_scope="trial",
        localization_censor_calibration="file",
        localization_censor_thresholds=str(f),
    )
    first = p.stage_settings("localize")
    assert "localization_censor_thresholds_sha256" in first
    f.write_text('{"u_edges": [4, 1e9], "m_major": [1.6]}')
    assert p.stage_settings("localize") != first


def test_maxima_record_written_whole_and_removed_when_absent(tmp_path: Path) -> None:
    """The record replaces any earlier one in one step and is removed when a localization has none.

    So it never describes another run.
    """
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
    # a trial left out of localization gets an empty record (kept as done)
    write_maxima_record(loc, {"left_out": True, "counts": {}})
    assert bool(np.load(rec)["left_out"])


def _events_movie(
    rng: np.random.Generator, T: int = 80, R: int = 30, C: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Make z-scored noise (SD 1) with a point event, a spike and two sources.

    The point event is at (8, 12), the one-pixel, one-frame spike at
    (8, 40) and the two sources 3.5 px apart are active at the same frame
    around (21, 20).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The movie, ``(frames, pixels)``, and the ``(R, C)`` mask of valid
        pixels (all pixels valid).
    """
    tau = 0.024 * 80
    rr, cc = np.mgrid[:R, :C]

    def g(r: float, c: float) -> np.ndarray:
        """Make a Gaussian of 1.33 px at (r, c) on the R x C frame.

        Returns
        -------
        np.ndarray
            The ``(R, C)`` image.
        """
        return np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 1.33**2))

    y = rng.standard_normal((T, R, C)).astype(np.float32)
    decay = np.exp(-np.arange(T - 20) / tau)
    y[20:] += 40 * decay[:, None, None] * g(8, 12)[None]
    y[30, 8, 40] += 200.0
    two = g(21, 18.25) + g(21, 21.75)
    y[50:] += 40 * decay[: T - 50, None, None] * two[None]
    return y.reshape(T, -1), np.ones((R, C), bool)


def _censored(
    rule: str, tmp_path: Path, y: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict, RasterLocalizationParams]:
    """Score the movie without and with the censor (file thresholds 1.6 px).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict, RasterLocalizationParams]
        The score without and with the censor, the censor's state and the
        parameters of the censored score.
    """
    from giant_python.extraction.raster.localization import (
        activity_score_tiled,
    )

    f = tmp_path / "thr.json"
    f.write_text('{"u_edges": [4, 1e9], "m_major": [1.6]}')
    base = dict(surround=False, censor_calibration="file")
    p0 = RasterLocalizationParams(surround=False)
    p1 = RasterLocalizationParams(**base, censor=rule, censor_thresholds=str(f))
    nan_v = np.zeros(y.shape, bool)
    sk0 = activity_score_tiled(y.copy(), nan_v, valid, p0)
    state = {"role": "data"}
    sk1 = activity_score_tiled(y.copy(), nan_v, valid, p1, censor=state, scale=np.ones_like(y))
    return sk0, sk1, state, p1


def _code_at(state: dict, r: float, c: float) -> int:
    """Return the rule code of the strongest recorded maximum within 2 px.

    Returns
    -------
    int
        The code: 0 kept, 1 narrow rule, 2 wide rule.
    """
    near = np.hypot(state["row"] - r, state["col"] - c) <= 2
    i = np.flatnonzero(near)[np.argmax(state["u"][near])]
    return int(state["censored"][i])


@pytest.mark.parametrize("rule", ["narrow", "wide", "both"])
def test_censored_maxima_lose_exactly_their_squared_values(rule: str, tmp_path: Path) -> None:
    """Each rule leaves out its maxima and nothing else.

    The score drops by the squared values of the censored maxima at their
    pixels, every other pixel keeps its value bit for bit; the spike falls
    to the narrow rule, the two sources' joint event to the wide rule, the
    point event to neither.
    """
    y, valid = _events_movie(np.random.default_rng(5))
    sk0, sk1, st, p = _censored(rule, tmp_path, y, valid)
    n_obs = 300.0 + (y.shape[0] - 1 - np.ceil(1.5 * p.tau_frames))
    gone = st["censored"] > 0
    lost = np.zeros(valid.shape)
    np.add.at(
        lost,
        (st["row"][gone], st["col"][gone]),
        st["value"][gone].astype(np.float64) ** 2,
    )
    assert gone.any()
    np.testing.assert_allclose((sk0 - sk1) * n_obs, lost, atol=1e-6)
    untouched = lost == 0
    assert np.array_equal(sk0[untouched], sk1[untouched])
    assert np.all(st["u"] >= min(p.censor_u, p.censor_wide_u) - 1e-9)
    assert _code_at(st, 8, 12) == 0
    assert _code_at(st, 8, 40) == (1 if rule in ("narrow", "both") else 0)
    assert _code_at(st, 21, 20) == (2 if rule in ("wide", "both") else 0)


def test_null_pass_reuses_the_trials_scale_and_thresholds(tmp_path: Path) -> None:
    """The null's censor state carries the trial's scale and thresholds.

    A null pass over the same movie leaves out the same maxima, and counts
    its draws.
    """
    from giant_python.extraction.raster.censor import null_state
    from giant_python.extraction.raster.localization import (
        activity_score_tiled,
    )

    y, valid = _events_movie(np.random.default_rng(6))
    _, sk1, st, p = _censored("both", tmp_path, y, valid)
    ns = null_state(st)
    assert ns["sd_u"] == st["sd_u"]
    assert np.array_equal(ns["thresholds"], st["thresholds"])
    skn = activity_score_tiled(
        y.copy(),
        np.zeros(y.shape, bool),
        valid,
        p,
        censor=ns,
        scale=np.ones_like(y),
    )
    assert np.array_equal(skn, sk1)
    assert ns["counts"]["draws"] == 1


def test_censor_null_switch(tmp_path: Path) -> None:
    """With the bootstrap null, censor_null=True gives the null the rule (its counts recorded).

    False leaves the null uncensored. The data's own record is the same.
    """
    rng = np.random.default_rng(7)
    T, R, C = 400, 24, 30
    base = np.full((T, R, C), 50.0, np.float32)
    movie = rng.poisson(base).astype(np.float32)
    movie[200, 12, 15] += 400.0
    out = {}
    for flag in (True, False):
        p = RasterLocalizationParams(
            surround=False,
            null="bootstrap",
            censor="narrow",
            censor_null=flag,
        )
        out[flag] = localize_sources(movie, None, p, base.copy(), find_peaks=False).info["censor"]
    assert out[True]["null"]["draws"] == 1
    assert "null" not in out[False]
    assert np.array_equal(out[True]["censored"], out[False]["censored"])


def test_threshold_files_are_checked(tmp_path: Path) -> None:
    """Unsorted edges, NaN or negative thresholds are refused."""
    from giant_python.extraction.raster.censor import file_thresholds

    for body in (
        '{"u_edges": [8, 4, 1e9], "m_major": [1.5, 1.4]}',
        '{"u_edges": [4, 1e9], "m_major": [NaN]}',
        '{"u_edges": [4, 1e9], "m_major": [-1]}',
        '{"u_edges": [4, 1e9], "m_major": [0]}',
        '{"u_edges": [4, 8, 1e9], "m_major": [1.5]}',
    ):
        f = tmp_path / "t.json"
        f.write_text(body)
        with pytest.raises(ValueError):
            file_thresholds(str(f), None)
    f.write_text('{"u_edges": [4, 8, 1e9], "m_major": [1.6, 1.5]}')
    e, t = file_thresholds(str(f), None)
    assert e.size == 3 and t.size == 2


def test_self_thresholds_per_bin() -> None:
    """Median plus z(1 - level) robust SDs per strength bin.

    A bin with too few maxima takes the nearest bin's threshold; none: inf.
    """
    from scipy.stats import norm

    from giant_python.extraction.raster.censor import (
        robust_sd,
        self_thresholds,
    )

    p = RasterLocalizationParams(censor="wide", censor_level=0.1)
    edges = np.array([4.0, 8.0, 14.0, np.inf])
    rng = np.random.default_rng(3)
    u = np.r_[np.full(200, 10.0), np.full(10, 20.0)]
    m = np.r_[rng.normal(1.4, 0.05, 200), rng.normal(1.3, 0.05, 10)]
    thr, n = self_thresholds(u, m, p, edges)
    want = np.median(m[:200]) + norm.ppf(0.9) * robust_sd(m[:200])
    assert n.tolist() == [0, 200, 10]
    assert thr == pytest.approx([want, want, want])
    thr, _ = self_thresholds(u[200:], m[200:], p, edges)
    assert np.all(np.isinf(thr))


def test_self_calibration_censors_joint_events_among_point_events() -> None:
    """With the default calibration, joint events among point events are censored.

    The default calibration takes the trial's own strong maxima. A trial of
    many point events and a few events of two sources 3.5 px apart loses
    the joint events' maxima and keeps most point events.
    """
    from giant_python.extraction.raster.localization import (
        activity_score_tiled,
    )

    rng = np.random.default_rng(9)
    T, R, C, tau = 600, 60, 120, 0.024 * 80
    rr, cc = np.mgrid[:R, :C]
    y = rng.standard_normal((T, R, C)).astype(np.float32)
    decay = np.exp(-np.arange(12) / tau)
    sites = [(r, c) for r in range(8, R - 8, 11) for c in range(8, C - 8, 11)]
    points, joints = [], []
    for k, t0 in enumerate(range(10, T - 20, 4)):
        r, c = sites[k % len(sites)]
        r = r + rng.uniform(-0.5, 0.5)
        c = c + rng.uniform(-0.5, 0.5)
        if k % 25 == 12:  # a joint event of two sources 3.5 px apart
            img = np.exp(-((rr - r) ** 2 + (cc - c + 1.75) ** 2) / (2 * 1.33**2)) + np.exp(
                -((rr - r) ** 2 + (cc - c - 1.75) ** 2) / (2 * 1.33**2)
            )
            joints.append((t0, r, c))
        else:
            img = np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 1.33**2))
            points.append((t0, r, c))
        amp = rng.uniform(25, 60)
        y[t0 : t0 + 12] += amp * decay[:, None, None] * img[None]
    p = RasterLocalizationParams(surround=False, censor="wide")
    state = {"role": "data"}
    yv = y.reshape(T, -1)
    activity_score_tiled(
        yv.copy(),
        np.zeros(yv.shape, bool),
        np.ones((R, C), bool),
        p,
        censor=state,
        scale=np.ones_like(yv),
    )
    assert np.all(np.isfinite(state["thresholds"]))

    def code(t0: int, r: float, c: float) -> int:
        """Rule code of the strongest maximum of an event.

        Returns
        -------
        int
            The code, or -1 if no maximum is near the event.
        """
        near = (np.abs(state["frame"] - t0) <= 1) & (
            np.hypot(state["row"] - r, state["col"] - c) <= 2.5
        )
        if not near.any():
            return -1
        i = np.flatnonzero(near)[np.argmax(state["u"][near])]
        return int(state["censored"][i])

    jc = [code(*e) for e in joints]
    pc = [code(*e) for e in points]
    assert len(joints) >= 5 and all(c == 2 for c in jc)
    assert np.mean([c == 2 for c in pc if c >= 0]) < 0.2


def test_self_thresholds_without_mad_use_the_sd() -> None:
    """Moments with no MAD (most equal) take their SD as the spread.

    Not the strength scale's fallback of 1 px, which would switch the rule
    off in that bin.
    """
    from giant_python.extraction.raster.censor import self_thresholds

    p = RasterLocalizationParams(censor="wide", censor_level=0.1)
    m = np.r_[np.full(40, 1.4), np.full(10, 1.6)]
    thr, _ = self_thresholds(np.full(50, 10.0), m, p, np.array([4.0, np.inf]))
    assert 1.4 < thr[0] < 1.4 + 1.3 * np.std(m)


def test_null_draws_reuse_one_buffer(tmp_path: Path) -> None:
    """The null's passes copy the movie into one buffer kept in its censor state.

    There is no new copy per draw.
    """
    from giant_python.extraction.raster.censor import null_state
    from giant_python.extraction.raster.localization import (
        activity_score_tiled,
    )

    y, valid = _events_movie(np.random.default_rng(8))
    _, _, st, p = _censored("both", tmp_path, y, valid)
    ns = null_state(st)
    nan_v = np.zeros(y.shape, bool)
    for k in range(2):
        activity_score_tiled(y.copy(), nan_v, valid, p, censor=ns, scale=np.ones_like(y))
        if k == 0:
            first = ns["_buffer"]
    assert ns["_buffer"] is first
    assert ns["counts"]["draws"] == 2


def test_scale_must_match_the_movie(tmp_path: Path) -> None:
    """A scale with other frames or pixels than the movie is refused.

    Larger ones would index without an error and give wrong statistics.
    """
    from giant_python.extraction.raster.localization import (
        activity_score_tiled,
    )

    y, valid = _events_movie(np.random.default_rng(9))
    p = RasterLocalizationParams(surround=False, censor="both")
    nan_v = np.zeros(y.shape, bool)
    for bad in (
        np.ones((y.shape[0] + 1, y.shape[1])),
        np.ones((y.shape[0], y.shape[1] + 3)),
    ):
        with pytest.raises(ValueError, match="scale has shape"):
            activity_score_tiled(y.copy(), nan_v, valid, p, censor={"role": "data"}, scale=bad)


def test_only_the_data_pass_pools_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The data pass pools filtered-movie samples for its robust SD.

    The null's passes take the data's and pool nothing.
    """
    from giant_python.extraction.raster import censor as censor_mod
    from giant_python.extraction.raster.censor import null_state
    from giant_python.extraction.raster.localization import (
        activity_score_tiled,
    )

    y, valid = _events_movie(np.random.default_rng(10))
    _, sk1, st, p = _censored("both", tmp_path, y, valid)
    seen = []
    real = censor_mod.apply_censor

    def spy(sk: np.ndarray, found: list, pool: list[np.ndarray], *args: object) -> np.ndarray:
        """Record the pool size of each call and apply the real censor.

        Returns
        -------
        ndarray
            The real censor's result.
        """
        seen.append(len(pool))
        return real(sk, found, pool, *args)

    monkeypatch.setattr(censor_mod, "apply_censor", spy)
    ns = null_state(st)
    skn = activity_score_tiled(
        y.copy(),
        np.zeros(y.shape, bool),
        valid,
        p,
        censor=ns,
        scale=np.ones_like(y),
    )
    assert seen == [0]
    assert np.array_equal(skn, sk1)
    assert ns["sd_u"] == st["sd_u"]
    activity_score_tiled(
        y.copy(),
        np.zeros(y.shape, bool),
        valid,
        p,
        censor={"role": "data"},
        scale=np.ones_like(y),
    )
    assert seen[1] > 0


def test_robust_sd_survives_frames_discarded_in_step_with_sampling(
    tmp_path: Path,
) -> None:
    """The robust SD survives the discarding of the frames it is sampled from.

    Every 11th frame from frame 1 discarded (the frames the robust SD
    is sampled from): the SD comes from the frames with data instead, near
    the SD with nothing discarded, not the fallback of 1; with the sampled
    frames observed the regular frames are kept.
    """
    from giant_python.extraction.raster.localization import (
        POOL_STEP,
        _pool_frames,
        activity_score_tiled,
    )

    y, valid = _events_movie(np.random.default_rng(11))
    p = RasterLocalizationParams(surround=False, censor="both")
    nan_v = np.zeros(y.shape, bool)
    last = y.shape[0] - 10
    assert _pool_frames(nan_v, last) == slice(1, last, POOL_STEP)
    st0 = {"role": "data"}
    activity_score_tiled(y.copy(), nan_v, valid, p, censor=st0, scale=np.ones_like(y))
    gone = nan_v.copy()
    gone[1::POOL_STEP] = True
    y2 = y.copy()
    y2[gone] = np.nan
    frames = _pool_frames(gone, last)
    assert not isinstance(frames, slice) and not gone[frames].all(1).any()
    st1 = {"role": "data"}
    activity_score_tiled(y2, gone, valid, p, censor=st1, scale=np.ones_like(y))
    assert st1["sd_u"] != 1.0
    assert st1["sd_u"] == pytest.approx(st0["sd_u"], rel=0.2)


def test_no_observed_samples_warn() -> None:
    """No observed value to set the robust SD from: a warning, and the strengths in units of 1."""
    from giant_python.extraction.raster.censor import apply_censor

    st = {"role": "data"}
    p = RasterLocalizationParams(censor="both")
    found = [(np.array([3]), np.array([4]), np.array([5]), np.array([2.0]))]
    y = np.zeros((10, 4))
    with pytest.warns(UserWarning, match="no observed values"):
        apply_censor(
            np.zeros((8, 8)),
            found,
            [np.zeros(0)],
            y,
            np.ones_like(y),
            np.zeros(y.shape, bool),
            np.ones((2, 2), bool),
            p,
            st,
        )
    assert st["sd_u"] == 1.0


def test_narrow_rule_needs_a_measured_decay() -> None:
    """A sharp maximum is fast only if its decay ratio is measured below the threshold.

    With a missing ratio (trial end, frames without data) it is not.
    """
    from giant_python.extraction.raster.censor import narrow_flags

    p = RasterLocalizationParams(censor="narrow")
    st = dict(
        sharp=np.array([2.0, 2.0, 2.0, 0.3]),
        decay=np.array([0.1, np.nan, 0.5, 0.1]),
    )
    got = narrow_flags(np.full(4, 10.0), st, p)
    assert got.tolist() == [True, False, False, False]


def test_elongation_is_judged_with_a_files_own_bins(tmp_path: Path) -> None:
    """A thresholds file with other strength bins keeps the elongation condition.

    It is calibrated on the file's bins from the trial's maxima.
    """
    from giant_python.extraction.raster.censor import _wide_thresholds

    f = tmp_path / "t.json"
    f.write_text('{"u_edges": [4, 1e9], "m_major": [1.5]}')
    p = RasterLocalizationParams(
        censor="wide",
        censor_calibration="file",
        censor_thresholds=str(f),
        censor_elongation=True,
    )
    rng = np.random.default_rng(3)
    n = 200
    us = rng.uniform(8, 30, n)
    m_major = rng.normal(1.40, 0.04, n)
    stats = {"m_major": m_major, "m_minor": m_major - 0.02}
    edges, thr, _, thr_e = _wide_thresholds(us, stats, np.zeros(n, bool), p, {}, True)
    assert edges.tolist() == [4.0, 1e9] and thr.tolist() == [1.5]
    assert thr_e is not None and thr_e.size == 1
    assert 0.0 < thr_e[0] < 0.1
