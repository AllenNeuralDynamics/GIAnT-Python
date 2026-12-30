"""Motion discards by the loss of in-focus structure (extraction.raster.discards)."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster import discards
from giant_python.extraction.raster.discards import FocusRule, focus_discards
from giant_python.extraction.raster.trial import discard_frames
from giant_python.io.hdf5 import write_matlab_value
from giant_python.models.params import SiloParams
from giant_python.registration import focus

HZ = 80.0


def _noise(rng: np.random.Generator, n: int = 2000, sd: float = 0.01) -> np.ndarray:
    """Return two channels of noisy loss on a slow trend.

    Returns
    -------
    np.ndarray
        (n, 2) loss.
    """
    trend = 0.05 * np.sin(np.arange(n) / 300.0)[:, None]
    return trend + rng.normal(0, sd, (n, 2))


def test_a_focal_shift_is_discarded_with_its_shoulders() -> None:
    """Frames that lost 15% are discarded, with neighbours above half the threshold.

    Gaps of a frame are closed; a quiet trial loses nothing.
    """
    rng = np.random.default_rng(0)
    loss = _noise(rng)
    assert not focus_discards([loss], HZ)[0].any()
    loss[1000:1004] += 0.15
    loss[1004] += 0.07  # shoulder: above half the threshold
    loss[1010] += 0.15
    loss[1012] += 0.15  # one frame between: closed
    d = focus_discards([loss], HZ)[0]
    assert d[1000:1005].all() and d[1010:1013].all()
    assert not d[:995].any() and not d[1020:].any()


def test_a_loss_within_the_noise_is_not_discarded() -> None:
    """A 15% loss in a trial whose noise SD is 10% does not reach 4 SDs."""
    rng = np.random.default_rng(1)
    loss = _noise(rng, sd=0.1)
    loss[1000:1004] += 0.15
    assert not focus_discards([loss], HZ)[0][1000:1004].any()
    # and the threshold on the size holds however quiet the trial
    quiet = _noise(rng, sd=0.001)
    quiet[1000:1004] += 0.08
    assert not focus_discards([quiet], HZ)[0].any()


def test_paths_are_pooled_over_their_common_frames() -> None:
    """A loss on both paths is discarded on both; on one path only, it is diluted.

    A path's frames beyond the shorter path are judged on its own; an
    absent path is skipped; initial seconds are discarded.
    """
    rng = np.random.default_rng(2)
    a, b = _noise(rng), _noise(rng, n=2100)
    a[500:504] += 0.15
    b[500:504] += 0.15
    a[1500:1504] += 0.15  # one path only: half the loss after pooling
    b[2050:2054] += 0.3  # beyond the shorter path
    da, db, none = focus_discards([a, b, None], HZ, discard_initial_s=0.5)
    assert none is None
    assert da[500:504].all() and db[500:504].all()
    assert not da[1500:1504].any()
    assert db[2050:2054].all() and db.size == 2100
    assert da[:40].all() and not da[40:490].any()


def test_thresholds_follow_the_rule() -> None:
    """A lower loss threshold discards a smaller loss."""
    rng = np.random.default_rng(3)
    loss = _noise(rng, sd=0.005)
    loss[800:804] += 0.07
    assert not focus_discards([loss], HZ)[0].any()
    assert focus_discards([loss], HZ, FocusRule(0.05, 4.0))[0][800:804].all()


def test_running_median_ignores_nan_and_matches_the_truncated_one() -> None:
    """Without NaN the median is medfilt1's truncated one; NaN samples are left out."""
    from giant_python.extraction.raster.trial import _medfilt1_truncate

    rng = np.random.default_rng(4)
    x = rng.normal(size=500)
    for n in (5, 6, 320, 321, 700):
        np.testing.assert_allclose(
            discards.nan_medfilt_truncate(x, n), _medfilt1_truncate(x, n), rtol=0, atol=0
        )
    y = x.copy()
    y[100] = np.nan
    got = discards.nan_medfilt_truncate(y, 5)
    np.testing.assert_allclose(got[100], np.median(x[[98, 99, 101, 102]]))
    assert np.isnan(discards.nan_medfilt_truncate(np.full(4, np.nan), 3)).all()


def _alignment(path: Path, n: int, loss: np.ndarray | None, rne: np.ndarray) -> None:
    """Write an alignment file with (optionally) saved statistics."""
    with h5py.File(path, "w") as f:
        fields = {
            "alignHz": HZ,
            "numChannels": 2.0,
            "DSframes": np.arange(n, dtype=np.float64),
            "motionDSr": np.zeros(n),
            "motionDSc": np.zeros(n),
            "recNegErr": rne,
        }
        if loss is not None:
            fields.update(focus.focus_fields(np.ones_like(loss), loss))
        for key, value in fields.items():
            write_matlab_value(f, key, value)
        if loss is not None:
            focus.mark_version(f)


def test_trial_paths_and_the_dispatch(tmp_path: Path) -> None:
    """A trial-path's discards pool its trial's paths; recNegErr's rule stays MATLAB's.

    E1T5DMD<n> are one trial (E1T50DMD1 is another); numbers sort as numbers.
    """
    rng = np.random.default_rng(5)
    n = 1500
    rne = 0.1 + 0.001 * rng.normal(size=n)
    rne[700:703] = 0.5
    losses = {}
    for stem in ("E1T5DMD1", "E1T5DMD2", "E1T5DMD10", "E1T50DMD1"):
        loss = _noise(rng, n=n)
        loss[300:304] += 0.2 if stem.startswith("E1T5D") else 0.0
        losses[stem] = loss
        _alignment(tmp_path / f"{stem}_ALIGNMENTDATA.h5", n, loss, rne)
    stems, me = discards.trial_paths(tmp_path, "E1T5DMD2")
    assert stems == ["E1T5DMD1", "E1T5DMD2", "E1T5DMD10"] and me == 1
    assert discards.trial_paths(tmp_path, "trial3") == (["trial3"], 0)
    d = discards.motion_discards(tmp_path, "E1T5DMD2", n, HZ, rne, focus=FocusRule())
    trio = [losses[s].astype(np.float32).astype(np.float64) for s in stems]
    np.testing.assert_array_equal(d, focus_discards(trio, HZ)[1])
    assert d[300:304].all() and not d[700:703].any()
    old = discards.motion_discards(tmp_path, "E1T5DMD2", n, HZ, rne, 2.0, 0.0, None)
    np.testing.assert_array_equal(old, discard_frames(rne, HZ, 2.0, 0.0))
    assert old[700:703].all()
    # a longer request is padded with kept frames
    assert discards.trial_focus_discards(tmp_path, "E1T5DMD2", n + 10, FocusRule()).size == n + 10
    with pytest.raises(FileNotFoundError):
        discards.trial_focus_discards(tmp_path, "E1T6DMD1", n)


def test_silo_settings_select_the_rule() -> None:
    """The focal-shift rule is the default; recNegErr's keeps the hashes of earlier outputs.

    The rule is recorded in the run's params only when it is not MATLAB's.
    """
    p = SiloParams()
    assert p.focus_rule() == FocusRule(0.1, 4.0)
    old = SiloParams(motion_discards="recnegerr")
    assert old.focus_rule() is None
    assert "motion_discards" not in old.stage_settings("localize")
    assert p.stage_settings("localize")["motion_discards"] == "focus"
    assert (
        SiloParams(focus_loss_thresh=0.05).stage_settings("localize")["focus_loss_thresh"] == 0.05
    )
    assert "focus_loss_thresh" not in SiloParams(
        motion_discards="recnegerr", focus_loss_thresh=0.05
    ).stage_settings("localize")
    m, m_old = p.to_matlab(2, HZ), old.to_matlab(2, HZ)
    assert (m["motionDiscards"], m["focusLossThresh"], m["focusZThresh"]) == ("focus", 0.1, 4.0)
    assert not any(k in m_old for k in ("motionDiscards", "focusLossThresh", "focusZThresh"))
    with pytest.raises(ValueError):
        SiloParams(motion_discards="both")
    with pytest.raises(ValueError):
        SiloParams(focus_loss_thresh=0.0)


def test_recorded_rule_of_a_run() -> None:
    """A run that recorded no rule used recNegErr's (MATLAB's, and runs before December 2026)."""
    rec = {"motionDiscards": "focus", "focusLossThresh": 0.05, "focusZThresh": 5.0}
    s = discards.recorded_settings(lambda k, d=None: rec.get(k, d))
    assert discards.settings_rule(s) == FocusRule(0.05, 5.0)
    s = discards.recorded_settings(lambda k, d=None: d)
    assert s["motion_discards"] == "recnegerr" and discards.settings_rule(s) is None


def test_spots_read_the_runs_rule(tmp_path: Path) -> None:
    """Silo-spots repeats the run's discards: recNegErr's for a summary that names none."""
    from giant_python.pipeline.silo_spots import _recorded_run

    summary = tmp_path / "experiment_summary.h5"
    with h5py.File(summary, "w") as f:
        f["params/activityChannel"] = np.array([[1.0]])
    got, _ = _recorded_run(summary, SiloParams())
    assert got.motion_discards == "recnegerr"
    with h5py.File(summary, "a") as f:
        f["params/motionDiscards"] = np.array([b"focus"])
        f["params/focusLossThresh"] = np.array([[0.05]])
    got, _ = _recorded_run(summary, SiloParams(motion_discards="recnegerr"))
    assert got.motion_discards == "focus" and got.focus_loss_thresh == 0.05


def test_silo_saves_missing_statistics_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with the focal-shift rule saves sidecars for its trial-paths and their trials' paths.

    Path 2 of trial 1, which path 1's discards pool, gets one too; the trial
    that is not kept does not. A folder that cannot be written is reported,
    not fatal; recNegErr's rule writes nothing.
    """
    from giant_python.pipeline.silo import ensure_focus_statistics

    rng = np.random.default_rng(6)
    movie = rng.poisson(5.0, (120, 2, 16, 12)).astype(np.float32)
    pages = movie.reshape(-1, 16, 12).transpose(0, 2, 1)
    for stem in ("E1T1DMD1", "E1T1DMD2", "E1T2DMD1", "E1T3DMD1"):
        with h5py.File(tmp_path / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", "w") as f:
            f["data"] = pages
        _alignment(tmp_path / f"{stem}_ALIGNMENTDATA.h5", 120, None, np.zeros(120))

    class _Session:
        """Three trials of path 1 (the third not kept); trial 1 also has a path 2."""

        moco_dir = tmp_path
        n_paths, n_trials = 1, 3
        keep = np.array([[True, True, False]])

        @staticmethod
        def movie(d: int, t: int) -> Path:
            """Return the trial-path's movie.

            Returns
            -------
            Path
                The registered movie.
            """
            return tmp_path / f"E1T{t + 1}DMD{d + 1}_REGISTERED_DOWNSAMPLED-80Hz.h5"

    assert ensure_focus_statistics(_Session(), SiloParams(motion_discards="recnegerr")) == {}
    assert not list(tmp_path.glob("*_FOCUS-*"))
    got = ensure_focus_statistics(_Session(), SiloParams())
    assert got["written"] == 3 and not got["failed"]
    assert sorted(p.name for p in tmp_path.glob("*_FOCUS-*")) == [
        "E1T1DMD1_FOCUS-80Hz.h5",
        "E1T1DMD2_FOCUS-80Hz.h5",
        "E1T2DMD1_FOCUS-80Hz.h5",
    ]

    def read_only(*args: object, **kwargs: object) -> None:
        """Fail as a read-only folder does.

        Raises
        ------
        PermissionError
            Always.
        """
        raise PermissionError("read-only")

    monkeypatch.setattr(focus, "write_sidecar", read_only)
    with pytest.warns(UserWarning, match="could not be saved"):
        got = ensure_focus_statistics(_Session(), SiloParams())
    assert set(got["failed"]) == {"E1T1DMD1", "E1T1DMD2", "E1T2DMD1"}


def test_a_series_without_noise_is_still_judged() -> None:
    """A loss series whose differences are mostly 0 keeps its focal shifts.

    Its noise estimate is 0, which counts as the floor rather than as no
    estimate.
    """
    loss = np.zeros((1000, 2))
    loss[400:404] = 0.2
    assert discards.robust_diff_sd(loss[:, 0]) == 0
    d = focus_discards([loss], HZ)[0]
    assert d[400:404].all() and d.sum() <= 8


class _Session:
    """Two paths of one trial in a motion-correction folder."""

    def __init__(self, moco: Path) -> None:
        """Hold the folder."""
        self.moco_dir = moco
        self.align_hz = HZ
        self.keep = np.ones((2, 1), bool)
        self.n_paths, self.n_trials = 2, 1

    def movie(self, d: int, t: int) -> Path:
        """Return the trial-path's movie.

        Returns
        -------
        Path
            The registered movie.
        """
        return self.moco_dir / f"E1T{t + 1}DMD{d + 1}_REGISTERED_DOWNSAMPLED-80Hz.h5"

    def alignment(self, d: int, t: int) -> Path:
        """Return the trial-path's alignment file.

        Returns
        -------
        Path
            The alignment file.
        """
        return self.moco_dir / f"E1T{t + 1}DMD{d + 1}_ALIGNMENTDATA.h5"

    def localize_file(self, d: int, t: int) -> Path:
        """Return the trial-path's localization file.

        Returns
        -------
        Path
            The localization file.
        """
        return self.moco_dir / f"loc_{d}_{t}.h5"


def test_a_localization_follows_the_other_paths_it_pools(tmp_path: Path) -> None:
    """With the focal-shift rule, the other path's files enter the localization's hash.

    Registering DMD2 again redoes DMD1's localization; with recNegErr's rule
    it does not (and that hash is the one made before).
    """
    import os

    from giant_python.pipeline.silo import _localize_hash

    session = _Session(tmp_path)
    for d in (0, 1):
        session.movie(d, 0).write_bytes(b"movie")
        _alignment(session.alignment(d, 0), 10, None, np.zeros(10))
    focus_p, old_p = SiloParams(), SiloParams(motion_discards="recnegerr")
    before = (
        _localize_hash(session, focus_p, 0, 0, None),
        _localize_hash(session, old_p, 0, 0, None),
    )
    other = session.alignment(1, 0)
    _alignment(other, 12, None, np.zeros(12))  # registered again
    os.utime(other, (1e9, 1e9))
    after = (
        _localize_hash(session, focus_p, 0, 0, None),
        _localize_hash(session, old_p, 0, 0, None),
    )
    assert before[0] != after[0]
    assert before[1] == after[1]


def test_stages_refuse_localizations_of_another_rule(tmp_path: Path) -> None:
    """Planning or collecting from localizations of another discard rule is refused.

    A file that recorded no rule was made with recNegErr's.
    """
    from giant_python.pipeline.silo import _check_localizations, _discard_record

    session = _Session(tmp_path)
    session.keep[1] = False
    f = session.localize_file(0, 0)
    with h5py.File(f, "w") as h:
        h.attrs["localization_baseline"] = "median"
        h.attrs["half_ims"] = 1  # as the patchwise alignment needs
    old = SiloParams(motion_discards="recnegerr")
    _check_localizations(session, old, 0)
    with pytest.raises(ValueError, match="motion_discards=recnegerr"):
        _check_localizations(session, SiloParams(), 0)
    with h5py.File(f, "a") as h:
        for k, v in _discard_record(SiloParams()).items():
            h.attrs[k] = v
    _check_localizations(session, SiloParams(), 0)
    with pytest.raises(ValueError, match="discarded frames by"):
        _check_localizations(session, SiloParams(focus_loss_thresh=0.05), 0)


def test_localize_passes_every_unit_to_each_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Units given as an iterator reach the statistics' pass and the localization alike."""
    from giant_python.pipeline import silo

    seen = {}
    monkeypatch.setattr(
        silo, "ensure_focus_statistics", lambda s, p, w, u: seen.setdefault("focus", list(u))
    )
    monkeypatch.setattr(
        silo, "localize_jobs", lambda s, p, u, *a: seen.setdefault("localize", list(u)) and []
    )
    monkeypatch.setattr(silo, "peaks_jobs", lambda *a: [])
    silo.localize(object(), SiloParams(), units=iter([(0, 0), (1, 0)]))
    assert seen["focus"] == seen["localize"] == [(0, 0), (1, 0)]


def test_shared_frames_are_judged_by_the_shared_noise() -> None:
    """A shared loss is discarded on both paths though the longer path's own frames are noisy."""
    rng = np.random.default_rng(7)
    short, long = _noise(rng, n=1000), _noise(rng, n=3000)
    long[1000:] += rng.normal(0, 0.2, (2000, 2))  # a noisy tail of its own
    short[500:504] += 0.2
    long[500:504] += 0.2
    ds, dl = focus_discards([short, long], HZ)
    assert ds[500:504].all() and dl[500:504].all()
    np.testing.assert_array_equal(ds, dl[:1000])


def test_a_localization_follows_the_frames_of_its_events_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Records made before the image followed the sensor's decay (two frames) stay where it is two.

    The frames follow the decay at the movie's own rate, not at 80 Hz.
    """
    from giant_python.pipeline import silo

    monkeypatch.setattr(silo, "_hash", lambda record: record)
    session = _Session(tmp_path)
    for d in (0, 1):
        session.movie(d, 0).write_bytes(b"movie")
        _alignment(session.alignment(d, 0), 10, None, np.zeros(10))

    def frames(hz: float, tau_s: float, strength: str = "calibrated") -> int | None:
        """Return the frames that the localization's hash holds.

        Returns
        -------
        int or None
            The number; None if it holds none.
        """
        session.align_hz = hz
        p = SiloParams(
            motion_discards="recnegerr",
            localization_censor="narrow",
            localization_censor_strength=strength,
            tau_s=tau_s,
        )
        return silo._localize_hash(session, p, 0, 0, None).get("event_image_frames")

    assert frames(80.0, tau_s=0.024) is None
    assert frames(200.0, tau_s=0.024) == 5
    assert frames(80.0, tau_s=0.153) == 12
    assert frames(80.0, tau_s=0.153, strength="sd") is None  # the seeding of before
    session.align_hz = 80.0
    off = SiloParams(motion_discards="recnegerr", tau_s=0.153)
    assert off.localization_censor == "none"
    assert "event_image_frames" not in silo._localize_hash(session, off, 0, 0, None)
