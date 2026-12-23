"""Indicator kinetics: the table, giant silo's tau_s from the recording, the F0 baseline warning."""

from __future__ import annotations

import argparse
import dataclasses
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from giant_python.calibration.indicators import (
    DEFAULT_TAU_S,
    INDICATOR_KINETICS,
    RELEASED_F0_INDICATOR,
    TauResolution,
    baseline_indicator_mismatch,
    find_acquisition_json,
    indicator_kinetics,
    is_no_event_indicator,
    resolve_tau_s,
    tau_for_indicator,
)
from giant_python.models.params import SiloParams
from giant_python.pipeline.silo_baseline import (
    baseline_file_indicator,
    check_baseline_indicator,
    check_session_baseline_indicator,
    checkpoint_indicator,
)

SILO_STAGES = ("localize", "plan", "prepare", "solve", "collect")


def _acquisition(green: str | None, red: str | None = "RCaMP3") -> dict:
    """Return a minimal AIND acquisition.json with a green and a red channel.

    Returns
    -------
    dict
        The acquisition metadata.
    """
    return {
        "instrument_id": "SLAP2_1_VCO_1",
        "subject_id": "837962",
        "data_streams": [
            {
                "configurations": [
                    {
                        "channels": [
                            {
                                "channel_name": "Path 1 Green channel",
                                "detector": {"device_name": "SiPM Green"},
                                "intended_measurement": green,
                            },
                            {
                                "channel_name": "Path 1 Red channel",
                                "detector": {"device_name": "SiPM Red"},
                                "intended_measurement": red,
                            },
                        ]
                    }
                ]
            }
        ],
    }


def _session(tmp_path: Path, green: str | None) -> tuple[Path, Path]:
    """Build a session whose acquisition.json sits above its raw files (none if green is None).

    Returns
    -------
    tuple of (Path, Path)
        The raw-data folder and the registration folder.
    """
    root = tmp_path / "837962_2026-09-22_10-51-29"
    data = root / "slap2" / "dynamic_data"
    data.mkdir(parents=True)
    if green is not None:
        (root / "acquisition.json").write_text(json.dumps(_acquisition(green)), encoding="utf-8")
    moco = tmp_path / "work" / "registration"
    moco.mkdir(parents=True)
    return data, moco


def _args(tmp_path: Path, data: Path, moco: Path, *extra: str) -> argparse.Namespace:
    """Parse a giant silo command line for the session (no unmixing).

    Returns
    -------
    argparse.Namespace
        The parsed command line.
    """
    from giant_python.cli import build_parser

    return build_parser().parse_args([
        "silo",
        str(tmp_path / "work" / "trial_table.h5"),
        "--baseline",
        "network",
        "--no-auto-unmix",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
        *extra,
    ])


def _params(args: argparse.Namespace) -> SiloParams:
    """Return params_from_args's settings.

    Returns
    -------
    SiloParams
        The parameters.
    """
    from giant_python.cli_silo import params_from_args

    return params_from_args(args)


# --- the table ---------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["iGluSnFR4s", "iglusnfr4s", "IGLUSNFR4S", " iGluSnFR 4s ", "iGluSnFR4s)", "(iGluSnFR4s"],
)
def test_iglusnfr4s_spellings_map_to_153_ms(name: str) -> None:
    """Every spelling that the unmixing registry canonicalizes finds 4s's 153 ms."""
    k = indicator_kinetics(name)
    assert k is not None and k.name == "iGluSnFR4s" and k.tau_s == 0.153 and k.channel == 1


@pytest.mark.parametrize("name", ["iGluSnFR4f", "iglusnfr4f", "iGluSnFR4f;"])
def test_iglusnfr4f_is_silo_default(name: str) -> None:
    """4f's decay is exactly SiloParams' default, the table's default and the solver's."""
    k = indicator_kinetics(name)
    assert k is not None and k.tau_s == SiloParams.tau_s == DEFAULT_TAU_S == 0.024
    assert tau_for_indicator(name) == (SiloParams.tau_s, None)


def test_channel_two_indicators_keep_tau2() -> None:
    """RCaMP3 and jRGECO1a are listed at SILo's tau2_s, which the table does not change."""
    for name in ("RCaMP3", "rcamp3", "jRGECO1a", "JRGECO1A"):
        k = indicator_kinetics(name)
        assert k is not None and k.channel == 2 and k.tau_s == SiloParams.tau2_s
    assert {k.channel for k in INDICATOR_KINETICS.values()} == {1, 2}
    assert indicator_kinetics("RCaMP2") is None and indicator_kinetics(None) is None


@pytest.mark.parametrize(
    ("name", "match"),
    [
        (None, "no green-channel indicator"),
        ("", "no green-channel indicator"),
        ("iGluSnFR4", "no decay in the indicator table"),
        ("iGluSnFR3", "no decay in the indicator table"),
        ("RCaMP3", "no decay in the indicator table"),
        ("iGluSnFR4f/iGluSnFR4s", "different decays"),
    ],
)
def test_missing_unknown_or_ambiguous_indicator_defaults_with_a_warning(
    name: str | None, match: str
) -> None:
    """The default decay, with the reason."""
    tau, warning = tau_for_indicator(name)
    assert tau == DEFAULT_TAU_S
    assert warning is not None and match in warning


def test_gfp_and_repeated_indicators_need_no_warning() -> None:
    """GFP has no events (the default fits); one indicator named twice is that indicator."""
    assert tau_for_indicator("GFP") == (DEFAULT_TAU_S, None)
    assert tau_for_indicator("EGFP/GFP") == (DEFAULT_TAU_S, None)
    assert tau_for_indicator("iGluSnFR4s/iglusnfr4s") == (0.153, None)
    assert tau_for_indicator("GFP/iGluSnFR4s") == (0.153, None)
    assert is_no_event_indicator("gfp") and not is_no_event_indicator("none")
    assert not is_no_event_indicator("GFP/iGluSnFR4s")


# --- the recording's metadata ------------------------------------------------


def test_resolve_tau_s_reads_the_green_indicator(tmp_path: Path) -> None:
    """acquisition.json's green channel decides; motion_correction looks one folder up."""
    (tmp_path / "motion_correction").mkdir()
    (tmp_path / "acquisition.json").write_text(
        json.dumps(_acquisition("iGluSnFR4s")), encoding="utf-8"
    )
    res = resolve_tau_s([tmp_path / "nothing", tmp_path / "motion_correction"])
    assert res == TauResolution(
        0.153, "iGluSnFR4s", (tmp_path / "acquisition.json").resolve(), None
    )
    assert "iGluSnFR4s" in res.describe() and "0.153" in res.describe()
    assert find_acquisition_json([tmp_path / "nothing"]) is None


def test_resolve_tau_s_without_or_with_broken_metadata(tmp_path: Path) -> None:
    """No acquisition.json, or one that cannot be parsed: the default and a warning."""
    res = resolve_tau_s([tmp_path])
    assert res.tau_s == DEFAULT_TAU_S and res.source is None and res.indicator == "none"
    assert "no acquisition.json" in res.warning
    (tmp_path / "acquisition.json").write_text("{not json", encoding="utf-8")
    res = resolve_tau_s([tmp_path])
    assert res.tau_s == DEFAULT_TAU_S and res.source is not None
    assert "could not be read" in res.warning
    assert "(" not in TauResolution(0.024, "none", None, None).describe()


# --- giant silo ----------------------------------------------------------------


def test_iglusnfr4f_and_no_metadata_runs_are_unchanged(tmp_path: Path) -> None:
    """A 4f recording and one without metadata give exactly the settings of before."""
    data, moco = _session(tmp_path / "f", "iGluSnFR4f")
    p4f = _params(_args(tmp_path / "f", data, moco))
    data0, moco0 = _session(tmp_path / "none", None)
    p0 = _params(_args(tmp_path / "none", data0, moco0))
    data1, moco1 = _session(tmp_path / "gfp", "GFP")
    pg = _params(_args(tmp_path / "gfp", data1, moco1))
    # what this command line gave before the decay followed the indicator
    before = SiloParams(baseline_source="network")
    for p in (p4f, p0, pg):
        assert p.tau_s == 0.024
        assert dataclasses.asdict(p) == dataclasses.asdict(before)
        for stage in SILO_STAGES:
            assert p.stage_settings(stage) == before.stage_settings(stage)
        assert p.to_matlab(2, 80.0)["tau_s"] == 0.024


def test_iglusnfr4s_recording_runs_at_153_ms_in_every_consumer(tmp_path: Path) -> None:
    """The solver, localization, ROI traces, kinetics test and saved params all see 0.153."""
    data, moco = _session(tmp_path, "iGluSnFR4s")
    args = _args(tmp_path, data, moco)
    p = _params(args)
    assert p.tau_s == 0.153
    assert args._tau_resolution.indicator == "iGluSnFR4s" and not args._tau_explicit
    assert p.solver_params().tau_s == 0.153
    assert p.solver_params().tau_frames == pytest.approx(0.153 * p.analyze_hz)
    assert p.localization_params(80.0).tau_s == 0.153
    assert p.load_params().roi_tau_s == 0.153
    assert p.tau2_s == SiloParams.tau2_s  # channel 2 unchanged
    assert p.to_matlab(2, 80.0)["tau_s"] == 0.153
    for stage in ("localize", "solve", "collect"):
        assert p.stage_settings(stage)["tau_s"] == 0.153


def test_explicit_tau_s_wins(tmp_path: Path) -> None:
    """--set tau_s and a --params file override the indicator, also when they give the default."""
    data, moco = _session(tmp_path, "iGluSnFR4s")
    args = _args(tmp_path, data, moco, "--set", "tau_s=0.05")
    assert _params(args).tau_s == 0.05 and args._tau_explicit
    assert _params(_args(tmp_path, data, moco, "--set", "tau_s=0.024")).tau_s == 0.024
    pf = tmp_path / "params.json"
    pf.write_text(json.dumps({"tau_s": 0.1}), encoding="utf-8")
    assert _params(_args(tmp_path, data, moco, "--params", str(pf))).tau_s == 0.1


def test_share_reports_and_warns(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The decay and its indicator go to stderr; a defaulted decay is warned about."""
    from giant_python.cli_silo import _share_indicator_kinetics

    data, moco = _session(tmp_path / "s", "iGluSnFR4s")
    args = _args(tmp_path / "s", data, moco)
    p = _params(args)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _share_indicator_kinetics(args, p, work_dir=tmp_path / "w") is p
    assert "indicator iGluSnFR4s" in capsys.readouterr().err

    data, moco = _session(tmp_path / "n", None)
    args = _args(tmp_path / "n", data, moco)
    p = _params(args)
    with pytest.warns(UserWarning, match="no acquisition.json"):
        assert _share_indicator_kinetics(args, p, work_dir=tmp_path / "w").tau_s == 0.024

    args = _args(tmp_path / "n", data, moco, "--set", "tau_s=0.153")
    p = _params(args)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _share_indicator_kinetics(args, p, work_dir=tmp_path / "w").tau_s == 0.153
    assert "set explicitly" in capsys.readouterr().err
    assert _share_indicator_kinetics(SimpleNamespace(), p) is p


def test_stages_without_metadata_take_the_recorded_decay(tmp_path: Path) -> None:
    """silo-prepare records 4s's decay; silo-collect without the metadata takes it."""
    from giant_python.cli import build_parser
    from giant_python.cli_silo import (
        INDICATOR_KINETICS_FILE,
        _publish_indicator_kinetics,
        _share_indicator_kinetics,
        params_from_args,
    )

    work = tmp_path / "work" / "silo"
    data, moco = _session(tmp_path, "iGluSnFR4s")
    prep = build_parser().parse_args([
        "silo-prepare",
        str(tmp_path / "work" / "trial_table.h5"),
        "--no-auto-unmix",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
    ])
    p = _share_indicator_kinetics(prep, params_from_args(prep), work_dir=work)
    _publish_indicator_kinetics(prep, p, work_dir=work)
    rec = json.loads((work / INDICATOR_KINETICS_FILE).read_text(encoding="utf-8"))
    assert rec["indicator"] == "iGluSnFR4s" and rec["tau_s"] == 0.153
    mtime = (work / INDICATOR_KINETICS_FILE).stat().st_mtime_ns
    _publish_indicator_kinetics(prep, p, work_dir=work)  # the same: not rewritten
    assert (work / INDICATOR_KINETICS_FILE).stat().st_mtime_ns == mtime

    col = build_parser().parse_args([
        "silo-collect",
        str(tmp_path / "elsewhere" / "trial_table.h5"),
    ])
    p2 = params_from_args(col)
    assert p2.tau_s == 0.024  # no metadata on this machine
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p2 = _share_indicator_kinetics(col, p2, work_dir=work)
    assert p2.tau_s == 0.153 and col._tau_resolution.indicator == "iGluSnFR4s"
    assert p2.stage_settings("collect") == p.stage_settings("collect")
    _publish_indicator_kinetics(col, p2, work_dir=work)  # collect does not write

    # an explicit decay keeps its value; an unreadable record is passed over with a warning
    col = build_parser().parse_args([
        "silo-collect",
        str(tmp_path / "elsewhere" / "trial_table.h5"),
        "--set",
        "tau_s=0.05",
    ])
    assert _share_indicator_kinetics(col, params_from_args(col), work_dir=work).tau_s == 0.05
    (work / INDICATOR_KINETICS_FILE).write_text("{}", encoding="utf-8")
    col = build_parser().parse_args([
        "silo-collect",
        str(tmp_path / "elsewhere" / "trial_table.h5"),
    ])
    with pytest.warns(UserWarning, match="cannot be read"):
        assert _share_indicator_kinetics(col, params_from_args(col), work_dir=work).tau_s == 0.024


def test_a_4f_stage_records_nothing(tmp_path: Path) -> None:
    """The default decay leaves the work folder as it was."""
    from giant_python.cli_silo import _publish_indicator_kinetics

    data, moco = _session(tmp_path, "iGluSnFR4f")
    args = _args(tmp_path, data, moco)
    _publish_indicator_kinetics(args, _params(args), work_dir=tmp_path / "w")
    assert not (tmp_path / "w").exists()


def test_metadata_found_from_the_trial_tables_datadr(tmp_path: Path) -> None:
    """Without --data-dir, the table's datadr (three folders up) is searched for the decay."""
    from giant_python.cli import build_parser

    data, _ = _session(tmp_path, "iGluSnFR4s")
    table = tmp_path / "analysis" / "trial_table.h5"
    table.parent.mkdir()
    with h5py.File(table, "w") as f:
        f["datadr"] = np.array([str(data).encode()])
        f["savedr"] = np.array([str(table.parent).encode()])
    args = build_parser().parse_args(["silo", str(table), "--no-auto-unmix"])
    assert _params(args).tau_s == 0.153
    table.write_bytes(b"not hdf5")  # an unreadable table is no place to look
    assert (
        _params(build_parser().parse_args(["silo", str(table), "--no-auto-unmix"])).tau_s == 0.024
    )


# --- the F0 baseline's indicator -------------------------------------------------


def test_mismatch_rule() -> None:
    """Missing baseline indicator = 4f; missing recording indicator = 4f; GFP fits any."""
    assert not baseline_indicator_mismatch(None, "iGluSnFR4f")
    assert baseline_indicator_mismatch(None, "iGluSnFR4s")
    assert not baseline_indicator_mismatch(None, "none")
    assert not baseline_indicator_mismatch(None, None)
    assert baseline_indicator_mismatch("iGluSnFR4s", "iGluSnFR4f")
    assert baseline_indicator_mismatch("iGluSnFR4s", None)
    assert not baseline_indicator_mismatch("iglusnfr4s", "iGluSnFR4s")
    assert not baseline_indicator_mismatch("iGluSnFR4s", "GFP")
    assert not baseline_indicator_mismatch(None, "GFP")
    assert baseline_indicator_mismatch(None, "iGluSnFR3")
    assert RELEASED_F0_INDICATOR == "iGluSnFR4f"


def _baseline(path: Path, **attrs: object) -> Path:
    """Write a stand-in baseline file with these attributes.

    Returns
    -------
    Path
        The file.
    """
    with h5py.File(path, "w") as f:
        f["baseline"] = np.zeros((2, 2, 2), np.float32)
        for k, v in attrs.items():
            f.attrs[k] = v
    return path


def test_baseline_files_are_checked_against_the_recording(tmp_path: Path) -> None:
    """Files without an indicator are 4f's; one warning per indicator found."""
    old = [_baseline(tmp_path / f"E1T{i}DMD1_BASELINE-80Hz.h5") for i in (1, 2)]
    new = _baseline(
        tmp_path / "E1T3DMD1_BASELINE-80Hz.h5",
        f0_indicator="iGluSnFR4s",
        f0_tau_s=0.153,
        f0_gap=46,
        f0_frame_hz=80.0,
    )
    assert baseline_file_indicator(old[0]) == {}
    assert baseline_file_indicator(new) == {
        "name": "iGluSnFR4s",
        "tau_s": 0.153,
        "gap": 46,
        "frame_hz": 80.0,
    }
    files = [*old, new, tmp_path / "missing_BASELINE-80Hz.h5"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_baseline_indicator("iGluSnFR4f", old) == []
        assert check_baseline_indicator("none", old) == []
        assert check_baseline_indicator("GFP", files) == []
        assert check_baseline_indicator("iGluSnFR4s", [new]) == []
    with pytest.warns(UserWarning, match="F0 BASELINE INDICATOR MISMATCH"):
        msgs = check_baseline_indicator("iGluSnFR4s", files)
    assert len(msgs) == 1 and "2 baseline files" in msgs[0] and "released" in msgs[0]
    with pytest.warns(UserWarning, match="F0 BASELINE INDICATOR MISMATCH"):
        msgs = check_baseline_indicator("iGluSnFR4f", files)
    assert len(msgs) == 1 and "1 baseline file in" in msgs[0]
    assert "blind window 46 frames" in msgs[0] and "tau 0.024 s" in msgs[0]
    with pytest.warns(UserWarning, match="not recorded"):
        check_baseline_indicator(None, [new])


def test_checkpoint_indicator(tmp_path: Path) -> None:
    """The checkpoint's indicator dict decides; one without it is a released 4f checkpoint."""
    import torch

    ck4s = tmp_path / "f0_4s.pt"
    torch.save(
        {"model": {"w": torch.zeros(2)}, "indicator": {"name": "iGluSnFR4s", "tau_s": 0.153}},
        ck4s,
    )
    ck4f = tmp_path / "s8_ft.pt"
    torch.save({"model": {"w": torch.zeros(2)}}, ck4f)
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    assert checkpoint_indicator(ck4s) == {"name": "iGluSnFR4s", "tau_s": 0.153}
    assert checkpoint_indicator(ck4f) == {}
    assert checkpoint_indicator(bad) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_baseline_indicator("iGluSnFR4s", ckpt=ck4s) == []
        assert check_baseline_indicator("iGluSnFR4f", ckpt=ck4f) == []
        assert check_baseline_indicator("iGluSnFR4s", ckpt=bad) == []
    with pytest.warns(UserWarning, match="checkpoint s8_ft.pt"):
        check_baseline_indicator("iGluSnFR4s", ckpt=ck4f)
    with pytest.warns(UserWarning, match="checkpoint f0_4s.pt"):
        check_baseline_indicator("iGluSnFR4f", ckpt=ck4s)


def test_session_baseline_check_reads_the_kept_trial_paths(tmp_path: Path) -> None:
    """Only kept trial-paths' baseline files are read."""
    _baseline(tmp_path / "E1T1DMD1_BASELINE-80Hz.h5", f0_indicator="iGluSnFR4s")
    _baseline(tmp_path / "E1T2DMD1_BASELINE-80Hz.h5")
    session = SimpleNamespace(
        n_paths=1,
        n_trials=2,
        keep=np.array([[True, False]]),
        movie=lambda d, t: Path(f"E1T{t + 1}DMD{d + 1}_REGISTERED_DOWNSAMPLED-80Hz.h5"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_session_baseline_indicator(session, tmp_path, "iGluSnFR4s") == []
    with pytest.warns(UserWarning, match="E1T1DMD1"):
        check_session_baseline_indicator(session, tmp_path, "iGluSnFR4f", units=[(0, 0)])


def test_activity_channel_two_keeps_the_default_decay(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """With the activity in channel 2 the green indicator neither sets tau_s nor is checked."""
    from giant_python.cli_silo import (
        _publish_indicator_kinetics,
        _recording_indicator,
        _share_indicator_kinetics,
    )

    data, moco = _session(tmp_path, "iGluSnFR4s")
    for extra in (["--activity-channel", "2"], ["--set", "activity_channel=2"]):
        args = _args(tmp_path, data, moco, *extra)
        p = _params(args)
        assert p.tau_s == 0.024 and p.activity_channel == 2
        assert dataclasses.asdict(p) == dataclasses.asdict(
            SiloParams(baseline_source="network", activity_channel=2)
        )
        assert args._tau_resolution is None and _recording_indicator(args) is None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _share_indicator_kinetics(args, p, work_dir=tmp_path / "w") is p
        assert "not applied" in capsys.readouterr().err
        _publish_indicator_kinetics(args, p, work_dir=tmp_path / "w")
        assert not (tmp_path / "w").exists()
    # an explicit decay still applies on channel 2
    args = _args(tmp_path, data, moco, "--activity-channel", "2", "--set", "tau_s=0.3")
    assert _params(args).tau_s == 0.3


def test_a_default_decay_removes_an_earlier_record(tmp_path: Path) -> None:
    """A 4s record does not outlive a re-preparation that finds iGluSnFR4f (or GFP)."""
    from giant_python.cli import build_parser
    from giant_python.cli_silo import (
        INDICATOR_KINETICS_FILE,
        _publish_indicator_kinetics,
        _share_indicator_kinetics,
        params_from_args,
    )

    work = tmp_path / "work" / "silo"
    data, moco = _session(tmp_path, "iGluSnFR4s")
    acq = data.parents[1] / "acquisition.json"

    def prepare() -> SiloParams:
        """Run silo-prepare's settings and record, as run_silo_command does.

        Returns
        -------
        SiloParams
            The stage's parameters.
        """
        args = build_parser().parse_args([
            "silo-prepare",
            str(tmp_path / "work" / "trial_table.h5"),
            "--no-auto-unmix",
            "--moco-dir",
            str(moco),
            "--data-dir",
            str(data),
        ])
        p = _share_indicator_kinetics(args, params_from_args(args), work_dir=work)
        _publish_indicator_kinetics(args, p, work_dir=work)
        return p

    assert prepare().tau_s == 0.153 and (work / INDICATOR_KINETICS_FILE).is_file()
    for green in ("iGluSnFR4f", "GFP"):
        acq.write_text(json.dumps(_acquisition("iGluSnFR4s")), encoding="utf-8")
        assert prepare().tau_s == 0.153 and (work / INDICATOR_KINETICS_FILE).is_file()
        acq.write_text(json.dumps(_acquisition(green)), encoding="utf-8")  # corrected
        assert prepare().tau_s == 0.024
        assert not (work / INDICATOR_KINETICS_FILE).exists()
    # a later collect without the metadata then runs at the default too
    col = build_parser().parse_args([
        "silo-collect",
        str(tmp_path / "elsewhere" / "trial_table.h5"),
    ])
    with pytest.warns(UserWarning, match="no acquisition.json"):
        assert _share_indicator_kinetics(col, params_from_args(col), work_dir=work).tau_s == 0.024


@pytest.mark.parametrize(
    "body",
    ["null", "[]", '{"data_streams": 1}', '{"data_streams": [{"configurations": 1}]}', '"text"'],
)
def test_malformed_metadata_falls_back_with_a_warning(tmp_path: Path, body: str) -> None:
    """Valid JSON without an acquisition's structure gives the default and a warning."""
    (tmp_path / "acquisition.json").write_text(body, encoding="utf-8")
    res = resolve_tau_s([tmp_path])
    assert res.tau_s == DEFAULT_TAU_S and res.indicator == "none"
    assert "could not be read" in res.warning
    # the command runs on, also with the decay set explicitly
    data, moco = _session(tmp_path / "s", "iGluSnFR4s")
    (data.parents[1] / "acquisition.json").write_text(body, encoding="utf-8")
    assert _params(_args(tmp_path / "s", data, moco)).tau_s == 0.024
    assert _params(_args(tmp_path / "s", data, moco, "--set", "tau_s=0.024")).tau_s == 0.024


def test_mismatch_compares_the_indicators_with_events() -> None:
    """GFP beside an indicator and repeated names do not make a mismatch; two decays do."""
    assert not baseline_indicator_mismatch("iGluSnFR4s", "GFP/iGluSnFR4s")
    assert not baseline_indicator_mismatch("iGluSnFR4s", "iGluSnFR4s/iglusnfr4s")
    assert baseline_indicator_mismatch(None, "GFP/iGluSnFR4s")
    assert not baseline_indicator_mismatch(None, "EGFP/iGluSnFR4f")
    assert baseline_indicator_mismatch("iGluSnFR4s", "iGluSnFR4f/iGluSnFR4s")
    assert baseline_indicator_mismatch(None, "iGluSnFR4f/iGluSnFR4s")
