"""Tests for Step 2 pipeline hooks: SNR_ch2 export, unmixed ROI/global traces, 80 Hz pre-clean."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from giant_python.extraction.raster.results import (
    TrialRecord,
    _unmix_record,
    read_results,
    trial_outcome,
    write_results,
)
from giant_python.extraction.raster.solver import (
    SubproblemResult,
    assemble_results,
    process_result,
)
from giant_python.extraction.raster.solver_setup import SolverParams, Subproblem
from giant_python.extraction.raster.trial import load_registered_trial
from giant_python.pipeline.silo_baseline import preclean_movie_file


def test_snr_ch2_assembles_and_processes_and_unmixes_global_and_roi_traces(tmp_path: Path) -> None:
    """snr_ch2 propagates through assemble/process, and trial_outcome unmixes global_f & roi_f."""
    m = ((1.0, 0.10), (0.08, 1.0))
    n_t = 400
    t = np.arange(n_t) / 200.0
    f_g = 100.0 * np.exp(-np.maximum(0.0, t - 0.5) / 0.03) * (t >= 0.5)
    f_r = 250.0 * np.exp(-np.maximum(0.0, t - 1.2) / 0.25) * (t >= 1.2)
    b_g, b_r = 50.0, 80.0
    y_g = b_g + f_g + m[0][1] * f_r
    y_r = b_r + m[1][0] * f_g + f_r

    # Flipped rig test: activity_channel=2 -> global_f is [ch1=red, ch2=green] in file order,
    # while roi_f is [activity=green, secondary=red] in analysis order!
    rec = TrialRecord(
        frame_lines=np.arange(1, n_t + 1, dtype=np.int64),
        discard=np.zeros(n_t, dtype=bool),
        global_f=np.vstack([y_r, y_g]),
        roi_f=np.stack([y_g, y_r], axis=0)[None, :, :],
        roi_fsvd=np.stack([y_g, y_r], axis=0)[None, :, :],
    )
    params = SolverParams(
        analyze_hz=200.0,
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        unmixing_matrix=m,
        baseline_window_ch2_s=2.0,
    )
    unmixed = _unmix_record(rec, params, activity_channel=2)
    # roi_f is unmixed in analysis order; global_f and roi_fsvd stay untouched
    assert np.max(np.abs((unmixed.roi_f[0, 0] - b_g) - f_g)) < 0.5
    assert np.max(np.abs((unmixed.roi_f[0, 1] - b_r) - f_r)) < 0.5
    np.testing.assert_allclose(unmixed.global_f, rec.global_f)
    np.testing.assert_allclose(unmixed.roi_fsvd, rec.roi_fsvd)

    # Zero sec->act coupling must not turn valid activity samples into NaN when ch2 is NaN
    rec_nan = TrialRecord(
        frame_lines=rec.frame_lines,
        discard=rec.discard,
        global_f=rec.global_f,
        roi_f=np.stack([y_g, np.full_like(y_r, np.nan)], axis=0)[None, :, :],
        roi_fsvd=rec.roi_fsvd,
    )
    p_oneway = SolverParams(
        analyze_hz=200.0,
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        unmixing_matrix=((1.0, 0.0), (0.08, 1.0)),
        baseline_window_ch2_s=2.0,
    )
    u_nan = _unmix_record(rec_nan, p_oneway, activity_channel=1)
    assert np.all(np.isfinite(u_nan.roi_f[0, 0]))

    # Verify snr_ch2 propagates through assemble_results -> process_result -> trial_outcome
    sb = Subproblem(
        y=np.ones((2, 4, n_t), dtype=np.float32),
        finv=np.ones((4, n_t), dtype=np.float32),
        sel=np.ones((2, 2), dtype=bool),
        sources_rc=np.array([[0, 0], [1, 1]]),
        pixels=np.arange(4),
        sources=np.array([0, 1]),
    )
    r = SubproblemResult(
        footprints=np.full((4, 2), 0.25),
        events=np.zeros((2, 2, n_t)),
        ls=np.zeros((2, 2, n_t)),
        f0=np.ones((2, 2, n_t)),
        snr=np.array([4.5, 2.0]),
        snr_ch2=np.array([1.1, 6.8]),
    )
    tr = assemble_results([sb], [r], 4, 2, 25.0)
    assert tr.snr_ch2 is not None
    np.testing.assert_allclose(tr.snr_ch2, [1.1, 6.8])
    act = process_result(tr, params, rec.discard)
    assert act.snr_ch2 is not None
    np.testing.assert_allclose(act.snr_ch2, [1.1, 6.8])

    res_path = tmp_path / "r.h5"
    write_results(
        res_path,
        rec,
        {0: (np.arange(4), np.array([0, 1]), r)},
        {
            "container": "c.h5",
            "container_hash": "h",
            "solve_settings": "s",
            "path": 1,
            "trial": 1,
            "n_subproblems": 1,
            "n_pixels": 4,
            "n_sources": 2,
            "photon_scale": 25.0,
            "extracted": 1,
            "activity_channel": 2,
        },
    )
    out = trial_outcome([read_results(res_path)], params)
    assert out.activity is not None
    assert out.activity.snr_ch2 is not None
    np.testing.assert_allclose(out.activity.snr_ch2, [1.1, 6.8])
    assert np.max(np.abs((out.record.roi_f[0, 0] - b_g) - f_g)) < 0.5


def test_80hz_preclean_in_load_registered_trial_and_movie_file(tmp_path: Path) -> None:
    """80 Hz pre-cleaning removes red calcium bleedthrough in load_registered_trial & HDF5 file."""
    hz = 80.0
    n_f, h, w = 400, 10, 10
    alpha = 0.10
    t = np.arange(n_f) / hz
    ca = 300.0 * np.exp(-np.maximum(0.0, t - 2.0) / 0.35) * (t >= 2.0)

    ch1 = np.full((n_f, h, w), 50.0, dtype=np.float32)
    ch2 = np.full((n_f, h, w), 100.0, dtype=np.float32)
    ch2[:, 3:7, 3:7] += ca[:, None, None].astype(np.float32)
    ch1[:, 3:7, 3:7] += (alpha * ca)[:, None, None].astype(np.float32)

    moco = tmp_path / "moco"
    moco.mkdir()
    stem = "E1T1DMD1"
    mov_name = f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5"
    pages = np.stack([ch1, ch2], axis=1).transpose(0, 1, 3, 2).reshape(n_f * 2, w, h)
    with h5py.File(moco / mov_name, "w") as f:
        f.create_dataset("data", data=pages)
    ad_path = moco / f"{stem}_ALIGNMENTDATA.h5"
    with h5py.File(ad_path, "w") as f:
        f.create_dataset("alignHz", data=np.array([hz]))
        f.create_dataset("numChannels", data=np.array([2]))
        f.create_dataset("recNegErr", data=np.zeros(n_f))

    tr_raw = load_registered_trial(moco, mov_name, num_channels=2, activity_channel=1)
    tr_clean = load_registered_trial(
        moco, mov_name, num_channels=2, activity_channel=1, alpha_sec_to_act=alpha
    )
    # Raw Ch1 has ~30 count calcium bleedthrough peak; precleaned Ch1 is flat at ~50
    assert float(np.nanmax(tr_raw.movie[:, 5, 5]) - 50.0) > 25.0
    assert float(np.nanmax(np.abs(tr_clean.movie[:, 5, 5] - 50.0))) < 1.0

    # File-level pre-clean for slap2-f0 s8_ft preserves layout and removes bleedthrough
    out_h5 = tmp_path / "preclean" / mov_name
    preclean_movie_file(
        moco / mov_name, ad_path, out_h5, activity_channel=1, alpha_sec_to_act=alpha
    )
    with h5py.File(out_h5, "r") as f:
        assert f["data"].shape == (n_f * 2, w, h)
        # Re-read activity channel (even pages, transposed back to (rows, cols))
        act_re = f["data"][0::2].transpose(0, 2, 1)
        assert float(np.nanmax(np.abs(act_re[:, 5, 5] - 50.0))) < 1.0
