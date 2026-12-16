"""Tests for Step 2 pipeline hooks: SNR_ch2 export, unmixed ROI/global traces, 80 Hz pre-clean."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from giant_python.extraction.raster.results import (
    TrialRecord,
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
from giant_python.numerics.unmixing import propagate_unmixed_variance, unmix_traces_1d
from giant_python.pipeline.silo_baseline import preclean_movie_file


def test_snr_ch2_assembles_and_processes_and_missing_channel_unmixing(tmp_path: Path) -> None:
    """snr_ch2 propagates through assemble/process/trial_outcome; uncoupled NaN stays finite."""
    m = ((1.0, 0.10), (0.08, 1.0))
    n_t = 400
    t = np.arange(n_t) / 200.0
    f_g = 100.0 * np.exp(-np.maximum(0.0, t - 0.5) / 0.03) * (t >= 0.5)
    f_r = 250.0 * np.exp(-np.maximum(0.0, t - 1.2) / 0.25) * (t >= 1.2)
    b_g, b_r = 50.0, 80.0
    y_g = b_g + f_g + m[0][1] * f_r
    y_r = b_r + m[1][0] * f_g + f_r

    # Zero sec->act coupling must not turn valid activity samples/variances into NaN
    m_oneway = np.array([[1.0, 0.0], [0.08, 1.0]], dtype=np.float64)
    u_g, _ = unmix_traces_1d(y_g, np.full_like(y_r, np.nan), m_oneway, baseline_window_frames=200)
    assert np.all(np.isfinite(u_g))
    v_g, _ = propagate_unmixed_variance(np.ones(10), np.full(10, np.nan), m_oneway)
    assert np.all(np.isfinite(v_g))
    # Empty 0-ROI arrays should not raise
    e1, e2 = unmix_traces_1d(np.zeros((0, 10)), np.zeros((0, 10)), m_oneway)
    assert e1.shape == (0, 10) and e2.shape == (0, 10)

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


def test_summary_writes_snr_ch2_and_per_trial_snr_ch2(tmp_path: Path) -> None:
    """write_summaries exports optional SNR_ch2 and per_trial_SNR_ch2 HDF5 datasets."""
    from giant_python.extraction.raster.alignment import TrialWarp
    from giant_python.extraction.raster.plan import ExtractionPlan, PlanParams
    from giant_python.extraction.raster.results import TrialOutcome
    from giant_python.extraction.raster.summary import PathResult, write_summaries
    from giant_python.models.params import SiloParams

    h, w, n_t = 4, 4, 20
    sel = np.ones((h, w), dtype=bool)
    n_px = h * w
    shifts = np.zeros((2, 1), dtype=np.float64)
    mean_aligned = np.ones((1, h, w, 2), dtype=np.float64)
    act_aligned = np.ones((1, h, w), dtype=np.float64)
    rows = np.array([1, 2], dtype=np.int64)
    cols = np.array([1, 2], dtype=np.int64)
    plan = ExtractionPlan(
        params=PlanParams(),
        keep_trials=np.ones(1, dtype=bool),
        template=np.zeros((h + 4, w + 4)),
        template_trials=np.array([0]),
        shifts=shifts,
        corr=np.array([0.95]),
        corr_thresh=0.5,
        act_valid_pix=np.ones(1),
        valid_trials=np.array([0], dtype=np.int64),
        warp=TrialWarp.from_shifts(shifts),
        mean_ims=mean_aligned.copy(),
        act_ims=act_aligned.copy(),
        mean_aligned=mean_aligned,
        act_aligned=act_aligned,
        mean_im=mean_aligned[0],
        act_im=act_aligned[0],
        soma_mask=np.zeros((h, w), dtype=bool),
        px_always_valid=np.ones((h, w), dtype=bool),
        seeds=np.zeros((2, 4)),
        source_rows=rows,
        source_cols=cols,
        source_values=np.ones(2),
        sel=sel,
        source_pixels=[np.arange(n_px), np.arange(n_px)],
        groups=[],
        trial_peaks=[None],
        trial_discard=[None],
    )
    rec = TrialRecord(
        frame_lines=np.arange(1, n_t + 1, dtype=np.int64),
        discard=np.zeros(n_t, dtype=bool),
        global_f=np.ones((2, n_t)),
        roi_f=np.zeros((0, 2, n_t)),
        roi_fsvd=np.zeros((0, 2, n_t)),
    )
    sp = SiloParams(baseline_source="network").solver_params()
    sb = Subproblem(
        y=np.ones((2, n_px, n_t), dtype=np.float32),
        finv=np.ones((n_px, n_t), dtype=np.float32),
        sel=sel,
        sources_rc=np.column_stack([rows, cols]),
        pixels=np.arange(n_px),
        sources=np.array([0, 1]),
    )
    r = SubproblemResult(
        footprints=np.full((n_px, 2), 1.0 / n_px),
        events=np.zeros((2, 2, n_t)),
        ls=np.zeros((2, 2, n_t)),
        f0=np.ones((2, 2, n_t)),
        snr=np.array([4.0, 5.0]),
        snr_ch2=np.array([2.5, 7.5]),
    )
    act = process_result(assemble_results([sb], [r], n_px, 2, 25.0), sp, rec.discard)
    pr = PathResult(plan=plan, trials=[TrialOutcome(record=rec, activity=act)], alignment=[None])

    exp_h5 = tmp_path / "experiment_summary.h5"
    pt_h5 = tmp_path / "per_trial_summary.h5"
    write_summaries(
        exp_h5,
        pt_h5,
        [pr],
        SiloParams(baseline_source="network").to_matlab(num_channels=2, align_hz=80.0),
        n_trials=1,
        num_channels=2,
        activity_channel=1,
    )
    with h5py.File(exp_h5, "r") as f:
        got = np.asarray(f["Path1/sources/temporal/SNR_ch2"][()]).ravel()
        np.testing.assert_allclose(got, [2.5, 7.5])
    with h5py.File(pt_h5, "r") as f:
        got_pt = np.asarray(f["Path1/sources/temporal/per_trial_SNR_ch2"][()]).ravel()
        np.testing.assert_allclose(got_pt, [2.5, 7.5])


def test_summary_unmixes_user_rois_f_and_fsvd(tmp_path: Path) -> None:
    """write_summaries unmixes user_rois/F; _Traces.roi_fsvd unmixes pixels before SVD."""
    import pytest

    from giant_python.extraction.raster.alignment import TrialWarp
    from giant_python.extraction.raster.plan import ExtractionPlan, PlanParams
    from giant_python.extraction.raster.results import TrialOutcome
    from giant_python.extraction.raster.summary import PathResult, write_summaries
    from giant_python.extraction.raster.trial_data import _Traces
    from giant_python.models.params import SiloParams

    h, w, n_t = 4, 4, 600
    t = np.arange(n_t) / 200.0
    m = ((1.0, 0.22), (0.09, 1.0))

    # Soma ROI: pure secondary calcium burst; Dendrite ROI: pure activity glutamate spike
    f_ca = 400.0 * np.exp(-np.maximum(0.0, t - 1.5) / 0.25) * (t >= 1.5)
    f_glu = 250.0 * np.exp(-np.maximum(0.0, t - 0.8) / 0.04) * (t >= 0.8)
    b1_soma, b2_soma = 120.0, 300.0
    b1_dend, b2_dend = 80.0, 150.0

    # Measured traces in analysis order [activity, secondary]
    y1_soma = b1_soma + m[0][1] * f_ca
    y2_soma = b2_soma + f_ca
    y1_dend = b1_dend + f_glu
    y2_dend = b2_dend + m[1][0] * f_glu

    # Mark 100 initial frames (>20% of 400-frame baseline window) as discarded with huge outliers
    discard = np.zeros(n_t, dtype=bool)
    discard[:100] = True
    y1_soma_bad = y1_soma.copy()
    y2_soma_bad = y2_soma.copy()
    y1_soma_bad[discard] = -1e5
    y2_soma_bad[discard] = -1e5

    # Single-channel missing sample on frame 250 (secondary is NaN, activity is finite)
    y2_soma_bad[250] = np.nan

    # Wrong bad-mask shape must raise ValueError
    with pytest.raises(ValueError, match="bad mask"):
        unmix_traces_1d(y1_soma_bad, y2_soma_bad, np.asarray(m), bad=np.zeros(n_t - 1, dtype=bool))

    # Verify unmix_traces_1d bad-frame masking & all-NaN safety directly
    u1_s, u2_s = unmix_traces_1d(
        np.vstack([y1_soma_bad, np.full(n_t, np.nan)]),
        np.vstack([y2_soma_bad, np.full(n_t, np.nan)]),
        np.asarray(m),
        baseline_window_frames=400,
        quantile=0.2,
        bad=discard,
    )
    ok_both = (~discard) & np.isfinite(y2_soma_bad)
    assert float(np.max(np.abs(u1_s[0, ok_both] - b1_soma))) < 2.0
    assert float(np.max(np.abs(u2_s[0, ok_both] - y2_soma[ok_both]))) < 2.0
    assert np.all(np.isnan(u1_s[1])) and np.all(np.isnan(u2_s[1]))

    # Verify _Traces.roi_fsvd unmixes paired ROI pixels BEFORE SVD denoising
    # and excludes discarded frames so a secondary-channel motion spike cannot leak
    tr_stub = object.__new__(_Traces)
    n_roi_px = 70  # > 64 to exercise multi-batch pixel-row unmixing
    y2_motion = y2_soma_bad.copy()
    y2_motion[discard] = 1e6
    px_soma = np.stack(
        [np.tile(y1_soma_bad, (n_roi_px, 1)), np.tile(y2_motion, (n_roi_px, 1))],
        axis=0,
    )
    tr_stub.roi_px = [px_soma]
    tr_stub.roi_f = np.zeros((1, 2, n_t), dtype=np.float64)
    fsvd_unm = tr_stub.roi_fsvd(0.4, unmixing_matrix=m, discard=discard, analyze_hz=200.0)
    assert np.all(np.isnan(fsvd_unm[0, 0, discard]))
    assert float(np.max(np.abs(fsvd_unm[0, 0, ok_both] - b1_soma))) < 2.0
    assert float(np.max(np.abs(fsvd_unm[0, 1, ok_both] - y2_soma[ok_both]))) < 2.0
    assert np.isfinite(fsvd_unm[0, 0, 250])

    # Verify results_attrs rejects containers prepared with mismatched unmixing_matrix
    from types import SimpleNamespace

    from giant_python.extraction.raster.solver import SolverOptions
    from giant_python.pipeline.silo_solve import results_attrs

    stale_cont = SimpleNamespace(
        source={"path": 1, "trial": 1},
        params={"prepare": {"unmixing_matrix": None}, "plan": "p"},
        pixel_rc=np.zeros((4, 2)),
        sources_rc=np.zeros((1, 2)),
        photon_scale=25.0,
    )
    with pytest.raises(ValueError, match="silo-prepare"):
        results_attrs(
            stale_cont,
            "path1_trial0001.h5",
            "h",
            (0, 1),
            1,
            True,
            "sh",
            SiloParams(baseline_source="network", unmixing_matrix=m),
            SolverOptions(),
        )

    roi_f = np.stack(
        [np.stack([y1_soma_bad, y2_soma_bad], axis=0), np.stack([y1_dend, y2_dend], axis=0)],
        axis=0,
    )
    # Pre-unmixed Fsvd passed through write_summaries must not be unmixed a second time
    roi_fsvd = np.stack(
        [
            np.stack([np.full(n_t, b1_soma), y2_soma], axis=0),
            np.stack([y1_dend, np.full(n_t, b2_dend)], axis=0),
        ],
        axis=0,
    )

    sel = np.ones((h, w), dtype=bool)
    n_px = h * w
    shifts = np.zeros((2, 1), dtype=np.float64)
    mean_aligned = np.ones((1, h, w, 2), dtype=np.float64)
    act_aligned = np.ones((1, h, w), dtype=np.float64)
    rows = np.array([1], dtype=np.int64)
    cols = np.array([1], dtype=np.int64)
    plan = ExtractionPlan(
        params=PlanParams(),
        keep_trials=np.ones(1, dtype=bool),
        template=np.zeros((h + 4, w + 4)),
        template_trials=np.array([0]),
        shifts=shifts,
        corr=np.array([0.95]),
        corr_thresh=0.5,
        act_valid_pix=np.ones(1),
        valid_trials=np.array([0], dtype=np.int64),
        warp=TrialWarp.from_shifts(shifts),
        mean_ims=mean_aligned.copy(),
        act_ims=act_aligned.copy(),
        mean_aligned=mean_aligned,
        act_aligned=act_aligned,
        mean_im=mean_aligned[0],
        act_im=act_aligned[0],
        soma_mask=np.zeros((h, w), dtype=bool),
        px_always_valid=np.ones((h, w), dtype=bool),
        seeds=np.zeros((1, 4)),
        source_rows=rows,
        source_cols=cols,
        source_values=np.ones(1),
        sel=sel,
        source_pixels=[np.arange(n_px)],
        groups=[],
        trial_peaks=[None],
        trial_discard=[None],
    )
    rec = TrialRecord(
        frame_lines=np.arange(1, n_t + 1, dtype=np.int64),
        discard=discard,
        global_f=np.ones((2, n_t)),
        roi_f=roi_f,
        roi_fsvd=roi_fsvd,
    )
    pr = PathResult(
        plan=plan,
        trials=[TrialOutcome(record=rec, activity=None)],
        alignment=[None],
        roi_labels=["soma", "dendrite"],
        roi_masks=[np.ones((h, w), dtype=bool), np.ones((h, w), dtype=bool)],
    )

    # 1) Unmixing enabled (standard activity_channel=1)
    exp_unm = tmp_path / "exp_unm.h5"
    write_summaries(
        exp_unm,
        tmp_path / "pt_unm.h5",
        [pr],
        SiloParams(baseline_source="network", unmixing_matrix=m).to_matlab(
            num_channels=2, align_hz=80.0
        ),
        n_trials=1,
        num_channels=2,
        activity_channel=1,
    )
    with h5py.File(exp_unm, "r") as f:
        # HDF5 row_major=False stores (frames, channels, rois)
        f_unm = np.asarray(f["Path1/user_rois/F"][()])
        fsvd_got = np.asarray(f["Path1/user_rois/Fsvd"][()])
    # Soma Ch1 (activity) bleedthrough eliminated; Ch2 (calcium) preserved
    assert float(np.max(np.abs(f_unm[ok_both, 0, 0] - b1_soma))) < 2.0
    assert float(np.max(np.abs(f_unm[ok_both, 1, 0] - y2_soma[ok_both]))) < 2.0
    # Frame 250 has NaN in Ch2 only: Ch1 must preserve its original finite sample
    assert np.isfinite(f_unm[250, 0, 0]) and np.isclose(f_unm[250, 0, 0], y1_soma[250])
    # Fsvd is exported as-is without a second unmixing pass (no negative Ch2 copy in Ch1)
    np.testing.assert_allclose(fsvd_got[:, 0, 0], b1_soma)
    # Dendrite Ch2 (G->R) bleedthrough eliminated; Ch1 (glutamate) preserved
    assert float(np.max(np.abs(f_unm[~discard, 1, 1] - b2_dend))) < 2.0
    assert float(np.max(np.abs(f_unm[~discard, 0, 1] - y1_dend[~discard]))) < 2.0

    # 2) Channel-flipped rig (activity_channel=2): physical Ch2 is activity, Ch1 is secondary
    exp_flip = tmp_path / "exp_flip.h5"
    write_summaries(
        exp_flip,
        tmp_path / "pt_flip.h5",
        [pr],
        SiloParams(baseline_source="network", activity_channel=2, unmixing_matrix=m).to_matlab(
            num_channels=2, align_hz=80.0
        ),
        n_trials=1,
        num_channels=2,
        activity_channel=2,
    )
    with h5py.File(exp_flip, "r") as f:
        f_flip = np.asarray(f["Path1/user_rois/F"][()])
    assert float(np.max(np.abs(f_flip[ok_both, 1, 0] - b1_soma))) < 2.0
    assert float(np.max(np.abs(f_flip[ok_both, 0, 0] - y2_soma[ok_both]))) < 2.0

    # 3) Empty analyzeHz / empty unmixingMatrix must not crash and leaves user_rois/F raw
    exp_raw = tmp_path / "exp_raw.h5"
    pm_empty = SiloParams(baseline_source="network").to_matlab(num_channels=2, align_hz=80.0)
    pm_empty["analyzeHz"] = np.array([], dtype=np.float64)
    pm_empty["unmixingMatrix"] = np.array([], dtype=np.float64)
    write_summaries(
        exp_raw,
        tmp_path / "pt_raw.h5",
        [pr],
        pm_empty,
        n_trials=1,
        num_channels=2,
        activity_channel=1,
    )
    with h5py.File(exp_raw, "r") as f:
        f_raw = np.asarray(f["Path1/user_rois/F"][()])
    np.testing.assert_allclose(f_raw[ok_both, 0, 0], y1_soma[ok_both])
