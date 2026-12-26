"""Tests for Step 2 pipeline hooks: SNR_ch2 export, unmixed ROI/global traces, 80 Hz pre-clean."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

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
from giant_python.pipeline.silo_baseline import preclean_movie_file, restore_channel_noise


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


def test_restore_channel_noise(tmp_path: Path) -> None:
    """A baseline of a cleaned movie gets the activity channel's own /sd, once."""
    rng = np.random.default_rng(3)
    n_f, w, h, alpha = 600, 7, 5, 0.3
    data = np.empty((2 * n_f, w, h), np.float32)
    data[0::2] = 9.0 * rng.poisson(60 / 9, (n_f, w, h))
    data[1::2] = 9.0 * rng.poisson(200 / 9, (n_f, w, h))
    data[1::4, 0, 0] = np.nan  # channel 2 missing in half of the frames
    stem = "E1T1DMD1"
    movie, ad = tmp_path / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", tmp_path / f"{stem}_AD.h5"
    with h5py.File(movie, "w") as f:
        f["data"] = data
    with h5py.File(ad, "w") as f:
        f["alignHz"], f["numChannels"] = np.array([80.0]), np.array([2])
        f["recNegErr"] = np.zeros(n_f)
    clean = preclean_movie_file(movie, ad, tmp_path / "clean" / movie.name, alpha_sec_to_act=alpha)
    with h5py.File(clean) as f:
        assert next(iter(f.keys())) == "data"
        added = f["preclean_noise_var"][()]
        seen = np.std(f["data"][0::2], axis=0)
    assert added.shape == (w, h)
    np.testing.assert_allclose(added.ravel()[1:], alpha**2 * 9 * 200, rtol=0.15)
    np.testing.assert_allclose(added[0, 0], alpha**2 * 9 * 200 / 2, rtol=0.15)

    base, out = tmp_path / f"{stem}_BASELINE-80Hz.h5", tmp_path / "own" / f"{stem}_BASELINE-80Hz.h5"
    with h5py.File(base, "w") as f:
        f.attrs["step"] = 7
        f["baseline"] = np.full((n_f, w, h), 60.0, np.float32)
        f.create_dataset(
            "sd", data=np.broadcast_to(seen, (n_f, w, h)), chunks=(256, w, h), compression="gzip"
        )
    restore_channel_noise(base, clean, out)
    with h5py.File(out) as f:
        assert f.attrs["step"] == 7 and np.all(f["baseline"][()] == 60.0)
        np.testing.assert_allclose(np.mean(f["sd"][0]), np.sqrt(9 * 60), rtol=0.03)
    with pytest.raises(ValueError, match="already"):
        restore_channel_noise(out, clean, tmp_path / "twice.h5")
    with pytest.raises(ValueError, match="another file"):
        restore_channel_noise(base, clean, base)
    with pytest.raises(ValueError, match="preclean_noise_var"):
        restore_channel_noise(base, movie, tmp_path / "raw.h5")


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


def test_user_roi_pixel_unmixing_and_check_container() -> None:
    """_Traces unmixes paired ROI pixels in place; check_container validates matrix."""
    from types import SimpleNamespace

    import pytest
    import torch

    from giant_python.extraction.raster.trial_data import _Traces
    from giant_python.models.params import SiloParams
    from giant_python.pipeline.silo_solve import check_container, solve_science

    n_t = 600
    t = np.arange(n_t) / 200.0
    m = ((1.0, 0.22), (0.09, 1.0))

    # Soma ROI: pure secondary calcium burst; Dendrite ROI: pure activity glutamate spike
    f_ca = 400.0 * np.exp(-np.maximum(0.0, t - 1.5) / 0.25) * (t >= 1.5)
    f_glu = 250.0 * np.exp(-np.maximum(0.0, t - 0.8) / 0.04) * (t >= 0.8)
    b1_soma, b2_soma = 120.0, 300.0
    b1_dend, b2_dend = 80.0, 150.0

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
    y2_soma_bad[discard] = 1e6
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

    # Build _Traces stub with 2 ROIs (>64 pixels to exercise multi-batch unmixing)
    # Give pixels spatially varying mean weights and drop half the pixels on frame 320
    # so pixel-level unmixing before _ratio rescaling is exercised.
    n_px = 70
    tr = object.__new__(_Traces)
    w1_px = np.linspace(0.5, 1.5, n_px)
    w2_px = 2.0 - w1_px
    f_ca_bad = f_ca.copy()
    f_ca_bad[discard] = 1e6
    f_ca_bad[250] = np.nan
    px_soma = np.stack(
        [
            w1_px[:, None] * b1_soma + m[0][1] * w2_px[:, None] * f_ca_bad[None, :],
            w2_px[:, None] * (b2_soma + f_ca_bad[None, :]),
        ],
        axis=0,
    )
    px_soma[0, :, discard] = -1e5
    px_soma[0, :, 250] = w1_px * b1_soma  # finite Ch1 while Ch2 is NaN on frame 250
    px_soma[:, :35, 320] = np.nan
    px_dend = np.stack(
        [
            np.tile(y1_dend, (n_px, 1)),
            np.tile(y2_dend, (n_px, 1)),
        ],
        axis=0,
    )
    # Deliberately add uneven bleedthrough bias to the registered reference mean m_soma[:, 0]
    # to verify pixel dropout on frame 320 does NOT jump user_rois/F when unmixed weights are used.
    m_soma_biased = np.column_stack([w1_px * b1_soma + 0.5 * w2_px * b2_soma, w2_px * b2_soma])
    m_dend = np.column_stack([np.full(n_px, b1_dend), np.full(n_px, b2_dend)])
    tr.roi_px = [px_soma, px_dend]
    tr.m_roi = [torch.from_numpy(m_soma_biased), torch.from_numpy(m_dend)]
    tr.sum_roi = [m_soma_biased.sum(axis=0), m_dend.sum(axis=0)]
    tr.roi_f = np.full((2, 2, n_t), np.nan, dtype=np.float64)

    assert tr.unmix_roi_pixels(m, discard=discard, analyze_hz=200.0) is True
    fsvd = tr.roi_fsvd(0.4, discard=discard, exclude_discard_ch01=True)

    # Soma roi_f: Ch1 bleedthrough removed (including 50%-missing-pixel frame 320 without jump)
    sum_b1_soma = float((w1_px * b1_soma).sum())
    assert float(np.max(np.abs(tr.roi_f[0, 0, ok_both] - sum_b1_soma))) < 2.0 * n_px
    # Frame 250 has NaN in Ch2 across all pixels: unmixing marks Ch1 missing (NaN in roi_f & fsvd)
    assert np.isnan(tr.roi_f[0, 0, 250])
    # Soma roi_fsvd: discarded frames and missing-pair frame 250 are NaN; kept frames are clean
    assert np.all(np.isnan(fsvd[0, 0, discard]))
    assert np.isnan(fsvd[0, 0, 250])
    ok_fsvd = ok_both & (np.arange(n_t) != 320)
    assert float(np.max(np.abs(fsvd[0, 0, ok_fsvd] - b1_soma))) < 3.0
    # Dendrite roi_f & roi_fsvd: G->R bleedthrough removed from Ch2, Ch1 glutamate preserved
    assert float(np.max(np.abs(tr.roi_f[1, 1, ~discard] - n_px * b2_dend))) < 2.0 * n_px
    assert float(np.max(np.abs(fsvd[1, 1, ~discard] - b2_dend))) < 2.0
    assert float(np.max(np.abs(fsvd[1, 0, ~discard] - y1_dend[~discard]))) < 2.0

    # Single-channel ROI with configured matrix must remain completely untouched
    tr_1ch = object.__new__(_Traces)
    px_1ch = np.tile(y1_dend, (1, 8, 1))
    tr_1ch.roi_px = [px_1ch.copy()]
    tr_1ch.m_roi = [torch.ones((8, 1), dtype=torch.float64)]
    tr_1ch.sum_roi = [np.array([8.0])]
    tr_1ch.roi_f = np.full((1, 1, n_t), np.nan, dtype=np.float64)
    assert tr_1ch.unmix_roi_pixels(m, discard=discard, analyze_hz=200.0) is False
    fsvd_1ch_a = tr_1ch.roi_fsvd(0.4, discard=discard, exclude_discard_ch01=False)
    fsvd_1ch_b = tr_1ch.roi_fsvd(0.4, discard=discard, exclude_discard_ch01=True)
    np.testing.assert_allclose(fsvd_1ch_a, fsvd_1ch_b, equal_nan=True)

    # Bidirectional check_container validation & solve_science distinction
    p_unm = SiloParams(baseline_source="network", unmixing_matrix=m)
    p_unm_ch2 = SiloParams(baseline_source="network", activity_channel=2, unmixing_matrix=m)
    p_eye = SiloParams(baseline_source="network", unmixing_matrix=((1.0, 0.0), (0.0, 1.0)))
    p_near_eye = SiloParams(
        baseline_source="network", unmixing_matrix=((1.000005, 0.0), (0.0, 1.0))
    )
    p_raw = SiloParams(baseline_source="network")
    assert solve_science(p_unm) != solve_science(p_raw)
    assert solve_science(p_unm) != solve_science(p_unm_ch2)
    assert "unmixing_matrix" not in p_eye.stage_settings("prepare")
    assert p_eye.load_params().unmixing_matrix is None
    assert "unmixing_matrix" in p_near_eye.stage_settings("prepare")
    assert p_near_eye.load_params().unmixing_matrix is not None

    def _cont(prep_m: object, act_ch: int | None = 1, n_rois: int = 1) -> SimpleNamespace:
        """Build a minimal container stub with prepare metadata.

        Returns
        -------
        SimpleNamespace
            Container stub for ``check_container``.
        """
        prep: dict[str, object] = {"unmixing_matrix": prep_m}
        if act_ch is not None:
            prep["activity_channel"] = act_ch
        return SimpleNamespace(
            params={
                "baseline_source": "network",
                "valid_kernel": 5,
                "prepare": prep,
            },
            baseline_filled=True,
            roi_f=np.zeros((n_rois, 2, 10)),
        )

    check_container(_cont([list(r) for r in m]), p_unm, "c.h5")
    check_container(_cont(None), p_raw, "c.h5")
    check_container(_cont(None), p_eye, "c.h5")
    # Container with 0 user ROIs is accepted without re-preparing when unmixing is toggled,
    # while channel order is still validated
    check_container(_cont(None, n_rois=0), p_unm, "c.h5")
    with pytest.raises(ValueError, match="activity_channel"):
        check_container(_cont(None, act_ch=2, n_rois=0), p_unm, "c.h5")
    with pytest.raises(ValueError, match="unmixing_matrix"):
        check_container(_cont(None), p_unm, "c.h5")
    with pytest.raises(ValueError, match="unmixing_matrix"):
        check_container(_cont([[1.0, 0.22 + 1e-13], [0.09, 1.0]]), p_unm, "c.h5")
    with pytest.raises(ValueError, match="activity_channel"):
        check_container(_cont([list(r) for r in m], act_ch=2), p_unm, "c.h5")
    with pytest.raises(ValueError, match="activity_channel"):
        check_container(_cont([list(r) for r in m], act_ch=None), p_unm, "c.h5")
    with pytest.raises(ValueError, match="unmixing disabled"):
        check_container(_cont([list(r) for r in m]), p_raw, "c.h5")
