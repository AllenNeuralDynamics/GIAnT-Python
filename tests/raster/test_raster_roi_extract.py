"""Tests for principled user-ROI extraction (WLS, B-spline F0, Z-drift, OASIS, fixed-time Fsvd)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.extraction.raster.plan import ExtractionPlan, PlanParams
from giant_python.extraction.raster.results import (
    TrialOutcome,
    TrialRecord,
    read_results,
    write_results,
)
from giant_python.extraction.raster.roi_extract import (
    deconvolve_roi_ar1,
    extract_roi_wls,
    extract_user_rois,
    fit_roi_baseline,
)
from giant_python.extraction.raster.summary import PathResult, write_summaries
from giant_python.extraction.raster.trial_data import nansvd, roi_svd_trace
from giant_python.models.params import SiloParams


def test_wls_footprint_downweights_dark_and_noisy_pixels_and_handles_dropout() -> None:
    """Learned non-negative footprint + finv WLS improves SNR and resists pixel dropout."""
    rng = np.random.default_rng(7)
    n_px, n_t = 24, 600
    t = np.arange(n_t) / 200.0
    ca = 60.0 * np.exp(-np.maximum(0.0, t - 1.2) / 0.30) * (t >= 1.2)

    # First 12 pixels are active soma cytoplasm; last 12 are dark nucleus/margin
    true_a = np.zeros(n_px, dtype=np.float64)
    true_a[:12] = 1.0 / 12.0
    px_clean = true_a[:, None] * (1200.0 + 12.0 * ca[None, :])
    # Add realistic shot noise scaled by finv (pixels 8..11 have 10x larger finv)
    finv = np.ones((n_px, n_t), dtype=np.float64)
    finv[8:12, :] = 10.0
    noise = rng.normal(0.0, np.sqrt(finv * np.maximum(px_clean, 25.0)))
    px = (px_clean + noise)[None, :, :]  # (1, n_px, n_t)

    # Drop half the active pixels on frames 260..280 (during the calcium peak!)
    px[:, :6, 260:280] = np.nan

    f_wls, sigma, fp = extract_roi_wls(px, finv, photon_scale=1.0)
    assert fp.shape == (1, n_px)
    # Learned footprint concentrates on active pixels (:12) and ignores dark nucleus (12:)
    assert float(fp[0, :12].sum()) > 0.85
    assert float(fp[0, 12:].sum()) < 0.15
    # Active low-finv (0..7) and high-finv (8..11) pixels share the true physical signal (~1/12),
    # while effective WLS precision weight (fp / finv) strongly down-weights high-finv pixels
    eff_low = float((fp[0, :8] / finv[:8, 0]).mean())
    eff_high = float((fp[0, 8:12] / finv[8:12, 0]).mean())
    assert eff_low > 5.0 * eff_high
    # WLS recovers the true decaying calcium transient across the 50% pixel dropout window
    true_in_drop = float(np.mean(px_clean[:, 262:278].sum(axis=0)))
    in_drop = float(np.nanmean(f_wls[0, 262:278]))
    assert abs(in_drop - true_in_drop) / true_in_drop < 0.15
    # Analytical sigma rises during dropout (fewer active pixels observed)
    assert float(np.nanmean(sigma[0, 262:278])) > float(np.nanmean(sigma[0, 200:240]))


def test_bspline_baseline_z_motion_regression_and_oasis_deconvolution() -> None:
    """Asymmetric B-spline + Z-motion regressor cleans slow drift; OASIS recovers events."""
    rng = np.random.default_rng(11)
    n_t = 1600
    hz = 200.0
    t = np.arange(n_t) / hz
    tau = 0.30

    # True baseline with slow photobleaching + axial Z-drift artifact
    motion_z = 2.0 * np.sin(2.0 * np.pi * t / 4.0)
    f0_true = 500.0 - 20.0 * (t / t[-1]) + 35.0 * motion_z
    # Two distinct calcium events at t=2.0s and t=5.5s
    ca = 180.0 * np.exp(-np.maximum(0.0, t - 2.0) / tau) * (t >= 2.0) + 140.0 * np.exp(
        -np.maximum(0.0, t - 5.5) / tau
    ) * (t >= 5.5)
    sigma = np.full(n_t, 6.0, dtype=np.float64)
    y = f0_true + ca + rng.normal(0.0, sigma)

    f0_no_z, df_no_z, _ = fit_roi_baseline(
        y, sigma, analyze_hz=hz, baseline_window_s=8.0, motion_z=None
    )
    f0_z, df_z, dff_z = fit_roi_baseline(
        y, sigma, analyze_hz=hz, baseline_window_s=8.0, motion_z=motion_z
    )
    # Including motion_z dramatically reduces quiet-epoch error vs true baseline
    quiet = (t < 1.8) | ((t > 3.5) & (t < 5.3))
    err_no_z = float(np.sqrt(np.mean((f0_no_z[quiet] - f0_true[quiet]) ** 2)))
    err_z = float(np.sqrt(np.mean((f0_z[quiet] - f0_true[quiet]) ** 2)))
    assert err_z < 0.35 * err_no_z
    assert np.all(np.isfinite(dff_z[quiet]))

    # OASIS AR(1) deconvolution detects both events near their true onset times with high SNR
    c, s, snr = deconvolve_roi_ar1(df_z, sigma, analyze_hz=hz, tau_s=tau, lam_z=2.0)
    assert snr > 15.0
    assert float(np.max(c[390:420])) > 120.0
    assert float(np.max(c[1090:1120])) > 90.0
    # Quiet pre-event epoch should have negligible deconvolved activity
    assert float(np.mean(c[:300])) < 5.0
    assert float(np.sum(s[395:410])) > 100.0
    assert float(np.sum(s[1095:1110])) > 80.0


def test_nansvd_fixed_time_baseline_avoids_burst_undershoot() -> None:
    """Fixed-time low-quantile baseline in nansvd avoids movmean(T/5) burst absorption."""
    n_px, n_t = 10, 600
    t = np.arange(n_t) / 200.0
    # Sustained 1.5s burst (half the trial's T/5 = 0.6s window!)
    burst = 100.0 * ((t >= 1.0) & (t <= 2.2)).astype(np.float64)
    d = 50.0 + burst[None, :] + np.linspace(-1.0, 1.0, n_px)[:, None]

    _, _, _, bg_legacy = nansvd(d, 3, 10, 0.33)
    _, _, _, bg_fixed = nansvd(d, 3, 10, 0.33, baseline_window_frames=400)
    # Legacy movmean(T/5) absorbs the sustained burst into bg (~150); fixed 20th-pct stays near 50
    assert float(np.nanmean(bg_legacy[:, 300])) > 120.0
    assert abs(float(np.nanmean(bg_fixed[:, 300])) - 50.0) < 5.0

    tr = roi_svd_trace(d, 0.33, baseline_window_frames=400)
    assert abs(float(np.nanmean(tr[300:340])) - 150.0) < 5.0


def test_roi_extract_roundtrip_results_and_summaries(tmp_path: Path) -> None:
    """RoiExtractionResult round-trips through results.h5 and writes user_rois datasets."""
    rng = np.random.default_rng(3)
    n_px, n_t = 16, 400
    t = np.arange(n_t) / 200.0
    ca = 200.0 * np.exp(-np.maximum(0.0, t - 1.0) / 0.25) * (t >= 1.0)
    px = np.stack(
        [
            np.full((n_px, n_t), 20.0) + rng.normal(0.0, 1.0, (n_px, n_t)),
            np.full((n_px, n_t), 40.0) + ca[None, :] / n_px + rng.normal(0.0, 1.0, (n_px, n_t)),
        ],
        axis=0,
    )
    discard = np.zeros(n_t, dtype=bool)
    discard[:10] = True
    ext = extract_user_rois(
        [px],
        [np.ones((n_px, n_t))],
        discard=discard,
        analyze_hz=200.0,
        tau_s=0.03,
        tau2_s=0.25,
        baseline_window_s=4.0,
        photon_scale=1.0,
    )
    assert ext.f_wls.shape == (1, 2, n_t)
    assert ext.snr.shape == (1, 2)
    assert ext.snr[0, 1] > 5.0

    rec = TrialRecord(
        frame_lines=np.arange(1, n_t + 1, dtype=np.int64),
        discard=discard,
        global_f=np.ones((2, n_t)),
        roi_f=np.sum(px, axis=1, keepdims=True).transpose(1, 0, 2),
        roi_fsvd=np.mean(px, axis=1, keepdims=True).transpose(1, 0, 2),
        roi_extracted=ext,
    )
    res_h5 = tmp_path / "res.h5"
    write_results(
        res_h5,
        rec,
        {},
        {
            "container": "c.h5",
            "container_hash": "h",
            "solve_settings": "s",
            "path": 1,
            "trial": 1,
            "n_subproblems": 0,
            "n_pixels": 0,
            "n_sources": 0,
            "photon_scale": 1.0,
            "extracted": 0,
            "activity_channel": 1,
        },
    )
    loaded = read_results(res_h5)
    assert loaded.record.roi_extracted is not None
    np.testing.assert_allclose(loaded.record.roi_extracted.f_wls, ext.f_wls, equal_nan=True)
    np.testing.assert_allclose(loaded.record.roi_extracted.snr, ext.snr, equal_nan=True)

    # Verify write_summaries exports all principled user_rois datasets & per_trial_F0 fallback
    h, w = 4, 4
    sel = np.ones((h, w), dtype=bool)
    shifts = np.zeros((2, 1), dtype=np.float64)
    mean_aligned = np.ones((1, h, w, 2), dtype=np.float64)
    act_aligned = np.ones((1, h, w), dtype=np.float64)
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
        source_rows=np.array([1], dtype=np.int64),
        source_cols=np.array([1], dtype=np.int64),
        source_values=np.ones(1),
        sel=sel,
        source_pixels=[np.arange(h * w)],
        groups=[],
        trial_peaks=[None],
        trial_discard=[None],
    )
    pr = PathResult(
        plan=plan,
        trials=[TrialOutcome(record=loaded.record, activity=None)],
        alignment=[None],
        roi_labels=["soma"],
        roi_masks=[np.ones((h, w), dtype=bool)],
    )
    exp_h5 = tmp_path / "experiment_summary.h5"
    pt_h5 = tmp_path / "per_trial_summary.h5"
    write_summaries(
        exp_h5,
        pt_h5,
        [pr],
        SiloParams(baseline_source="network", roi_extract=True).to_matlab(
            num_channels=2, align_hz=80.0
        ),
        n_trials=1,
        num_channels=2,
        activity_channel=1,
    )
    with h5py.File(exp_h5, "r") as f:
        for ds in ("F_wls", "F0", "dF", "dFF", "dF_denoised", "events", "sigma", "SNR"):
            assert f"Path1/user_rois/{ds}" in f
        assert float(np.asarray(f["Path1/user_rois/SNR"][()]).ravel()[1]) > 5.0
    with h5py.File(pt_h5, "r") as f:
        f0_pt = np.asarray(f["Path1/user_rois/per_trial_F0"][()]).ravel()
        assert np.all(np.isfinite(f0_pt))
        # Per-pixel units: ch1 ~ 20, ch2 ~ 40 (not ROI-summed 320 / 640)
        assert 15.0 < float(f0_pt[0]) < 25.0
        assert 30.0 < float(f0_pt[1]) < 55.0

    # Verify prepare stage_settings and to_matlab serialization for roi_extract
    p_on = SiloParams(baseline_source="network", roi_extract=True, tau2_s=0.35)
    p_off = SiloParams(baseline_source="network", roi_extract=False)
    assert p_on.stage_settings("prepare")["tau2_s"] == 0.35
    assert "tau2_s" not in p_off.stage_settings("prepare")
    assert bool(p_on.to_matlab(num_channels=2, align_hz=80.0).get("roiExtract")) is True
    assert "roiExtract" not in p_off.to_matlab(num_channels=2, align_hz=80.0)
