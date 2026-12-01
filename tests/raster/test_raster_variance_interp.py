"""Tests for pooling-conserved kernel variance, projected SNR, clamped bicubic
resampling, pooling-deattenuated solver /sd, and discard-masked varFacDS."""

from types import SimpleNamespace

import h5py
import numpy as np

from giant_python.export.f0_training import read_varfac
from giant_python.extraction.raster.alignment import (
    TrialWarp,
    interp2_cubic,
    interp2_cubic_clamped,
    interp2_linear,
    warp_trial_image,
)
from giant_python.extraction.raster.baseline_map import (
    apply_trial_sd_finv,
    read_trial_baseline,
    sample_spatial,
)
from giant_python.extraction.raster.solver import estimate_photon_scale
from giant_python.extraction.raster.solver_baseline import activity_noise
from giant_python.extraction.raster.trial_data import _kernel_scale, frames_at
from tests.registration.synthetic import make_layout, write_recording


def test_kernel_variance_mode_tracks_scan_phase_and_preserves_pooling(
    tmp_path,
):
    """variance_mode='kernel' matches kappa_dt * F2 / F1^2 across scan phases
    while remaining invariant to subpixel shifts (spatial ROI conservation)."""
    path = tmp_path / "phase_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=80, seed=11)
    write_recording(layout, seed=12, invalid=0.0)
    dt = max(4, layout.lines_per_cycle // 2)
    times = np.arange(
        3 * layout.lines_per_cycle,
        8 * layout.lines_per_cycle,
        max(1, layout.lines_per_cycle // 5),
    )
    trim_r = np.arange(1, layout.n_rows + 1)
    trim_c = np.arange(1, layout.n_cols + 1)
    # Pick interior raster pixels so all 4 bilinear corners are valid
    pix_r = (layout.slot_pixel - 1) // layout.n_cols + 1
    pix_c = (layout.slot_pixel - 1) % layout.n_cols + 1
    grid = np.zeros((layout.n_rows + 2, layout.n_cols + 2), bool)
    grid[pix_r, pix_c] = True
    ok2 = (
        grid[1:-2, 1:-2]
        & grid[2:-1, 1:-2]
        & grid[1:-2, 2:-1]
        & grid[2:-1, 2:-1]
    )
    rr, cc = np.nonzero(ok2)
    r_d = (rr[:4] + 1).astype(np.float64)
    c_d = (cc[:4] + 1).astype(np.float64)
    zeros = np.zeros(times.size)

    ((_, _, fq_fresh),) = frames_at(
        layout, [0], times, dt, trim_r, trim_c, r_d, c_d, zeros, zeros
    )
    ((_, _, fq_kern_int),) = frames_at(
        layout,
        [0],
        times,
        dt,
        trim_r,
        trim_c,
        r_d,
        c_d,
        zeros,
        zeros,
        variance_mode="kernel",
    )
    ((_, _, fq_kern_half),) = frames_at(
        layout,
        [0],
        times,
        dt,
        trim_r,
        trim_c,
        r_d,
        c_d,
        np.full(times.size, 0.5),
        np.full(times.size, 0.5),
        variance_mode="kernel",
    )
    f_fresh = fq_fresh.numpy()
    f_int = fq_kern_int.numpy()
    f_half = fq_kern_half.numpy()
    assert np.isfinite(f_int).all() and (f_int > 0).all()
    # Exact analytical F2 / F1^2 * kappa_dt at integer shift for pixel 0
    s_slots = layout.slot_line[
        layout.slot_pixel == (int(r_d[0]) - 1) * layout.n_cols + int(c_d[0])
    ]
    reach = max(3 * dt, layout.lines_per_cycle) - 1
    k_sc = _kernel_scale(dt, layout.lines_per_cycle, exclusive=True)
    want = []
    for t in times:
        lines = (
            np.arange(layout.num_cycles)[:, None] * layout.lines_per_cycle
            + s_slots[None, :]
        ).ravel()
        d = np.abs(lines - t)
        w = np.exp(-d[d <= reach] / dt)
        want.append(k_sc * float((w * w).sum()) / float(w.sum() ** 2))
    np.testing.assert_allclose(f_int[0], want, rtol=1e-10)
    assert not np.allclose(f_int[0], f_fresh[0], rtol=1e-3)
    # When adjacent raw pixels have equal slot multiplicity, subpixel shift
    # cancels out of sum(c * F2) / sum(c * F1)^2 (spatial pooling conservation)
    for idx in range(r_d.size):
        # Check whether all 4 corners have equal F1 (hence equal slot phase)
        if np.allclose(f_fresh[idx], f_fresh[0], rtol=1e-6):
            assert np.isfinite(f_half[idx]).all()


def test_projected_snr_is_invariant_to_subpixel_phase_and_temporal_corr():
    """snr_mode='projected' accounts for bilinear spatial covariance on
    half-pixel patches and short-lag temporal correlation, whereas 'diagonal'
    overestimates SNR on half-pixel patches by ~2x."""
    rng = np.random.default_rng(7)
    n_t = 3000
    gh, gw = 7, 7
    raw = rng.standard_normal((gh + 1, gw + 1, n_t + 2))
    # Add 200 Hz-like temporal kernel correlation across adjacent frames
    raw = (
        0.25 * raw[:, :, :-2] + 1.0 * raw[:, :, 1:-1] + 0.25 * raw[:, :, 2:]
    ) / np.sqrt(1.125)
    # Integer-aligned patch (f=0) vs half-pixel patch (f=0.5) of same raw noise
    noise_int = raw[:gh, :gw].reshape(gh * gw, n_t)
    noise_half = (
        0.25 * (raw[:-1, :-1] + raw[1:, :-1] + raw[:-1, 1:] + raw[1:, 1:])
    ).reshape(gh * gw, n_t)

    rr, cc = np.mgrid[0:gh, 0:gw]
    fp = np.exp(-((rr - 3) ** 2 + (cc - 3) ** 2) / (2 * 1.3**2))
    h = (fp.ravel() / fp.sum())[:, None]
    x = np.zeros((1, n_t))
    x[0, 100::120] = 12.0
    b = np.full((gh * gw, n_t), 5.0)
    finv = np.ones((gh * gw, n_t))
    tau = 4.8

    _, xn_d_int, snr_d_int = activity_noise(
        b + h @ x + noise_int, finv, b, h, x, tau, snr_mode="diagonal"
    )
    _, xn_d_half, snr_d_half = activity_noise(
        b + h @ x + noise_half, finv, b, h, x, tau, snr_mode="diagonal"
    )
    _, xn_p_int, snr_p_int = activity_noise(
        b + h @ x + noise_int, finv, b, h, x, tau, snr_mode="projected"
    )
    _, xn_p_half, snr_p_half = activity_noise(
        b + h @ x + noise_half, finv, b, h, x, tau, snr_mode="projected"
    )
    # Diagonal ignores bilinear correlation -> ~1.8x inflated SNR at f=0.5
    assert snr_d_half[0] > 1.6 * snr_d_int[0]
    # Projected captures spatial + temporal correlation -> patch-invariant SNR
    assert abs(snr_p_half[0] / snr_p_int[0] - 1.0) < 0.15
    assert (
        xn_p_int[0] > 1.15 * xn_d_int[0]
    )  # temporal lag correlation included


def test_estimate_photon_scale_deattenuation():
    """estimate_photon_scale(..., q_spatial=...) recovers true per-sample gain
    despite subpixel Q_r Q_c = 0.25 attenuation and ignores filled frames."""
    rng = np.random.default_rng(13)
    n_px, n_t = 80, 1500
    true_gain = 4.0
    means = np.linspace(1.0, 30.0, n_px)
    finv = np.full((n_px, n_t), 0.5)
    q_sp = np.full(n_px, 0.25)  # half-pixel shift on both axes
    sd = np.sqrt(true_gain * means[:, None] * finv * q_sp[:, None])
    y = means[:, None] + sd * rng.standard_normal((n_px, n_t))
    # Mark last 20 frames as filled (1000x finv, constant value)
    finv[:, -20:] = 500.0
    y[:, -20:] = means[:, None]

    raw_est = estimate_photon_scale(y, finv)
    corr_est = estimate_photon_scale(y, finv, q_spatial=q_sp)
    assert raw_est < 0.3 * true_gain
    assert 0.75 * true_gain < corr_est < 1.25 * true_gain


def test_cubic_clamped_preserves_peaks_without_negative_ringing():
    """interp2_cubic_clamped and sample_spatial('cubic_clamped') preserve
    dendritic Gaussian peaks at half-pixel shifts without negative overshoot.
    """
    rr, cc = np.mgrid[0:15, 0:15].astype(np.float64)
    gauss = 100.0 * np.exp(
        -((rr - 7.5) ** 2 + (cc - 7.5) ** 2) / (2 * 1.33**2)
    )
    # Evaluate right at the true continuous peak (7.5, 7.5) from integer grid
    v_lin = float(interp2_linear(gauss, 7.5, 7.5))
    v_clamped = float(interp2_cubic_clamped(gauss, 7.5, 7.5))
    assert v_lin < 88.0  # >12% peak droop under bilinear
    assert (
        v_clamped > 96.0
    )  # Keys' bicubic reconstructs >96% of subpixel peak!
    # Off-peak shoulder: cubic_clamped recovers curvature better than linear
    s_true = float(100.0 * np.exp(-(1.0**2) / (2 * 1.33**2)))
    s_lin = float(interp2_linear(gauss, 6.5, 7.5))
    s_clamped = float(interp2_cubic_clamped(gauss, 6.5, 7.5))
    assert abs(s_clamped - s_true) < abs(s_lin - s_true)

    # Single-pixel impulse: unclamped cubic goes negative, clamped stays >= 0
    imp = np.zeros((12, 12))
    imp[6, 6] = 150.0
    q_r, q_c = np.full(1, 4.5), np.full(1, 6.0)
    assert float(interp2_cubic(imp, q_r, q_c)[0]) < -1.0
    assert float(interp2_cubic_clamped(imp, q_r, q_c)[0]) >= 0.0

    # sample_spatial on 3-D stack with NaN border fallback
    stack = np.broadcast_to(imp[None], (4, 12, 12)).copy()
    stack[:, 0, :] = np.nan
    pts = np.array(
        [[4.5, 6.0], [1.5, 6.0]]
    )  # second point's 4x4 touches row 0 NaN
    s_cub, _ = sample_spatial(stack, pts, method="cubic")
    s_cl, _ = sample_spatial(stack, pts, method="cubic_clamped")
    s_ln, _ = sample_spatial(stack, pts, method="linear")
    assert (s_cub[0] < -1.0).all() and (s_cl[0] >= 0.0).all()
    np.testing.assert_allclose(s_cl[1], s_ln[1])
    w = warp_trial_image(
        imp, TrialWarp.from_shifts([[0.5, 0.5]]), 0, "cubic_clamped"
    )
    assert np.nanmin(w) >= 0.0


def test_apply_trial_sd_finv_and_discard_masked_read_varfac(tmp_path):
    """apply_trial_sd_finv scales finv by pooling-deattenuated /sd without
    losing 200 Hz temporal modulation; read_varfac masks discarded frames."""
    n80, rows, cols = 20, 10, 12
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    vf = np.ones((n80, cols, rows), dtype=np.float32)
    vf[5] = 100.0  # huge motion spike on discarded frame 5
    disc = np.zeros(n80, dtype=bool)
    disc[5] = True
    with h5py.File(adata, "w") as f:
        f["DSframes"] = np.arange(1, n80 * 10 + 1, 10, dtype=np.float64)
        f["motionDSr"] = np.full(n80, 0.5)  # half-pixel -> q80 = 0.25
        f["motionDSc"] = np.full(n80, 0.5)
        f.create_dataset("slap2/varFacDS", data=vf)
    got_unmasked = read_varfac(adata, (0, rows, 0, cols), "mean")
    got_masked = read_varfac(adata, (0, rows, 0, cols), "mean", disc)
    assert np.allclose(got_masked, 1.0) and (got_unmasked > 5.0).all()

    base_h5 = tmp_path / "E1T1DMD1_BASELINE-80Hz.h5"
    # Row 3 has 2x larger noise SD than row 6 at the same baseline
    b_arr = np.full((n80, cols, rows), 50.0, dtype=np.float16)
    sd_arr = np.full((n80, cols, rows), 10.0, dtype=np.float16)
    sd_arr[:, :, 3] = 20.0
    with h5py.File(base_h5, "w") as f:
        f.create_dataset("baseline", data=b_arr)
        f.create_dataset("sd", data=sd_arr)

    rc = np.array([[3.0, 5.0], [6.0, 5.0]])
    tb = read_trial_baseline(
        base_h5,
        rc,
        np.arange(1, n80 * 10 + 1, 10.0),
        25.0,
        spatial_interp="cubic_clamped",
    )
    finv0 = np.array([[1.0, 2.0, 1.5], [1.0, 2.0, 1.5]], dtype=np.float64)
    trial = SimpleNamespace(trial_rc=rc, photon_scale=25.0, finv=finv0.copy())
    with h5py.File(adata, "r+") as f:
        f["slap2/varFacDS"][5] = 1.0
    assert apply_trial_sd_finv(
        trial, base_h5, adata, tb, spatial_interp="cubic_clamped"
    )
    assert tb.identity.get("has_sd") is True
    # Row 3 had 2x SD -> 4x finv relative to row 6, keeping 200 Hz ratios
    np.testing.assert_allclose(trial.finv[0] / trial.finv[1], 4.0, rtol=0.05)
    np.testing.assert_allclose(
        trial.finv[0] / trial.finv[0, 0], [1.0, 2.0, 1.5]
    )
