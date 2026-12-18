"""Tests for physical photon-scale and principled solver upgrades."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from giant_python.cli import build_parser
from giant_python.cli_silo import params_from_args
from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.extraction.raster.baseline_map import (
    noise_law_fit,
    read_trial_baseline,
)
from giant_python.extraction.raster.container import (
    read_container,
    read_subproblem,
    write_container,
)
from giant_python.extraction.raster.plan import (
    ExtractionPlan,
    PlanParams,
    group_sources,
    read_plan,
    write_plan,
)
from giant_python.extraction.raster.solver import (
    SolverOptions,
    assemble_results,
    process_result,
    solve_subproblem,
)
from giant_python.extraction.raster.solver_baseline import (
    activity_noise,
    fit_gain,
    fit_network_gain,
)
from giant_python.extraction.raster.solver_fits import FootprintProblem
from giant_python.extraction.raster.solver_setup import (
    SolverParams,
    Subproblem,
    conv_operator,
    initial_footprints,
    spatial_correlation_ratio,
    temporal_correlation_ratio,
    usable_noise_intercept,
)
from giant_python.extraction.raster.trial_data import (
    TrialData,
    TrialLoadParams,
    finish_pixels,
    measure_trial_photon_scale,
)
from giant_python.io.slap2_raster import RasterLayout
from giant_python.models.params import SiloParams
from giant_python.pipeline.silo_solve import job_params
from giant_python.registration.stats.io import alignment_digest


def test_usable_noise_intercept_and_correlation_ratios() -> None:
    """Check the noise-intercept and correlation-ratio helpers.

    usable_noise_intercept accepts >= 0 finite floats; correlation ratios
    behave monotonically and handle degenerate inputs.
    """
    assert usable_noise_intercept(0.0) == 0.0
    assert usable_noise_intercept(0.05) == 0.05
    assert usable_noise_intercept(-0.01) is None
    assert usable_noise_intercept(float("nan")) is None
    assert usable_noise_intercept(True) is None
    assert usable_noise_intercept(None) is None

    # Reference 200 Hz SLAP2 gives 1.0; higher frame rate increases overlap
    ref = temporal_correlation_ratio(1.0 / (93.57e-6 * 200.0), 4.8, 122)
    assert ref == pytest.approx(1.0, rel=1e-6)
    fast = temporal_correlation_ratio(1.0 / (93.57e-6 * 400.0), 9.6, 122)
    slow = temporal_correlation_ratio(1.0 / (93.57e-6 * 100.0), 2.4, 122)
    assert fast > 1.05 and slow < 0.95
    assert temporal_correlation_ratio(None, 4.8) == 1.0

    rr, cc = np.mgrid[0:9, 0:9]
    rows, cols = rr.ravel(), cc.ravel()
    h_sharp = np.zeros((81, 1))
    h_sharp[40, 0] = 1.0
    h_wide = np.exp(-((rr - 4) ** 2 + (cc - 4) ** 2) / (2 * 2.5**2)).ravel()[:, None]
    h_wide /= h_wide.sum()
    h_zero = np.zeros((81, 1))
    ratios = spatial_correlation_ratio(
        np.hstack([h_sharp, h_wide, h_zero]), rows, cols, sigma_px=1.33
    )
    assert ratios[0] == 1.0  # clamped at hardware pixel-pitch floor 1.0
    assert ratios[1] > 1.02
    assert ratios[2] == 1.0


def test_consistent_subpixel_initial_footprints() -> None:
    """Check that the initial footprints use subpixel cross shifts.

    Subpixel cross shifts the initial footprint continuously and discrete
    g @ hs normalization matches FootprintProblem.footprints.
    """
    sel = np.ones((9, 9), dtype=bool)
    p = SolverParams(valid_kernel=5, consistent_init=True)
    g = conv_operator(sel, p.hfilter)
    rc_int = np.array([[4, 4], [4, 4]])
    # Subproblem requires distinct integer coords, so test single-source shifts
    hs_a, h_a, val_a = initial_footprints(
        sel,
        np.array([[4, 4]]),
        p.sigma_px,
        p.valid_kernel,
        sources_rc_sub=np.array([[4.0, 4.0]]),
        g=g,
    )
    hs_b, h_b, _ = initial_footprints(
        sel,
        np.array([[4, 4]]),
        p.sigma_px,
        p.valid_kernel,
        sources_rc_sub=np.array([[4.4, 4.3]]),
        g=g,
    )
    assert h_a[:, 0].sum() == pytest.approx(1.0)
    assert h_b[:, 0].sum() == pytest.approx(1.0)
    np.testing.assert_allclose(g @ hs_b, h_b, atol=1e-12)
    assert not np.allclose(h_a, h_b)
    assert (~val_a[:, 0]).sum() > 0 and np.all(hs_a[~val_a[:, 0], 0] == 0.0)
    _ = rc_int


def test_footprint_problem_active_support_matches_dense() -> None:
    """Check that active-column slicing matches the dense products.

    Active-column slicing in FootprintProblem matches full-matrix products
    to machine precision.
    """
    rng = np.random.default_rng(7)
    sel = np.ones((12, 12), dtype=bool)
    p = SolverParams(valid_kernel=3)
    g_sp = conv_operator(sel, p.hfilter).toarray()
    n_px = g_sp.shape[0]
    n_t, n_src = 40, 2
    z = torch.as_tensor(rng.uniform(0.5, 3.0, (1, n_px, n_t)))
    b = torch.as_tensor(rng.uniform(0.5, 2.0, (1, n_px, n_t)))
    w = torch.ones((1, n_px, n_t), dtype=torch.float64)
    x = torch.as_tensor(rng.uniform(0.0, 1.5, (1, n_src, n_t)))
    g = torch.as_tensor(g_sp[None], dtype=torch.float64)
    s0 = b + 1.0
    _, _, valid = initial_footprints(sel, np.array([[3, 3], [8, 8]]), p.sigma_px, p.valid_kernel)
    sup_sparse = torch.as_tensor(valid[None], dtype=torch.bool)
    sup_all = torch.ones_like(sup_sparse)
    hs = torch.zeros((1, n_px, n_src), dtype=torch.float64)
    hs[0, valid[:, 0], 0] = 0.2
    hs[0, valid[:, 1], 1] = 0.2

    prob_act = FootprintProblem(z, x, b, g, w, sup_sparse, s0=s0)
    prob_full = FootprintProblem(z, x, b, g, w, sup_all, s0=s0)
    assert prob_act._act_idx is not None and prob_full._act_idx is None
    f1, gr1 = prob_act.value_grad(hs)
    f2, gr2 = prob_full.value_grad(hs)
    torch.testing.assert_close(f1, f2, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(gr1[:, valid[:, 0], 0], gr2[:, valid[:, 0], 0])
    torch.testing.assert_close(
        prob_act.hess_diag()[:, valid[:, 0], 0],
        prob_full.hess_diag()[:, valid[:, 0], 0],
    )
    v = torch.zeros_like(hs)
    v[:, valid[:, 0], 0] = 0.1
    torch.testing.assert_close(
        prob_act.hess_mult(v)[:, valid[:, 0], 0],
        prob_full.hess_mult(v)[:, valid[:, 0], 0],
    )


def test_measure_trial_photon_scale_from_raw_and_regstats(tmp_path: Path) -> None:
    """Check that the photon scale is measured from raw data and REGSTATS.

    measure_trial_photon_scale recovers compound-Poisson g2 and pulse_skew
    despite slow baseline drift, and prefers verified REGSTATS when present.
    """
    rng = np.random.default_rng(42)
    n_slots, n_cycles = 64, 120
    dat = tmp_path / "test_DMD1-TRIAL000001.dat"
    # Exponentially distributed single-photon pulses: E[A]=65, E[A^2]/E[A]=130,
    # E[A^3]/E[A] = 6 * 65^2 -> g3 / g2^2 = 6 * 65^2 / 130^2 = 1.50
    scale_exp = 65.0
    lam_base = 2.0 + 0.8 * np.sin(np.linspace(0, 4 * np.pi, n_cycles))[None, :]
    counts = np.zeros((n_slots, n_cycles), dtype=np.int16)
    for s in range(n_slots):
        for c in range(n_cycles):
            n_ph = rng.poisson(lam_base[0, c])
            amp = rng.exponential(scale_exp, size=n_ph).sum() if n_ph else 0.0
            counts[s, c] = int(round(amp))
    # Interleaved [cycle, slot] int16 raw binary (8 lines x 8 samples/line)
    counts.T.astype("<i2").tofile(dat)
    layout = RasterLayout(
        files=(str(dat),),
        file_cycles=np.array([n_cycles]),
        file_offset_words=np.array([0]),
        words_per_cycle=n_slots,
        lines_per_cycle=8,
        n_rows=8,
        n_cols=8,
        num_channels=1,
        line_period_s=1e-4,
        line_header_bytes=0,
        line_header_words=np.zeros(8, dtype=np.int64),
        row_base=np.arange(0, n_slots, 8, dtype=np.int64),
        n_per_channel=np.full(8, 8, dtype=np.int64),
        line_fast_z=np.ones(8, dtype=np.int64),
        fast_zs=np.array([0.0]),
        slot_line=np.repeat(np.arange(1, 9), 8),
        slot_pos=np.tile(np.arange(8), 8),
        slot_pixel=np.arange(1, n_slots + 1),
    )
    g2, skew = measure_trial_photon_scale(layout, channel=0)
    assert 110.0 < g2 < 150.0
    assert 1.25 < skew < 1.80

    # Verified REGSTATS sidecar takes precedence; mismatched digest is ignored
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    ds_f = np.array([1.0, 11.0, 21.0])
    mr_f = np.zeros(3)
    mc_f = np.zeros(3)
    with h5py.File(adata, "w") as af:
        af["DSframes"] = ds_f
        af["motionDSr"] = mr_f
        af["motionDSc"] = mc_f
    digest = alignment_digest(ds_f, mr_f, mc_f)
    regstats = tmp_path / "E1T1DMD1_REGSTATS-80Hz.h5"
    with h5py.File(regstats, "w") as f:
        f.attrs["alignment_digest"] = digest
        g = f.create_group("gain")
        g["g2"] = np.array([[128.5, 128.5, 128.5, 128.5]])
        g["g3"] = np.array([[128.5**2 * 1.38] * 4])
        g["n_slots"] = np.array([[10.0, 20.0, 20.0, 10.0]])
    g2_reg, sk_reg = measure_trial_photon_scale(layout, adata, channel=0)
    assert g2_reg == pytest.approx(128.5)
    assert sk_reg == pytest.approx(1.38)
    with h5py.File(regstats, "a") as f:
        f.attrs["alignment_digest"] = "0" * 64
    g2_fb, _ = measure_trial_photon_scale(layout, adata, channel=0)
    assert g2_fb == pytest.approx(g2)
    # Missing alignment_digest attribute is also rejected
    with h5py.File(regstats, "a") as f:
        del f.attrs["alignment_digest"]
    g2_nodig, _ = measure_trial_photon_scale(layout, adata, channel=0)
    assert g2_nodig == pytest.approx(g2)


def test_ch2_outlier_mask_and_container_roundtrip(tmp_path: Path) -> None:
    """Check the Channel-2 outlier fills and the container round trip.

    finish_pixels records Channel-2 <-2 std outlier fills in extra_filled,
    and Container reconstructs finv_ch2 with fill_finv.
    """
    rng = np.random.default_rng(11)
    n_px, n_t = 6, 120
    y = np.ones((2, n_px, n_t), dtype=np.float32)
    y += rng.normal(0.0, 0.03, size=y.shape).astype(np.float32)
    # Inject strong negative Channel-2 artefacts at known frames
    y[1, 2, [30, 31, 70]] = -0.5
    finv = np.ones((n_px, n_t), dtype=np.float32)
    discard = np.zeros(n_t, dtype=bool)
    discard[5] = True
    ch2_extra = np.zeros((1, n_px, n_t), dtype=bool)
    finish_pixels(y, finv, discard, window=40.0, extra_filled=ch2_extra)
    ch2_mask = ch2_extra[0]
    assert ch2_mask[2, 30] and ch2_mask[2, 70] and ch2_mask[0, 5]
    assert not ch2_mask[0, 30]
    assert TrialLoadParams(photon_scale=None).photon_scale is None

    rc_px = np.column_stack([np.arange(n_px), np.zeros(n_px, int)])
    trial = TrialData(
        y=y,
        finv=finv,
        frame_lines=np.arange(1, n_t + 1),
        motion_r=np.zeros(n_t),
        motion_c=np.zeros(n_t),
        discard=discard,
        global_f=np.ones((2, n_t)),
        roi_f=np.zeros((0, 2, n_t)),
        roi_fsvd=np.zeros((0, 2, n_t)),
        pixel_rc=rc_px,
        trial_rc=rc_px.astype(float),
        photon_scale=100.0,
        pulse_skew=1.37,
        dt_lines=53.5,
        lines_per_cycle=122,
        ch2_filled=ch2_mask,
        _fill_finv=1000.0,
    )
    cpath = write_container(
        tmp_path / "c.h5",
        trial,
        np.array([[2, 0]]),
        [np.arange(n_px)],
        [[0]],
        (8, 4),
        sources_rc_sub=np.array([[2.35, 0.15]]),
    )
    c = read_container(cpath)
    sub_mem = c.subproblem(0, SolverParams())
    sub_disk = read_subproblem(cpath, 0, SolverParams())
    for sb in (sub_mem, sub_disk):
        assert sb.pulse_skew == pytest.approx(1.37)
        assert sb.dt_lines == pytest.approx(53.5)
        assert sb.lines_per_cycle == 122
        np.testing.assert_allclose(sb.sources_rc_sub, [[2.35, 0.15]])
        assert sb.finv_ch2[2, 30] > 500.0 * sb.finv[2, 30]
        assert sb.finv_ch2[0, 30] == pytest.approx(sb.finv[0, 30])


def test_plan_persists_subpixel_source_coordinates(tmp_path: Path) -> None:
    """Check that the plan persists the subpixel source coordinates.

    ExtractionPlan writes and reads /sources/rc_sub and propagates it to
    SubproblemGroup.
    """
    sel = np.zeros((10, 10), dtype=bool)
    sel[2:8, 2:8] = True
    rows, cols = np.array([4]), np.array([5])
    rc_sub = np.array([[4.37, 5.22]])
    groups = group_sources(rows, cols, sel, 3, 4, sources_rc_sub=rc_sub)
    plan = ExtractionPlan(
        params=PlanParams(),
        keep_trials=np.array([True]),
        template=np.zeros((10, 10, 1)),
        template_trials=np.array([0]),
        shifts=np.zeros((1, 2)),
        corr=np.array([1.0]),
        corr_thresh=0.5,
        act_valid_pix=sel,
        valid_trials=np.array([0]),
        warp=TrialWarp.from_shifts(np.zeros((1, 2))),
        mean_ims=np.zeros((1, 10, 10, 1)),
        act_ims=np.zeros((1, 10, 10)),
        mean_aligned=np.zeros((1, 10, 10, 1)),
        act_aligned=np.zeros((1, 10, 10)),
        mean_im=np.zeros((10, 10, 1)),
        act_im=np.zeros((10, 10)),
        soma_mask=np.zeros((10, 10), bool),
        px_always_valid=sel,
        seeds=np.array([[10.0, 4.37, 5.22, 1.0]]),
        source_rows=rows,
        source_cols=cols,
        source_values=np.array([10.0]),
        sel=sel,
        source_pixels=[np.arange(int(sel.sum()))],
        groups=groups,
        sources_rc_sub=rc_sub,
    )
    pf = tmp_path / "plan.h5"
    write_plan(pf, plan)
    got = read_plan(pf)
    np.testing.assert_allclose(got.sources_rc_sub, rc_sub)
    expect_sub = rc_sub - np.array([[got.groups[0].row0, got.groups[0].col0]])
    np.testing.assert_allclose(got.groups[0].sources_rc_sub, expect_sub)
    # Legacy plan file without /sources/rc_sub recovers rc_sub from seeds
    with h5py.File(pf, "a") as f:
        del f["sources/rc_sub"]
    got_legacy = read_plan(pf)
    np.testing.assert_allclose(got_legacy.sources_rc_sub, rc_sub)
    np.testing.assert_allclose(got_legacy.groups[0].sources_rc_sub, expect_sub)


def test_dimensionless_photon_scale_invariance() -> None:
    """Check that the solver output is invariant to the photon scale.

    Under variance_model='law', scaling photon_scale (25 vs 133) leaves
    assembled movie-unit traces, F0, footprints, and SNR invariant.
    """
    rng = np.random.default_rng(19)
    sel = np.ones((7, 7), dtype=bool)
    n_px, n_t = int(sel.sum()), 300
    b_counts = np.full((n_px, n_t), 260.0)
    p_net = SiloParams(baseline_source="network").solver_params()
    g_op = conv_operator(sel, p_net.hfilter)
    _, h_true, _ = initial_footprints(
        sel,
        np.array([[3, 3]]),
        p_net.sigma_px,
        p_net.valid_kernel,
        sources_rc_sub=np.array([[3.25, 2.85]]),
        g=g_op,
    )
    ev_counts = np.zeros((1, n_t))
    ev_counts[0, [40, 110, 190, 240]] = [600.0, 1200.0, 900.0, 1500.0]
    x_counts = np.convolve(ev_counts[0], p_net.k, mode="same")[None, :]
    # Compound-Poisson-like counts with true gain g2 = 130 counts/photon
    g2_true = 130.0
    mu_counts = b_counts + h_true @ x_counts
    y_counts = rng.poisson(mu_counts / g2_true) * g2_true
    finv = np.ones((n_px, n_t), dtype=np.float64)
    finv[:, 150:154] = 1000.0  # synthetic motion-discarded gap frames
    y_counts[:, 150:154] = 260.0

    assembled = []
    for ps in (25.0, 130.0):
        sub = Subproblem(
            y=(y_counts[None] / ps).astype(np.float64),
            finv=finv,
            sel=sel,
            sources_rc=np.array([[3, 3]]),
            pixels=np.arange(n_px),
            sources=np.array([0]),
            baseline=(b_counts / ps).astype(np.float64),
            noise_slope=g2_true / ps,
            noise_intercept=0.02 / (ps * ps),
            sources_rc_sub=np.array([[3.25, 2.85]]),
            pulse_skew=1.37,
            dt_lines=53.4,
            lines_per_cycle=122,
        )
        sp = replace(p_net, photon_scale=ps)
        res = solve_subproblem(sub, sp, SolverOptions())
        # Gap frames have zero hallucinated events!
        assert np.all(res.events[0, 0, 150:154] == 0.0)
        tr = assemble_results([sub], [res], n_px, 1, photon_scale=ps)
        assembled.append(tr)

    a25, a130 = assembled
    np.testing.assert_allclose(a25.footprints, a130.footprints, atol=1e-4)
    np.testing.assert_allclose(a25.events, a130.events, rtol=2e-3, atol=0.5)
    np.testing.assert_allclose(a25.ls, a130.ls, rtol=1e-3, atol=0.2)
    np.testing.assert_allclose(a25.f0, a130.f0, rtol=1e-3, atol=0.2)
    np.testing.assert_allclose(a25.snr, a130.snr, rtol=2e-3)


def test_quiet_centering_recovers_small_events_on_active_source() -> None:
    """Check that quiet centering recovers small events on an active source.

    On a source with frequent bursts, lam_center='quiet' prevents upward
    median inflation of lam and recovers small events missed by 'median'.
    """
    rng = np.random.default_rng(23)
    sel = np.ones((7, 7), dtype=bool)
    n_px, n_t = int(sel.sum()), 600
    sp_q = SiloParams(baseline_source="network").solver_params()
    g_op = conv_operator(sel, sp_q.hfilter)
    _, h0, _ = initial_footprints(sel, np.array([[3, 3]]), sp_q.sigma_px, sp_q.valid_kernel, g=g_op)
    b = np.full((n_px, n_t), 3.0)
    ev = np.zeros((1, n_t))
    # Frequent large bursts on ~35% of frames + 4 small probe events
    burst_t = np.arange(20, 420, 10)
    ev[0, burst_t] = 18.0
    probes = [460, 495, 530, 565]
    ev[0, probes] = 3.2
    c = len(sp_q.k) // 2
    x = np.convolve(ev[0], sp_q.k)[c : c + n_t][None, :]
    y = rng.poisson(b + h0 @ x).astype(np.float64)
    sub = Subproblem(
        y=y[None],
        finv=np.ones((n_px, n_t)),
        sel=sel,
        sources_rc=np.array([[3, 3]]),
        baseline=b,
        noise_slope=1.0,
        noise_intercept=1e-4,
        pulse_skew=1.0,
    )
    r_quiet = solve_subproblem(sub, sp_q, SolverOptions())
    r_med = solve_subproblem(sub, replace(sp_q, lam_center="median"), SolverOptions())
    assert r_quiet.info["lam"][0] < r_med.info["lam"][0]
    probe_mass_q = sum(r_quiet.events[0, 0, t - 1 : t + 3].sum() for t in probes)
    probe_mass_m = sum(r_med.events[0, 0, t - 1 : t + 3].sum() for t in probes)
    assert probe_mass_q >= probe_mass_m


def test_bayesian_gain_shrinkage_and_majority_discard_frames() -> None:
    """Check Bayesian gain shrinkage with majority-discarded frames.

    gain_prior_sd shrinks noisy dim-pixel gains toward 1.0 and ignores
    synthetic frames even when >60% of frames are discarded.
    """
    rng = np.random.default_rng(31)
    n_px, n_t = 4, 200
    pred = np.vstack([np.full((2, n_t), 0.02), np.full((2, n_t), 5.0)])  # 2 dim, 2 bright
    true_g = np.array([1.0, 1.0, 1.3, 0.8])[:, None]
    y = rng.poisson(true_g * pred).astype(np.float64)
    finv = np.ones((n_px, n_t))
    # 75% of frames discarded and filled with corrupt values!
    finv[:, 50:] = 1000.0
    y[:, 50:] = 50.0
    h = np.zeros((n_px, 1))
    x = np.zeros((1, n_t))
    s0_var = finv * (pred + 0.05)

    for mode in ("qp", "wls"):
        _, coef_unreg = fit_gain(pred, y, x, h, finv, pred, 0.001, 0.0, mode, s0_var=s0_var)
        _, coef_reg = fit_gain(pred, y, x, h, finv, pred, 0.001, 0.25, mode, s0_var=s0_var)
        # Bright pixels recover true gains (1.3, 0.8), ignoring 70% filled tail
        np.testing.assert_allclose(coef_reg[2:, -1], [1.3, 0.8], atol=0.08)
        # Dim pixels are shrunk closer to 1.0 than unregularized fit
        assert np.max(np.abs(coef_reg[:2, -1] - 1.0)) <= np.max(np.abs(coef_unreg[:2, -1] - 1.0))
    sp = SiloParams(baseline_source="network").solver_params()
    b_fit, info = fit_network_gain(pred, pred, y, x, h, finv, sp, s0_var=s0_var)
    assert b_fit.shape == pred.shape and len(info["gain"]) == n_px


def test_noise_law_fit_and_process_result_ch2_blanking(tmp_path: Path) -> None:
    """Check the noise-law fit and the Channel-2 blanking in process_result.

    noise_law_fit recovers (slope, intercept); process_result blanks all
    channels on discarded frames in principled mode.
    """
    b = np.geomspace(0.05, 10.0, 2000)
    y = 1.15 * b + 0.08
    slope, intercept, method = noise_law_fit(b, y)
    assert method == "bins"
    assert slope == pytest.approx(1.15, rel=0.02)
    assert intercept == pytest.approx(0.08, abs=0.01)

    base_h5 = tmp_path / "b.h5"
    with h5py.File(base_h5, "w") as f:
        f["baseline"] = np.ones((4, 6, 6), dtype=np.float16) * 100.0
    tb = read_trial_baseline(
        base_h5,
        np.array([[2.0, 2.0]]),
        np.array([1.0, 11.0, 21.0, 31.0]),
        25.0,
    )
    assert tb.noise_intercept is None

    # process_result blanks channel 2 events in principled mode
    sub = Subproblem(
        y=np.ones((2, 4, 20)),
        finv=np.ones((4, 20)),
        sel=np.ones((2, 2), bool),
        sources_rc=np.array([[0, 0]]),
        pixels=np.arange(4),
        sources=np.array([0]),
        baseline=np.ones((4, 20)),
    )
    sp_law = SiloParams(baseline_source="network").solver_params()
    res = solve_subproblem(sub, sp_law, SolverOptions())
    res.events[1, 0, 5] = 2.0
    tr = assemble_results([sub], [res], 4, 1, 100.0)
    disc = np.zeros(20, dtype=bool)
    disc[5] = True
    act_law = process_result(tr, sp_law, disc)
    act_leg = process_result(tr, SolverParams(), disc)
    assert np.isnan(act_law.events[1, 0, 5])
    assert act_leg.events[1, 0, 5] == pytest.approx(200.0)


def test_cli_photon_scale_auto_and_legacy_job_compat() -> None:
    """Check the CLI photon-scale option and legacy job compatibility.

    CLI --photon-scale accepts 'auto' and numbers; job_params preserves
    pre-upgrade job files.
    """
    p_auto = params_from_args(build_parser().parse_args(["silo", "t.h5", "--baseline-dir", "b"]))
    assert p_auto.photon_scale == "auto"
    assert p_auto.load_params().photon_scale is None
    assert p_auto.solver_params().photon_scale is None
    pm = p_auto.to_matlab(2, 80.0, photon_scale=132.5)
    assert pm["photonScale"] == 132.5 and pm["photonScaleMode"] == "auto"

    p_num = params_from_args(
        build_parser().parse_args(["silo", "t.h5", "--baseline-dir", "b", "--photon-scale", "25"])
    )
    assert p_num.photon_scale == 25.0
    assert "photonScaleMode" not in p_num.to_matlab(2, 80.0)

    # Legacy job dict missing all new fields resolves to pre-upgrade defaults
    legacy_dict = {
        k: v
        for k, v in asdict(SiloParams(baseline_source="network")).items()
        if k
        not in (
            "photon_scale",
            "variance_model",
            "lam_per_frame",
            "lam_center",
            "lam_skew",
            "lam_corr_mode",
            "gain_prior_sd",
            "gain_fit_mode",
            "skip_activity_floor",
            "gain_full_activity",
            "consistent_init",
            "ls_mode",
            "debias_support",
        )
    }
    restored = job_params({"params": legacy_dict})
    assert restored.photon_scale == 25.0
    assert restored.variance_model == "legacy"
    assert restored.ls_mode == "ols"
    assert restored.gain_full_activity is False


def test_activity_noise_pixel_var_stabilizer_and_wls_return() -> None:
    """Check the pixel_var stabilizer and the WLS return of activity_noise.

    activity_noise stabilizes degenerate pixel residuals via pixel_var and
    returns gap-masked WLS traces when return_wls=True, even with 80% fills.
    """
    y = np.ones((4, 50), dtype=np.float64) * 2.0
    b = np.ones((4, 50), dtype=np.float64) * 1.5  # observed residuals > 0!
    finv = np.ones((4, 50), dtype=np.float64)
    # 80% filled frames with negative synthetic residuals (-10)
    finv[:, 10:] = 1000.0
    y[:, 10:] = -8.5
    h = np.full((4, 1), 0.25)
    x = np.zeros((1, 50))
    pvar = np.full(4, 0.2)
    rv, xn, snr, (z_wls, obs) = activity_noise(
        y, finv, b, h, x, 4.8, "projected", pixel_var=pvar, return_wls=True
    )
    np.testing.assert_allclose(rv, pvar)
    assert np.isfinite(xn).all() and np.isfinite(snr).all()
    assert obs.shape == (1, 50) and z_wls.shape == (1, 50)


def test_review_regressions_hashes_prior_var_and_collect_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the regressions found in review.

    Regression checks for review findings: NaN-safe _pixel_prior_var,
    lazy ch2 fill inference, REGSTATS in _prepare_hash, needs_noise_law,
    unconditional lam_per_frame solve hash, and shard-safe photonScale.
    """
    from types import SimpleNamespace

    from giant_python.extraction.raster import container as cont_mod
    from giant_python.extraction.raster.solver import _pixel_prior_var
    from giant_python.pipeline import silo, silo_collect

    # 1. _pixel_prior_var uses nanmedian when excluded frames are present
    finv = np.full((2, 20), 3.5)
    finv[:, 18:] = 5000.0
    b = np.full((2, 20), 2.0)
    pv = _pixel_prior_var(finv, b, 1.0, 0.0)
    np.testing.assert_allclose(pv, 3.5 * 2.0)

    # 2. Container.subproblem skips _infer_fill_finv when ch2_filled is None
    calls = []
    orig_infer = cont_mod._infer_fill_finv
    monkeypatch.setattr(
        cont_mod,
        "_infer_fill_finv",
        lambda x: calls.append(1) or orig_infer(x),
    )
    rc_px = np.array([[0, 0], [1, 0]])
    td = TrialData(
        y=np.ones((1, 2, 10), np.float32),
        finv=np.ones((2, 10), np.float32),
        frame_lines=np.arange(1, 11),
        motion_r=np.zeros(10),
        motion_c=np.zeros(10),
        discard=np.zeros(10, bool),
        global_f=np.ones((1, 10)),
        roi_f=np.zeros((0, 1, 10)),
        roi_fsvd=np.zeros((0, 1, 10)),
        pixel_rc=rc_px,
        trial_rc=rc_px.astype(float),
        photon_scale=100.0,
    )
    cp = write_container(
        tmp_path / "single.h5",
        td,
        np.array([[0, 0]]),
        [np.arange(2)],
        [[0]],
        (2, 2),
    )
    c_loaded = read_container(cp)
    c_loaded.subproblem(0, SolverParams())
    assert calls == []

    # 3. variance_model='law' requests and hashes noise law even when
    # lam_level='measured' or lam_z=0; lam_per_frame hashes independently
    n = SiloParams(baseline_source="network")
    meas = replace(n, lam_level="measured")
    off = SiloParams(baseline_source="network", lam_z=0.0)
    assert meas.needs_noise_law and off.needs_noise_law
    assert meas.stage_settings("prepare")["variance_model"] == "law"
    assert off.stage_settings("prepare")["variance_model"] == "law"
    assert off.stage_settings("prepare")["motion_thresh"] == off.motion_thresh
    assert off.stage_settings("solve")["lam_per_frame"] is True
    assert "lam_per_frame" not in replace(off, lam_per_frame=False).stage_settings("solve")
    with pytest.raises(ValueError, match="solver_sd"):
        SiloParams(baseline_source="network", solver_sd=True, variance_model="law")

    # 4. _measured_photon_scale counts once per validated trial-path
    f_a1 = tmp_path / "a_s0.h5"
    f_a2 = tmp_path / "a_s1.h5"
    f_b = tmp_path / "b.h5"
    f_unext = tmp_path / "unext.h5"
    for fp, val, ext in (
        (f_a1, 100.0, 1),
        (f_a2, 100.0, 1),
        (f_b, 140.0, 1),
        (f_unext, 999.0, 0),
    ):
        with h5py.File(fp, "w") as h:
            h.attrs["photon_scale"] = val
            h.attrs["extracted"] = ext
    res_list = [
        SimpleNamespace(
            trials=[
                SimpleNamespace(files=[f_a1, f_a2]),
                None,
                SimpleNamespace(files=[f_b]),
                SimpleNamespace(files=[f_unext]),
            ]
        )
    ]
    # Shards of trial A count once (median of [100, 140] == 120, not 100!)
    assert silo_collect._measured_photon_scale(res_list, n) == pytest.approx(120.0)

    # 5. _prepare_hash & regstats_sidecar track verified REGSTATS sidecars,
    # skipping stale digests and selecting verified candidates
    from giant_python.extraction.raster.trial_data import regstats_sidecar
    from giant_python.pipeline.silo_session import SiloSession
    from giant_python.registration.stats.io import alignment_digest

    from .test_raster_silo_stages import make_session

    sess = SiloSession.open(make_session(tmp_path / "sess"))
    ap = sess.alignment(0, 0)
    with h5py.File(ap, "r") as af:
        dig = alignment_digest(
            np.asarray(af["DSframes"], np.float64).ravel(),
            np.asarray(af["motionDSr"], np.float64).ravel(),
            np.asarray(af["motionDSc"], np.float64).ravel(),
        )
    bfile = tmp_path / "E1T1DMD1_BASELINE-80Hz.h5"
    bfile.write_bytes(b"base")
    h0 = silo._prepare_hash(sess, n, "ph", 0, 0, bfile)
    rs_stale = ap.with_name("E1T1DMD1_REGSTATS-80Hz.h5")
    with h5py.File(rs_stale, "w") as sf:
        sf.attrs["alignment_digest"] = "stale-digest"
    assert regstats_sidecar(ap) is None
    assert silo._prepare_hash(sess, n, "ph", 0, 0, bfile) == h0
    rs_incomplete = ap.with_name("E1T1DMD1_REGSTATS-100Hz.h5")
    with h5py.File(rs_incomplete, "w") as sf:
        sf.attrs["alignment_digest"] = dig
        sf.create_group("gain")["g2"] = np.full(8, 128.0)
    # Missing g3/n_slots -> ignored by both _read_regstats_gain & _prepare_hash
    assert regstats_sidecar(ap, channel=0) is None
    assert silo._prepare_hash(sess, n, "ph", 0, 0, bfile) == h0
    rs_valid = ap.with_name("E1T1DMD1_REGSTATS-200Hz.h5")
    with h5py.File(rs_valid, "w") as sf:
        sf.attrs["alignment_digest"] = dig
        grp = sf.create_group("gain")
        grp["g2"] = np.full(8, 128.0)
        grp["g3"] = np.full(8, 128.0 * 128.0 * 1.35)
        grp["n_slots"] = np.full(8, 50)
    assert regstats_sidecar(ap, channel=0) == rs_valid
    assert regstats_sidecar(ap, channel=1) is None
    h1 = silo._prepare_hash(sess, n, "ph", 0, 0, bfile)
    with h5py.File(rs_valid, "a") as sf:
        sf["extra"] = np.arange(10)
    h2 = silo._prepare_hash(sess, n, "ph", 0, 0, bfile)
    assert len({h0, h1, h2}) == 3

    # 6. Off-raster pixel (100% fill_finv) is excluded from WLS and SNR,
    # and params_from_matlab handles photonScale = NaN
    from giant_python.extraction.raster.solver_setup import params_from_matlab

    finv_off = np.ones((4, 40), dtype=np.float64)
    finv_off[0, :] = 1000.0  # pixel 0 completely off-raster in this trial
    y_off = np.full((4, 40), 3.0)
    y_off[0, :] = 0.0
    b_off = np.full((4, 40), 3.0)
    b_off[0, :] = 0.01
    h_off = np.array([[0.05], [0.35], [0.35], [0.25]])
    y_off[1:, 20] += 10.0 * h_off[1:, 0]
    pvar_off = np.full(4, 3.0)
    rv_o, _, _, (z_o, _) = activity_noise(
        y_off,
        finv_off,
        b_off,
        h_off,
        np.zeros((1, 40)),
        4.8,
        "projected",
        pixel_var=pvar_off,
        return_wls=True,
    )
    assert rv_o[0] == pytest.approx(3.0)
    assert z_o[0, 20] == pytest.approx(10.0, rel=1e-2)

    with h5py.File(tmp_path / "params_nan.h5", "w") as f:
        grp = f.create_group("params")
        grp["photonScale"] = np.array([[n.to_matlab(2, 80.0)["photonScale"]]])
        sp_loaded = params_from_matlab(grp)
    assert sp_loaded.photon_scale is None

    # 7. Partial-fill pixel (20% finv=1, 80% finv=1000) gets uninflated ref=1
    # alongside a 100%-observed pixel in _per_frame_wls_traces
    finv_part = np.ones((2, 40), dtype=np.float64)
    finv_part[0, 8:] = 1000.0  # pixel 0: 20% observed, 80% filled
    h_part = np.array([[0.5], [0.5]])
    yb_part = np.zeros((2, 40), dtype=np.float64)
    # On frame 0 (both pixels observed with equal noise), pixel 0 has +2 and
    # pixel 1 has +0 -> equal weights give WLS trace = (2 + 0) / (0.5 + 0.5)
    # = 2.0 (a 5x misnormalized ref_f on pixel 0 would bias it to 3.33!)
    yb_part[0, 0] = 1.0
    yb_part[1, 0] = 0.0
    _, _, _, (z_part, _) = activity_noise(
        yb_part,
        finv_part,
        np.zeros_like(yb_part),
        h_part,
        np.zeros((1, 40)),
        4.8,
        "projected",
        pixel_var=np.ones(2),
        return_wls=True,
    )
    assert z_part[0, 0] == pytest.approx(1.0, rel=1e-6)


def test_fisher_observable_frames_and_dim_gain_scale_invariance() -> None:
    """Check the Fisher-observable frames and dim-gain scale invariance.

    _observable_frames weights coverage by 1 / s0 in law mode, and dim-pixel
    gain fitting + baseline clamping are exact invariants of photon_scale.
    """
    import torch

    from giant_python.extraction.raster.solver import _observable_frames
    from giant_python.extraction.raster.solver_fits import TimeKernel

    # 1. Low-noise pixel (s0 = 1) filled on frames 20:25 while high-noise
    # pixel (s0 = 1e4) stays observed: w-only coverage stays ~50% > 2%, but
    # Fisher coverage (w / s0) drops to ~0.1% < 2% and masks frames 20:25!
    kern_sq = TimeKernel(torch.tensor([1.0], dtype=torch.float64))
    h_t = torch.tensor([[[0.5], [0.5]]], dtype=torch.float64)
    w_t = torch.ones((1, 2, 60), dtype=torch.float64)
    w_t[0, 0, 20:25] = 1e-3  # low-noise pixel filled
    s0_t = torch.ones((1, 2, 60), dtype=torch.float64)
    s0_t[0, 1, :] = 1e4  # high-noise pixel
    obs_no_s0 = _observable_frames(kern_sq, h_t, w_t)
    obs_fisher = _observable_frames(kern_sq, h_t, w_t, s0_t)
    assert bool(obs_no_s0[0, 0, 22]) is True
    assert bool(obs_fisher[0, 0, 22]) is False

    # 2. Dim pixels (0.05..8.0 raw counts, crossing legacy 0.25 and 1.30 count
    # clamps!) + active source with gain/gain_shared and qp/wls produce
    # identical raw-count baselines, gains, events, and F0 at ps=25 vs ps=130
    rng = np.random.default_rng(77)
    sel = np.ones((7, 7), dtype=bool)
    n_px, n_t = int(sel.sum()), 240
    p_base = SiloParams(
        baseline_source="network", baseline_mode="gain", gain_fit_mode="qp"
    ).solver_params()
    g_op = conv_operator(sel, p_base.hfilter)
    _, h_true, _ = initial_footprints(
        sel, np.array([[3, 3]]), p_base.sigma_px, p_base.valid_kernel, g=g_op
    )
    b_raw = np.linspace(0.05, 8.0, n_px)[:, None] * np.ones((1, n_t))
    ev_raw = np.zeros((1, n_t))
    # Include a >80x dF/F0 burst at frame 210 to verify baseline Fisher
    # coverage (w / s0_b) never masks giant bursts at outer >= 2!
    ev_raw[0, [40, 100, 160, 210]] = [500.0, 900.0, 700.0, 45000.0]
    x_raw = np.convolve(ev_raw[0], p_base.k, mode="same")[None, :]
    g2_true = 130.0
    shared_mod = 1.0 + 0.15 * np.sin(np.linspace(0.0, 4.0 * np.pi, n_t))
    y_raw = (
        rng.poisson(np.maximum(1.2 * b_raw * shared_mod + h_true @ x_raw, 0.0) / g2_true) * g2_true
    )
    finv = np.ones((n_px, n_t), dtype=np.float64)

    for bmode, gmode in (
        ("gain", "qp"),
        ("gain", "wls"),
        ("gain_shared", "qp"),
    ):
        outs = []
        for ps in (25.0, 130.0):
            sub = Subproblem(
                y=(y_raw[None] / ps).astype(np.float64),
                finv=finv,
                sel=sel,
                sources_rc=np.array([[3, 3]]),
                pixels=np.arange(n_px),
                sources=np.array([0]),
                baseline=(b_raw / ps).astype(np.float64),
                noise_slope=g2_true / ps,
                noise_intercept=0.05 * (g2_true / ps) ** 2,
                pulse_skew=1.35,
            )
            sp = replace(
                p_base,
                photon_scale=ps,
                baseline_mode=bmode,
                gain_fit_mode=gmode,
            )
            res = solve_subproblem(sub, sp, SolverOptions(keep_baseline=True))
            tr = assemble_results([sub], [res], n_px, 1, photon_scale=ps)
            outs.append((res, tr, ps))
        (r25, t25, _), (r130, t130, _) = outs
        np.testing.assert_allclose(
            r25.info["baseline_step"]["gain"],
            r130.info["baseline_step"]["gain"],
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            r25.baseline[0] * 25.0,
            r130.baseline[0] * 130.0,
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(t25.f0, t130.f0, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(t25.events, t130.events, rtol=2e-3, atol=0.5)
        # Giant >80x dF/F0 burst at frame 210 is preserved (not masked out!)
        assert t130.events[0, 0, 209:212].sum() > 25000.0
