"""Unit and end-to-end tests for Phase 2 unmixing and Phase 3 channel-2 upgrades."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from giant_python.extraction.raster.solver import SolverOptions, solve_subproblems
from giant_python.extraction.raster.solver_baseline import (
    fit_ch2_bspline_baseline,
    shared_relative_drift,
)
from giant_python.extraction.raster.solver_setup import SolverParams, Subproblem, temporal_kernel
from giant_python.numerics.unmixing import (
    deflate_sd_80hz,
    inflate_sd_80hz,
    invert_mixing_matrix,
    preclean_activity_movie_80hz,
    propagate_unmixed_variance,
    quiet_level_80hz,
    subtracted_noise_var_80hz,
    unmix_dynamic_pair,
    unmix_traces_1d,
)


def test_dynamic_unmixing_preserves_static_lipofuscin_and_propagates_variance() -> None:
    """Dynamic unmixing removes bleedthrough exactly while keeping static baselines positive."""
    m = np.array([[1.0, 0.10], [0.07, 1.0]], dtype=np.float64)
    w = invert_mixing_matrix(m)
    np.testing.assert_allclose(w @ m, np.eye(2), atol=1e-12)

    t = np.arange(400) / 80.0
    f_g = 120.0 * np.exp(-np.maximum(0.0, t - 1.0) / 0.03) * (t >= 1.0)
    f_r = 300.0 * np.exp(-np.maximum(0.0, t - 2.5) / 0.35) * (t >= 2.5)
    # Bright static lipofuscin in Ch2 (would drive raw M^{-1} Y negative on Ch1!)
    b1 = np.full_like(t, 20.0)
    b2 = np.full_like(t, 5000.0)
    y1 = b1 + f_g + m[0, 1] * f_r
    y2 = b2 + m[1, 0] * f_g + f_r

    u1, u2 = unmix_dynamic_pair(y1, y2, b1, b2, m)
    np.testing.assert_allclose(u1 - b1, f_g, atol=1e-10)
    np.testing.assert_allclose(u2 - b2, f_r, atol=1e-10)
    assert np.all(u1 > 0.0)  # baseline preserved, never driven negative by lipofuscin

    v1, v2 = propagate_unmixed_variance(np.array([10.0]), np.array([25.0]), m)
    assert v1[0] == pytest.approx(w[0, 0] ** 2 * 10.0 + w[0, 1] ** 2 * 25.0)
    assert v2[0] == pytest.approx(w[1, 0] ** 2 * 10.0 + w[1, 1] ** 2 * 25.0)

    ut1, ut2 = unmix_traces_1d(y1, y2, m, baseline_window_frames=400)
    assert np.max(np.abs((ut1 - b1) - f_g)) < 1.0
    assert np.max(np.abs((ut2 - b2) - f_r)) < 1.0


def test_preclean_80hz_removes_slow_red_bleedthrough_and_inflates_sd() -> None:
    """80 Hz pre-cleaning removes red calcium bleedthrough before s8_ft without altering F0."""
    hz = 80.0
    n_f, h, w = 800, 10, 10
    alpha = 0.09
    t = np.arange(n_f) / hz
    ca = 400.0 * np.exp(-np.maximum(0.0, t - 4.0) / 0.4) * (t >= 4.0)

    sec = np.full((n_f, h, w), 100.0, dtype=np.float32)
    act = np.full((n_f, h, w), 50.0, dtype=np.float32)
    sec[:, 3:7, 3:7] += ca[:, None, None].astype(np.float32)
    act[:, 3:7, 3:7] += (alpha * ca)[:, None, None].astype(np.float32)
    act[:, 0, 0] = np.nan

    cleaned = preclean_activity_movie_80hz(act, sec, alpha, align_hz=hz)
    assert np.all(np.isnan(cleaned[:, 0, 0]))
    # Bleedthrough spike removed, static baseline ~50 preserved
    assert np.max(np.abs(cleaned[:, 4, 4] - 50.0)) < 1.0

    sd = inflate_sd_80hz(np.full((h, w), 4.0, np.float32), np.full((h, w), 100.0, np.float32), 0.1)
    assert sd[4, 4] == pytest.approx(np.sqrt(16.0 + 1.0), rel=1e-5)


def test_preclean_80hz_keeps_the_level_of_photon_counting_movies() -> None:
    """At a fraction of a photon per sample the static level stays and only transients go."""
    hz, alpha, gain = 80.0, 0.2241, 9.0
    rng = np.random.default_rng(3)
    n_f, h, w = 2400, 24, 24
    t = np.arange(n_f) / hz
    ca = np.zeros(n_f)
    for t0 in (3.0, 9.0, 14.0, 15.0, 22.0, 27.0):
        ca += np.exp(-np.maximum(0.0, t - t0) / 0.5) * (t >= t0)
    level = np.full((h, w), 2.4)  # raw units: 0.27 photons per sample
    level[:, 12:] = 0.8
    red = np.zeros((n_f, h, w))
    red[:, 8:16, 4:20] = 6.0 * ca[:, None, None]
    sec = gain * rng.poisson((level + red) / gain).astype(np.float32)
    act = (5.0 + alpha * red).astype(np.float32)
    # multi-ROI frames: some rows are missing in some frames
    sec[::7, :4] = np.nan
    cleaned = preclean_activity_movie_80hz(act, sec, alpha, align_hz=hz)
    # without red transients: the level within 1% (it was 10% too low)
    still = cleaned[:, :6].mean(axis=(0, 1))
    np.testing.assert_allclose([still[:12].mean(), still[12:].mean()], 5.0, rtol=0.01)
    # with them: the level within 1%, and the transients' time course gone
    trace = cleaned[:, 9:15, 5:19].mean(axis=(1, 2))
    assert trace.mean() == pytest.approx(5.0, rel=0.01)
    assert abs(np.dot(trace - trace.mean(), ca - ca.mean()) / np.var(ca) / n_f) < 0.03 * 6 * alpha
    assert np.all(np.isfinite(cleaned))


def test_quiet_level_does_not_read_the_pixels_own_counts() -> None:
    """Isolated and sparsely measured pixels keep the mean of their samples."""
    movie = np.full((1600, 12, 12), np.nan, dtype=np.float32)
    # one sample per 0.25 s bin, one photon (9) in a quarter of the bins, no neighbour
    movie[::20, 2, 2] = np.where(np.arange(80) % 4 == 0, 9.0, 0.0)
    # a patch measured in every frame, a photon in a tenth of the samples
    rng = np.random.default_rng(1)
    movie[:, 6:11, 6:11] = 9.0 * (rng.random((1600, 5, 5)) < 0.1)
    _, imaged, level = quiet_level_80hz(movie)
    assert imaged.sum() == 26 and level.shape[1] == 26
    full = np.full((level.shape[0], 12, 12), np.nan)
    full[:, imaged] = level
    np.testing.assert_allclose(full[:, 2, 2], 2.25)
    np.testing.assert_allclose(full[:, 6:11, 6:11].mean(axis=(1, 2)), 0.9, rtol=0.03)


def test_quiet_level_with_counts_shared_between_adjacent_pixels() -> None:
    """Bilinear registration spreads a count over 2 x 2 pixels; the level stays the mean."""
    rng = np.random.default_rng(5)
    raw = 9.0 * rng.poisson(0.09, (400, 17, 17)).astype(np.float32)
    rows = 0.5 * (raw[:, 1:] + raw[:, :-1])
    movie = np.full((8000, 16, 16), np.nan, dtype=np.float32)
    movie[::20] = 0.5 * (rows[:, :, 1:] + rows[:, :, :-1])  # one sample per 0.25 s bin
    _, _, level = quiet_level_80hz(movie)
    assert level.mean() / np.nanmean(movie) == pytest.approx(1.0, abs=0.03)
    # the direct neighbours alone would have chosen bins by the pixel's own counts
    _, _, near = quiet_level_80hz(movie, skip_px=1)
    assert near.mean() / np.nanmean(movie) < 0.95


def test_quiet_level_under_a_transient_longer_than_half_the_window() -> None:
    """A transient of 12 of 20 s does not become the level; strips of rows join up."""
    rng = np.random.default_rng(2)
    movie = np.full((1600, 140, 6), np.nan, dtype=np.float32)
    movie[:, 60:70] = 100.0
    movie[320:1280, 60:70] = 200.0
    _, imaged, level = quiet_level_80hz(movie)
    assert np.array_equal(np.flatnonzero(imaged.any(axis=1)), np.arange(60, 70))
    np.testing.assert_allclose(level, 100.0)
    noisy = 9.0 * rng.poisson(np.nan_to_num(movie) / 90.0).astype(np.float32)
    noisy[~np.isfinite(movie)] = np.nan
    _, _, level = quiet_level_80hz(noisy)
    np.testing.assert_allclose(level.mean(axis=1), 10.0, rtol=0.03)


def test_subtracted_noise_is_taken_out_of_sd_again() -> None:
    """The added variance is estimated under red transients and correlated frames."""
    rng = np.random.default_rng(4)
    n_f, gain, alpha = 2000, 9.0, 0.22
    level = np.full((n_f, 12, 12), 40.0)
    level[:, 2:5, 2:5] += 200.0 * (np.arange(n_f) % 400 < 60)[:, None, None]
    # each 80 Hz frame the mean of two samples, one shared with the next frame
    raw = gain * rng.poisson(np.concatenate([level[:1], level]) / gain)
    sec = (0.5 * (raw[1:] + raw[:-1])).astype(np.float32)
    sec[:, 0, 0] = np.nan
    added = subtracted_noise_var_80hz(sec, alpha)
    assert np.isnan(added[0, 0])
    np.testing.assert_allclose(added[6:, 6:], alpha**2 * gain * 40.0 / 2, rtol=0.06)
    np.testing.assert_allclose(added[2:5, 2:5], alpha**2 * gain * 70.0 / 2, rtol=0.08)

    own = np.full((50, 12, 12), 10.0, np.float32) * np.linspace(0.8, 1.2, 50)[:, None, None]
    own_var = np.mean(np.square(own), axis=0)
    seen = own * np.sqrt(1.0 + np.nan_to_num(added) / own_var)
    np.testing.assert_allclose(deflate_sd_80hz(seen, added), own, rtol=1e-3)


def test_subtracted_noise_ignores_transients_of_the_whole_field() -> None:
    """Transients shared by all pixels are not noise; intermittent samples suffice."""
    alpha, n_f = 0.22, 2000
    pulse = 200.0 * (np.arange(n_f) % 400 < 60)[:, None, None]
    level = np.full((n_f, 12, 12), 40.0) + pulse
    np.testing.assert_array_equal(subtracted_noise_var_80hz(level.astype(np.float32), alpha), 0.0)

    rng = np.random.default_rng(6)
    sec = (9.0 * rng.poisson(level / 9.0)).astype(np.float32)
    sec[rng.random(sec.shape) < 0.6] = np.nan  # a sixth of the comparisons is left
    added = subtracted_noise_var_80hz(sec, alpha)
    np.testing.assert_allclose(added.mean(), alpha**2 * 9.0 * 70.0, rtol=0.08)

    sec[1::2] = np.nan
    with pytest.warns(RuntimeWarning, match="not estimated"):
        added = subtracted_noise_var_80hz(sec, alpha, lag_s=0.1125)
    np.testing.assert_array_equal(added, 0.0)


def test_subtracted_noise_of_a_small_dim_sparse_patch() -> None:
    """Few comparisons at 0.09 photons per sample: photon noise is not a transient."""
    sec = np.full((8000, 2, 2), np.nan, dtype=np.float32)
    rng = np.random.default_rng(7)
    added = []
    for _ in range(10):
        sec[::10] = 9.0 * rng.poisson(0.09, (800, 2, 2))
        added.append(subtracted_noise_var_80hz(sec, 0.22).mean())
    np.testing.assert_allclose(np.mean(added), 0.22**2 * 81.0 * 0.09, rtol=0.1)

    # the whole field first, the patch alone afterwards
    sec = np.full((8000, 12, 12), np.nan, dtype=np.float32)
    sec[:4000] = 9.0 * rng.poisson(0.09, (4000, 12, 12))
    sec[4000::10, :2, :2] = 9.0 * rng.poisson(0.09, (400, 2, 2))
    added = subtracted_noise_var_80hz(sec, 0.22).mean()
    np.testing.assert_allclose(added, 0.22**2 * 81.0 * 0.09, rtol=0.1)


def test_subtracted_noise_counts_the_activity_channels_frames() -> None:
    """The variance is the mean over the kept frames in which channel 1 is measured."""
    rng = np.random.default_rng(8)
    level = np.where(np.arange(4000) < 2000, 40.0, 240.0)[:, None, None]
    sec = (9.0 * rng.poisson(level / 9.0, (4000, 8, 8))).astype(np.float32)
    act = np.ones_like(sec)
    act[2000:, :4] = np.nan  # measured in the dim half only
    sec[1000:2000, 4:] = np.nan  # nothing subtracted there
    bad = np.zeros(4000, dtype=bool)
    bad[:500] = True
    act[bad, :4] = np.nan
    added = subtracted_noise_var_80hz(sec, 0.22, bad, act_movie=act) / (0.22**2 * 9.0)
    np.testing.assert_allclose(added[:4].mean(), 40.0, rtol=0.05)
    np.testing.assert_allclose(added[4:].mean(), (500 * 40 + 2000 * 240) / 3500, rtol=0.05)


def test_ch2_bspline_baseline_unbiased_and_tracks_shared_drift() -> None:
    """Penalized B-spline baseline resists calcium bursts and tracks shared Ch1 motion drift."""
    rng = np.random.default_rng(5)
    p = SolverParams(analyze_hz=50.0, baseline_window_ch2_s=10.0)
    n_px, n_t = 4, 1500
    t = np.arange(n_t) / p.analyze_hz

    drift_true = 0.08 * np.sin(2.0 * np.pi * t / 3.0)
    b1 = 100.0 * (1.0 + drift_true)[None, :] * np.ones((n_px, 1))
    drift_est = shared_relative_drift(b1)
    assert drift_est is not None

    b2_true = 40.0 * (1.0 + drift_true)[None, :] * np.ones((n_px, 1))
    ca = np.zeros(n_t, dtype=np.float64)
    for t_spk in (4.0, 9.0, 15.0, 22.0):
        dt = t - t_spk
        pos = dt >= 0
        ca[pos] += 80.0 * np.exp(-dt[pos] / 0.4)
    y2 = b2_true + ca[None, :] + rng.normal(0.0, 1.5, size=(n_px, n_t))
    finv = np.ones((n_px, n_t), dtype=np.float64)

    b2_est = fit_ch2_bspline_baseline(y2, finv, p, shared_drift=drift_est)
    # Should closely track b2_true (including fast 3 s shared drift) without absorbing spikes
    err = float(np.sqrt(np.mean((b2_est - b2_true) ** 2)))
    assert err < 1.5


def test_solver_dual_channel_unmixing_shaft_and_ch2_snr() -> None:
    """2-channel solver unmixes bleedthrough, separates shaft bAP, and reports Ch2 SNR."""
    rng = np.random.default_rng(2026)
    hz = 50.0
    n_t = 600
    h_img, w_img = 15, 15
    sel = np.ones((h_img, w_img), dtype=bool)
    n_px = int(sel.sum())
    sources_rc = np.array([[4, 4], [10, 10]], dtype=np.int64)

    yy, xx = np.indices((h_img, w_img))
    # Build two clean Gaussian spine footprints on the flattened column-major grid
    r_flat = yy.T.ravel()
    c_flat = xx.T.ravel()
    h_true = np.zeros((n_px, 2), dtype=np.float64)
    for j, (sr, sc) in enumerate(sources_rc):
        g = np.exp(-((r_flat - sr) ** 2 + (c_flat - sc) ** 2) / (2.0 * 1.33**2))
        h_true[:, j] = g / g.sum()

    k1 = temporal_kernel(0.04 * hz)
    k2 = temporal_kernel(0.25 * hz)
    # Distinct event times: Ch1 glutamate on source 0; Ch2 spine calcium on source 1;
    # plus a global dendritic bAP (shaft calcium) across all pixels
    s1_true = np.zeros((2, n_t), dtype=np.float64)
    s1_true[0, [80, 200, 320, 440]] = 180.0
    x1_true = np.vstack([np.convolve(s1_true[j], k1, mode="same") for j in range(2)])

    s2_true = np.zeros((2, n_t), dtype=np.float64)
    s2_true[1, [140, 380]] = 200.0
    x2_spine = np.vstack([np.convolve(s2_true[j], k2, mode="same") for j in range(2)])

    s_shaft_true = np.zeros(n_t, dtype=np.float64)
    s_shaft_true[[260, 500]] = 1200.0
    x_shaft = np.convolve(s_shaft_true, k2, mode="same")
    h_shaft = np.full((n_px, 1), 1.0 / n_px, dtype=np.float64)

    b1 = np.full((n_px, n_t), 10.0, dtype=np.float64)
    b2 = np.full((n_px, n_t), 8.0, dtype=np.float64)
    f1 = h_true @ x1_true
    f2 = h_true @ x2_spine + h_shaft @ x_shaft[None, :]

    m = ((1.0, 0.12), (0.10, 1.0))
    y1 = b1 + f1 + m[0][1] * f2 + rng.normal(0.0, 0.25, size=(n_px, n_t))
    y2 = b2 + m[1][0] * f1 + f2 + rng.normal(0.0, 0.25, size=(n_px, n_t))

    sb = Subproblem(
        y=np.stack([y1, y2], axis=0).astype(np.float32),
        finv=np.ones((n_px, n_t), dtype=np.float32),
        sel=sel,
        sources_rc=sources_rc,
        baseline=b1.astype(np.float32),
    )

    p_unmix = SolverParams(
        analyze_hz=hz,
        tau_s=0.04,
        tau2_s=0.25,
        baseline_mode="fixed",
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        lam_z=1.5,
        unmixing_matrix=m,
        ch2_baseline_mode="bspline",
        baseline_window_ch2_s=8.0,
        ch2_fit_shaft=True,
        ch2_shared_drift=False,
    )
    opt = SolverOptions(device="cpu", dtype="float64")
    res = solve_subproblems([sb], p_unmix, opt)[0]

    assert res.snr_ch2 is not None
    assert res.snr_ch2.shape == (2,)
    assert res.shaft_events_ch2 is not None
    assert res.shaft_events_ch2.shape == (n_t,)
    # Shaft events should concentrate at the bAP frames (260, 500)
    bap_mass = float(res.shaft_events_ch2[255:266].sum() + res.shaft_events_ch2[495:506].sum())
    assert bap_mass > 100.0
    # Source 0 had glutamate only (no Ch2 spine calcium): after unmixing, Ch2 LS at source 0
    # during glutamate spikes should be near 0 (not ~0.10 * 180 = 18!)
    ch2_at_glu = float(np.mean(res.ls[1, 0, [80, 200, 320, 440]]))
    assert abs(ch2_at_glu) < 5.0
    # Source 1 had real Ch2 spine calcium: its Ch2 SNR should be clearly higher than source 0's
    assert res.snr_ch2[1] > res.snr_ch2[0] + 1.0


def test_results_roundtrip_ch2_snr_and_shaft_and_param_validation(tmp_path: object) -> None:
    """Results IO persists snr_ch2/shaft traces, and invalid unmix+model variance is rejected."""
    from pathlib import Path

    from giant_python.extraction.raster.results import TrialRecord, read_results, write_results
    from giant_python.extraction.raster.solver import SubproblemResult

    with pytest.raises(ValueError, match="activity_variance='fixed'"):
        SolverParams(
            variance_model="law",
            activity_variance="model",
            unmixing_matrix=((1.0, 0.05), (0.04, 1.0)),
        )

    r = SubproblemResult(
        footprints=np.ones((4, 2)),
        events=np.zeros((2, 2, 10)),
        ls=np.zeros((2, 2, 10)),
        f0=np.ones((2, 2, 10)),
        snr=np.array([5.0, 3.0]),
        snr_ch2=np.array([1.2, 6.4]),
        shaft_events_ch2=np.arange(10, dtype=np.float64),
        shaft_ls_ch2=np.linspace(0.0, 1.0, 10),
    )
    rec = TrialRecord(
        frame_lines=np.arange(1, 11, dtype=np.int64),
        discard=np.zeros(10, dtype=bool),
        global_f=np.ones((2, 10)),
        roi_f=np.zeros((0, 2, 10)),
        roi_fsvd=np.zeros((0, 2, 10)),
    )
    dst = Path(str(tmp_path)) / "res.h5"
    write_results(dst, rec, {0: (np.arange(4), np.arange(2), r)}, {"path": 1, "trial": 1})
    loaded = read_results(dst)
    _, _, r2 = loaded.results[0]
    np.testing.assert_allclose(r2.snr_ch2, r.snr_ch2)
    np.testing.assert_allclose(r2.shaft_events_ch2, r.shaft_events_ch2)
    np.testing.assert_allclose(r2.shaft_ls_ch2, r.shaft_ls_ch2)


def test_silo_params_unmixing_and_spine_structural_prefer_f0() -> None:
    """SiloParams forwards unmixing/Ch2 settings and spine QC supports prefer_f0."""
    from giant_python.models.params import SiloParams
    from giant_python.spine.qc import structural_image

    p_med = SiloParams(baseline_source="median")
    assert p_med.ch2_baseline_mode == "split_freq"
    assert p_med.ch2_fit_shaft is False
    assert p_med.solver_params().ch2_baseline_mode == "split_freq"

    m = ((1.0, 0.05), (0.04, 1.0))
    p_net = SiloParams(baseline_source="network", unmixing_matrix=m)
    assert p_net.ch2_baseline_mode == "bspline"
    assert p_net.ch2_fit_shaft is True
    assert p_net.ch2_shared_drift is True
    sp = p_net.solver_params()
    assert sp.unmixing_matrix == m
    assert sp.ch2_baseline_mode == "bspline"
    assert sp.ch2_fit_shaft is True
    mat = p_net.to_matlab(num_channels=2, align_hz=80.0)
    np.testing.assert_allclose(mat["unmixingMatrix"], np.asarray(m, dtype=np.float64))
    assert mat["unmixingMatrix"].dtype == np.float64

    names = ["mean_ch1", "mean_ch2", "f0_silo_ch1", "f0_silo_ch2"]
    assert structural_image(names, 1) == "mean_ch2"
    assert structural_image(names, 1, prefer_f0=True) == "f0_silo_ch2"


def _photon_frames(rng: np.random.Generator, lam: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """Return photon counts of rate ``lam`` (pixels x frames) pooled into frames by ``kern``.

    Neighbouring frames share samples, as SLAP2's 200 Hz frames do, so their
    noise is correlated.

    Returns
    -------
    np.ndarray
        The pooled counts, of the shape of ``lam``.
    """
    counts = rng.poisson(lam).astype(np.float64)
    pad = kern.size // 2
    out = np.empty_like(counts)
    for i in range(counts.shape[0]):
        out[i] = np.convolve(np.pad(counts[i], pad, mode="reflect"), kern, mode="valid")
    return out


def _donor_transients(rng: np.random.Generator, n_t: int, mean: float) -> np.ndarray:
    """Return channel-2 transients (0.5 per s, decay 30 frames) of the given mean.

    Returns
    -------
    np.ndarray
        The transients, one value per frame.
    """
    x = np.zeros(n_t)
    x[rng.random(n_t) < 0.5 / 200.0] = 1.0
    x = np.convolve(x, np.exp(-np.arange(400) / 30.0))[:n_t]
    return x / max(x.mean(), 1e-12) * mean


def _photon_counting_pair(
    seed: int, donor_activity: float = 0.0
) -> tuple[Subproblem, np.ndarray, np.ndarray]:
    """Return a two-channel subproblem at photon-counting levels and its true events.

    One source in channel 1 (0.4 photons per pixel and frame, events of
    about 8 photons), channel 2 at 0.15 photons per pixel and frame that
    bleeds into channel 1 by 0.3, with transients shared by all pixels whose
    mean is ``donor_activity`` times channel 2's level.

    Returns
    -------
    tuple
        The subproblem, the source's true events and the true channel-1 baseline.
    """
    rng = np.random.default_rng(seed)
    hz, n_t, side = 200.0, 3000, 7
    sel = np.ones((side, side), dtype=bool)
    n_px = side * side
    yy, xx = np.indices((side, side))
    g = np.exp(-((yy.T.ravel() - 3) ** 2 + (xx.T.ravel() - 3) ** 2) / (2.0 * 1.33**2))
    h = g / g.sum()
    k = temporal_kernel(0.024 * hz)
    s = np.zeros(n_t)
    s[rng.choice(np.arange(50, n_t - 50), 60, replace=False)] = rng.uniform(20.0, 60.0, 60)
    x = np.convolve(s, k, mode="same")
    pool = np.exp(-np.abs(np.arange(-4, 5)))
    pool = pool / pool.sum()
    b2 = np.full((n_px, n_t), 0.15)
    b1 = np.full((n_px, n_t), 0.4) + 0.3 * b2
    a2 = _donor_transients(rng, n_t, donor_activity * 0.15)[None, :] if donor_activity else 0.0
    y1 = _photon_frames(rng, b1 + h[:, None] * x[None, :] + 0.3 * a2, pool)
    y2 = _photon_frames(rng, b2 + a2, pool)
    finv = np.full((n_px, n_t), float(pool @ pool))
    sb = Subproblem(
        y=np.stack([y1, y2]),
        finv=finv,
        sel=sel,
        sources_rc=np.array([[3, 3]]),
        baseline=b1,
    )
    return sb, s, b1


def test_unmixing_keeps_event_amplitudes_and_level_at_photon_counting() -> None:
    """Unmixing a dim static channel 2 leaves channel 1's events and level as without it.

    The variance of the activity fit must not follow the data (neighbouring
    frames share its noise) and channel 2's baseline for the unmixing must
    not sit below channel 2's level; either shrinks the fitted events.
    """
    sb, _, _ = _photon_counting_pair(11)
    hz = 200.0
    common = dict(
        analyze_hz=hz,
        tau_s=0.024,
        baseline_mode="gain",
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        lam_z=1.5,
        ch2_baseline_mode="bspline",
        ch2_fit_shaft=False,
        ch2_shared_drift=False,
    )
    opt = SolverOptions(device="cpu", dtype="float64", keep_baseline=True)
    with_unmix = solve_subproblems(
        [sb], SolverParams(**common, unmixing_matrix=((1.0, 0.3), (0.0, 1.0))), opt
    )[0]
    without = solve_subproblems([sb], SolverParams(**common), opt)[0]
    k = np.asarray(SolverParams(**common).k, dtype=np.float64).ravel()
    k = k[np.flatnonzero(k)[0] :]
    for res in (with_unmix, without):
        den = np.convolve(res.events[0, 0], k)[: sb.n_frames]
        ls = res.ls[0, 0]
        ok = np.isfinite(ls)
        slope = float(np.sum(ls[ok] * den[ok]) / np.sum(den[ok] ** 2))
        assert 0.85 < slope < 1.15  # the fitted events carry the data's amplitude
    mass_ratio = with_unmix.events[0, 0].sum() / without.events[0, 0].sum()
    assert 0.9 < mass_ratio < 1.1
    level = np.nanmean(with_unmix.baseline[0]) / np.nanmean(without.baseline[0])
    assert abs(level - 1.0) < 0.01  # channel 1's level is not shifted by the unmixing


def test_gain_step_with_the_whole_activity_keeps_the_baseline_level() -> None:
    """The gain fitted beside the whole activity stays near the true baseline.

    With fitB's activity (above one noise SD per frame) the gain takes in the
    rest of every event and the baseline sits above the data's quiet level.
    """
    common = dict(
        analyze_hz=200.0,
        tau_s=0.024,
        baseline_mode="gain",
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        lam_z=1.5,
        gain_prior_sd=0.25,
        skip_activity_floor=True,
    )
    opt = SolverOptions(device="cpu", dtype="float64", keep_baseline=True)
    for seed in (11, 12):
        sb, _, b1 = _photon_counting_pair(seed)
        one = Subproblem(
            y=sb.y[:1], finv=sb.finv, sel=sb.sel, sources_rc=sb.sources_rc, baseline=b1
        )
        levels = {}
        for full in (False, True):
            res = solve_subproblems([one], SolverParams(**common, gain_full_activity=full), opt)[0]
            levels[full] = float(np.nanmean(res.baseline[0]) / np.mean(b1))
        assert levels[True] < 1.01
        assert levels[True] < levels[False] - 0.004


def test_footprint_step_fits_the_gain_steps_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    """The footprint step fits the same activity as the gain step.

    With ``gain_full_activity`` both get the whole activity: footprints fitted
    against thresholded activity, while the gain leaves every event's whole
    mass in the data, inflate the activity's rescale.
    """
    from giant_python.extraction.raster import solver as solver_mod

    common = dict(
        analyze_hz=200.0,
        tau_s=0.024,
        baseline_mode="gain",
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        lam_z=1.5,
        gain_prior_sd=0.25,
        skip_activity_floor=True,
    )
    opt = SolverOptions(device="cpu", dtype="float64", keep_baseline=True)
    sb, _, b1 = _photon_counting_pair(11)
    one = Subproblem(y=sb.y[:1], finv=sb.finv, sel=sb.sel, sources_rc=sb.sources_rc, baseline=b1)
    real_fit = solver_mod.fit_footprints
    real_step = solver_mod._baseline_step
    mass = {}
    for full in (False, True):
        fp_seen, gain_seen = [], []

        def fp_spy(
            z: torch.Tensor,
            x_t: torch.Tensor,
            *args: object,
            _seen: list = fp_seen,
            **kw: object,
        ) -> object:
            """Record the activity the footprint step is given.

            Returns
            -------
            object
                ``fit_footprints``'s result.
            """
            _seen.append(x_t.detach().cpu().numpy().copy())
            return real_fit(z, x_t, *args, **kw)

        def step_spy(*args: object, _seen: list = gain_seen, **kw: object) -> object:
            """Record the activity the gain step is given.

            Returns
            -------
            object
                ``_baseline_step``'s result.
            """
            _seen.append(np.array(args[2][1], copy=True))
            return real_step(*args, **kw)

        monkeypatch.setattr(solver_mod, "fit_footprints", fp_spy)
        monkeypatch.setattr(solver_mod, "_baseline_step", step_spy)
        solve_subproblems([one], SolverParams(**common, gain_full_activity=full), opt)
        xg = gain_seen[0]
        xf = fp_seen[0][0, : xg.shape[0], : xg.shape[1]]
        np.testing.assert_allclose(xf, xg, rtol=1e-12, atol=1e-12)
        mass[full] = float(xg.sum())
    assert mass[True] > mass[False] > 0.0


def test_batched_unmixing_with_a_zero_diagonal_matches_solo_fits() -> None:
    """Padded pixels keep a positive variance when the inverse's diagonal is 0.

    With a channel-swapping matrix, ``W00`` and ``W11`` are 0; zero-filled
    variance addends gave padded pixels 0/0 weights, and the smaller member of
    a batch lost every event.
    """
    sb, _, b1 = _photon_counting_pair(11)
    side = 7
    idx = np.array([c * side + r for c in range(1, 6) for r in range(1, 6)])
    small = Subproblem(
        y=sb.y[:, idx],
        finv=sb.finv[idx],
        sel=np.ones((5, 5), dtype=bool),
        sources_rc=np.array([[2, 2]]),
        baseline=b1[idx],
    )
    params = SolverParams(
        analyze_hz=200.0,
        tau_s=0.024,
        baseline_mode="gain",
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        lam_z=1.5,
        ch2_baseline_mode="bspline",
        ch2_fit_shaft=False,
        ch2_shared_drift=False,
        unmixing_matrix=((0.0, 1.0), (1.0, 0.0)),
    )
    solo = solve_subproblems([small], params, SolverOptions(device="cpu", dtype="float64"))[0]
    batched = solve_subproblems(
        [sb, small], params, SolverOptions(device="cpu", dtype="float64", batch_bytes=1e10)
    )[1]
    assert np.asarray(solo.events).sum() > 0.0
    np.testing.assert_allclose(batched.events, solo.events, rtol=1e-6, atol=1e-8)


def test_unmixing_baseline_keeps_the_level_and_leaves_out_transients() -> None:
    """Channel 2's baseline for the unmixing sits at its quiet level.

    Single photons are no transients (the sample-wise reweighting fitted
    photon-counting data far below their level) and transients shared by
    the pixels stay out of it (an unweighted fit takes in their mean, which
    the unmixing would leave in channel 1).
    """
    rng = np.random.default_rng(3)
    p = SolverParams(analyze_hz=200.0)
    pool = np.exp(-np.abs(np.arange(-4, 5)))
    pool = pool / pool.sum()
    n_px, n_t = 20, 6000
    finv = np.full((n_px, n_t), float(pool @ pool))
    n_pool = int(round(p.tau2_s * p.analyze_hz))
    for level, act in ((0.03, 0.0), (0.15, 0.0), (5.0, 0.3)):
        lam = np.full((n_px, n_t), level) + _donor_transients(rng, n_t, act * level)[None, :]
        y = _photon_frames(rng, lam, pool)
        b = fit_ch2_bspline_baseline(y, finv, p, min_baseline=1e-6, transient_pool=n_pool)
        assert abs(b.mean() / level - 1.0) < 0.03
        if act == 0.0:
            sample_wise = fit_ch2_bspline_baseline(y, finv, p, min_baseline=1e-6)
            assert sample_wise.mean() / level < 0.8
        else:
            unweighted = fit_ch2_bspline_baseline(y, finv, p, min_baseline=1e-6, n_irls=1)
            assert unweighted.mean() / level > 1.25


def test_unmixing_an_active_donor_keeps_channel_1s_level() -> None:
    """Transients of channel 2 do not move channel 1's fitted level through the unmixing."""
    common = dict(
        analyze_hz=200.0,
        tau_s=0.024,
        baseline_mode="gain",
        variance_model="law",
        ls_mode="wls",
        activity_variance="fixed",
        lam_z=1.5,
        gain_prior_sd=0.25,
        skip_activity_floor=True,
        gain_full_activity=True,
        ch2_baseline_mode="bspline",
        ch2_fit_shaft=False,
        ch2_shared_drift=False,
        unmixing_matrix=((1.0, 0.3), (0.0, 1.0)),
    )
    opt = SolverOptions(device="cpu", dtype="float64", keep_baseline=True)
    levels = {}
    for act in (0.0, 0.3):
        sb, _, b1 = _photon_counting_pair(11, donor_activity=act)
        res = solve_subproblems([sb], SolverParams(**common), opt)[0]
        levels[act] = float(np.nanmean(res.baseline[0]) / np.mean(b1))
    assert abs(levels[0.3] / levels[0.0] - 1.0) < 0.01
