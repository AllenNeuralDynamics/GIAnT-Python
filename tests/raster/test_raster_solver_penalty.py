"""Tests of the calibrated event penalty (``lam_z``) and of the activity
fit with its variance held (``activity_variance='fixed'``)."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from giant_python.extraction.raster import solver
from giant_python.extraction.raster.solver import (
    SolverOptions,
    conv_same,
    solve_subproblem,
)
from giant_python.extraction.raster.solver_fits import (
    ActivityProblem,
    fit_activity,
)
from giant_python.extraction.raster.solver_setup import (
    LAM_Z_MAX,
    SolverParams,
    Subproblem,
)
from giant_python.models.params import SiloParams

SUBPROBLEM = Path(__file__).parent / "data" / "matlab_solver_subproblem.h5"
PARAMS = SolverParams(valid_kernel=3)
CALIBRATED = replace(PARAMS, lam_z=2.0, activity_variance="fixed")


@pytest.fixture(scope="module")
def sub():
    """A real two-source subproblem."""
    with h5py.File(SUBPROBLEM, "r") as f:
        return Subproblem(
            y=f["in/y"][()].astype(np.float64),
            finv=f["in/finv"][()].astype(np.float64),
            sel=f["in/sel"][()].astype(bool),
            sources_rc=f["in/sources_rc"][()],
        )


def _problem(lam, s0=None, seed=0):
    """A small random activity problem (one member, two sources)."""
    g = torch.Generator().manual_seed(seed)
    z = torch.rand((1, 6, 40), generator=g, dtype=torch.float64) + 1
    h = torch.rand((1, 6, 2), generator=g, dtype=torch.float64)
    h = h / h.sum(1, keepdim=True)
    b = torch.ones((1, 6, 40), dtype=torch.float64)
    w = torch.rand((1, 6, 40), generator=g, dtype=torch.float64) + 0.5
    k = torch.tensor([0.0, 0.0, 0.5, 0.3, 0.2], dtype=torch.float64)
    s = torch.rand((1, 2, 40), generator=g, dtype=torch.float64)
    return ActivityProblem(z, h, b, k, w, lam, s0), s


def test_a_penalty_per_source_equals_the_scalar_when_constant():
    """A tensor of one value gives the scalar penalty's loss and gradient;
    different values add each source's own penalty to its gradient."""
    scalar, s = _problem(0.7)
    same, _ = _problem(torch.full((1, 2, 1), 0.7, dtype=torch.float64))
    f0, g0 = scalar.value_grad(s)
    f1, g1 = same.value_grad(s)
    np.testing.assert_allclose(f1.numpy(), f0.numpy(), rtol=1e-12)
    np.testing.assert_allclose(g1.numpy(), g0.numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        same.value(s).numpy(), scalar.value(s).numpy(), rtol=1e-12
    )
    lam = torch.tensor([[[0.2], [1.5]]], dtype=torch.float64)
    per_source, _ = _problem(lam)
    none, _ = _problem(0.0)
    _, g = per_source.value_grad(s)
    _, g_none = none.value_grad(s)
    np.testing.assert_allclose(
        (g - g_none).numpy(), np.broadcast_to(lam.numpy(), g.shape), atol=1e-12
    )
    np.testing.assert_allclose(
        (per_source.value(s) - none.value(s)).numpy(),
        (lam * s).sum((-2, -1)).numpy(),
        rtol=1e-12,
    )


def test_a_penalty_tensor_takes_the_datas_precision(sub):
    """A penalty per source of another precision than the data is cast to
    the data's (a double one would promote the gradient and the step of
    a single-precision fit, which then fails); the calibrated penalty
    solves a subproblem in single precision as in double."""
    double, s = _problem(0.0)
    z, h, b, w = (t.float() for t in (double.z, double.h, double.b, double.w))
    k = torch.tensor([0.0, 0.0, 0.5, 0.3, 0.2])
    lam = torch.tensor([[[0.2], [1.5]]], dtype=torch.float64)
    _, g = ActivityProblem(z, h, b, k, w, lam).value_grad(s.float())
    _, g_single = ActivityProblem(z, h, b, k, w, lam.float()).value_grad(
        s.float()
    )
    assert g.dtype == torch.float32
    np.testing.assert_array_equal(g.numpy(), g_single.numpy())
    found, _ = fit_activity(z, h, b, k, w, lam, s.float())
    assert found.dtype == torch.float32 and bool(torch.isfinite(found).all())
    in_double = solve_subproblem(sub, CALIBRATED, SolverOptions())
    in_single = solve_subproblem(
        sub, CALIBRATED, SolverOptions(dtype="float32")
    )
    for j in range(sub.n_sources):
        x_double = conv_same(in_double.events[0, j], PARAMS.k)
        x_single = conv_same(in_single.events[0, j], PARAMS.k)
        assert np.corrcoef(x_double, x_single)[0, 1] > 0.999


def test_gamma_factor_follows_the_skew():
    """A statistic without skew has the normal threshold; the more it is
    skewed to the right (a smaller lower third moment), the higher the
    threshold above its median."""
    normal = 2.0 * np.sqrt(2.0 / np.pi)
    m3 = np.array([1.2, 1.37, 1.44, 1.51, normal, 1.8])
    for lam_z in (1.5, 2.0, 3.0):
        f = solver._gamma_factor(m3, lam_z)
        assert f[-1] == f[-2] == pytest.approx(lam_z)
        assert np.all(np.diff(f) <= 0) and f[0] > 1.5 * lam_z
    # a gamma sample's own lower moments give back its upper quantile
    rng = np.random.default_rng(0)
    x = rng.gamma(8.0, size=400_000)
    med = np.median(x)
    lo = med - x[x < med]
    sd = np.sqrt(np.mean(lo**2))
    f = solver._gamma_factor(np.array([np.mean(lo**3) / sd**3]), 2.0)[0]
    # the normal tail probability of 2 SDs
    assert med + f * sd == pytest.approx(np.quantile(x, 0.97725), rel=0.02)


def test_gamma_factor_rises_with_the_threshold():
    """The factor is finite and rises with ``lam_z`` up to the limit: it
    comes from the upper tail probability itself, since one minus it
    rounds to 1 from 8.3 SDs on. Above the limit there is no threshold."""
    m3 = np.array([1.2, 1.44, 2.0 * np.sqrt(2.0 / np.pi)])
    last = np.zeros(3)
    for lam_z in (2.0, 6.0, 8.0, 8.3, 9.0, 20.0, LAM_Z_MAX):
        f = solver._gamma_factor(m3, lam_z)
        assert np.all(np.isfinite(f)) and np.all(f > last)
        assert f[-1] == pytest.approx(lam_z)
        last = f
    with pytest.raises(ValueError, match="lam_z"):
        solver._gamma_factor(m3, 40.0)


def test_noise_penalty_is_per_source_and_follows_the_noise(sub):
    """The penalty is one value per source, above the statistic's median
    by its noise; data with twice the noise give about twice the SD."""
    opt = SolverOptions()
    bt = solver._Batch([sub], CALIBRATED, opt)
    k = bt.tensor(CALIBRATED.k)
    init = solver.initial_footprints(
        sub.sel, sub.sources_rc, CALIBRATED.sigma_px, CALIBRATED.valid_kernel
    )
    h = bt.pixels_sources([init[1]])
    y = np.asarray(sub.y[0], np.float64)
    base = solver.initial_baseline(y, CALIBRATED)
    rng = np.random.default_rng(1)

    def penalty(noise):
        """The penalty for the baseline plus noise of one SD."""
        data = base + noise * rng.standard_normal(base.shape)
        z = bt.pixels_frames([data], 0.0)
        b = bt.pixels_frames([base], 1.0)
        return solver._noise_penalty(bt, z, h, b, k, b + 1).numpy().ravel()

    one, two = penalty(1.0), penalty(2.0)
    assert one.shape == (sub.n_sources,)
    assert np.all(one > 0) and np.all(np.isfinite(one))
    np.testing.assert_allclose(two / one, 2.0, rtol=0.15)


def _two_far_sources(n_t=3000, gap_from=None):
    """Noise at two sources whose footprints share no pixel, around a
    level just above the baseline (the statistic's median is positive, as
    with activity). From frame ``gap_from`` on, the second source's
    pixels are missing (filled with the baseline, 1000 times the variance
    multiplier), as when motion takes them out of the field."""
    sel = np.ones((11, 30), dtype=bool)
    rc = np.array([[5, 6], [5, 23]])
    h = solver.initial_footprints(
        sel, rc, CALIBRATED.sigma_px, CALIBRATED.valid_kernel
    )[1]
    assert not ((h[:, 0] > 0) & (h[:, 1] > 0)).any()
    base = np.full((sel.sum(), n_t), 2.0)
    noise = np.random.default_rng(3).standard_normal(base.shape)
    data = base + 0.05 + 0.5 * noise
    finv = np.ones_like(base)
    if gap_from is not None:
        gone = h[:, 1] > 0
        data[gone, gap_from:] = base[gone, gap_from:]
        finv[gone, gap_from:] = 1000.0
    return Subproblem(y=data[None], finv=finv, sel=sel, sources_rc=rc), h, base


def _penalties(params, n_t=3000, gap_from=None):
    """The two sources' penalties (:func:`_two_far_sources`)."""
    member, h, base = _two_far_sources(n_t, gap_from)
    bt = solver._Batch([member], params, SolverOptions())
    z = bt.pixels_frames([member.y[0]], 0.0)
    b = bt.pixels_frames([base], 1.0)
    lam = solver._noise_penalty(
        bt, z, bt.pixels_sources([h]), b, bt.tensor(params.k), b + 1
    )
    return lam.numpy().ravel()


@pytest.mark.parametrize("lam_shape", ["normal", "gamma"])
@pytest.mark.parametrize("gap_from", [1800, 900])
def test_noise_is_read_in_each_sources_own_frames(lam_shape, gap_from):
    """A source whose pixels are missing in part of the trial (40%, 70%)
    has its noise read in its frames with data: its penalty stays that
    of the whole trial, and the other source's is untouched. (The filled
    frames' statistic is next to zero, below the median of the frames
    with data; counted in, it would pull median and SD down.)"""
    params = replace(CALIBRATED, lam_shape=lam_shape)
    whole = _penalties(params)
    part = _penalties(params, gap_from=gap_from)
    assert part[0] == pytest.approx(whole[0], rel=1e-9)
    assert part[1] == pytest.approx(whole[1], rel=0.1)


def test_a_larger_threshold_is_stricter_up_to_the_limit():
    """The penalty rises with ``lam_z`` for both shapes, also where the
    cumulative normal probability rounds to 1; no source falls back to
    ``lam``."""
    for lam_shape in ("normal", "gamma"):
        last = np.zeros(2)
        for lam_z in (1.5, 3.0, 9.0, LAM_Z_MAX):
            params = replace(CALIBRATED, lam_shape=lam_shape, lam_z=lam_z)
            lam = _penalties(params, n_t=1000)
            assert np.all(np.isfinite(lam)) and np.all(lam > last)
            assert np.all(lam != params.lam)
            last = lam


def test_padded_sources_keep_lam(sub):
    """In a batch, a member with fewer sources keeps ``lam`` in its
    padding."""
    fewer = Subproblem(
        y=sub.y, finv=sub.finv, sel=sub.sel, sources_rc=sub.sources_rc[:1]
    )
    bt = solver._Batch([sub, fewer], CALIBRATED, SolverOptions())
    k = bt.tensor(CALIBRATED.k)
    hs = [
        solver.initial_footprints(
            m.sel, m.sources_rc, CALIBRATED.sigma_px, CALIBRATED.valid_kernel
        )[1]
        for m in (sub, fewer)
    ]
    h = bt.pixels_sources(hs)
    y = np.asarray(sub.y[0], np.float64)
    base = solver.initial_baseline(y, CALIBRATED)
    z = bt.pixels_frames([y, y], 0.0)
    b = bt.pixels_frames([base, base], 1.0)
    lam = solver._noise_penalty(bt, z, h, b, k, b + 1).numpy()
    assert lam.shape == (2, 2, 1)
    assert lam[1, 1, 0] == CALIBRATED.lam
    assert lam[0, 0, 0] == pytest.approx(lam[1, 0, 0])


def test_default_settings_leave_the_solver_unchanged(sub):
    """With ``lam_z`` 0 and the model's variance the result is the
    default's, bit for bit."""
    a = solve_subproblem(sub, PARAMS, SolverOptions())
    explicit = replace(
        PARAMS, lam_z=0.0, lam_shape="normal", activity_variance="model"
    )
    b = solve_subproblem(sub, explicit, SolverOptions())
    np.testing.assert_array_equal(a.events, b.events)
    np.testing.assert_array_equal(a.footprints, b.footprints)


def test_calibrated_penalty_is_stricter_with_a_higher_threshold(sub):
    """The calibrated penalty solves the subproblem; a higher ``lam_z``
    keeps fewer events, and at a low threshold the activity found follows
    the default's."""
    low = solve_subproblem(
        sub, replace(CALIBRATED, lam_z=1.0), SolverOptions()
    )
    high = solve_subproblem(
        sub, replace(CALIBRATED, lam_z=2.0), SolverOptions()
    )
    ref = solve_subproblem(sub, PARAMS, SolverOptions())
    for r in (low, high):
        assert r.events.shape == ref.events.shape
        assert r.events.min() >= 0 and np.all(np.isfinite(r.events))
        np.testing.assert_allclose(r.footprints.sum(0), 1.0, atol=1e-12)
    for j in range(sub.n_sources):
        n_low = (low.events[0, j] > 0).sum()
        n_high = (high.events[0, j] > 0).sum()
        assert 0 < n_high < n_low
        x_low = conv_same(low.events[0, j], PARAMS.k)
        x_ref = conv_same(ref.events[0, j], PARAMS.k)
        assert np.corrcoef(x_low, x_ref)[0, 1] > 0.75


def test_debias_keeps_a_share_of_the_calibrated_penalty(sub):
    """With ``phi`` above 0 the debias refit of channel 1 keeps that
    share of each source's calibrated penalty, not of ``lam``: ``lam``
    changes channel 2 only, and the share kept lowers the amplitudes."""
    kept = replace(CALIBRATED, phi=0.5)
    a = solve_subproblem(sub, kept, SolverOptions())
    b = solve_subproblem(sub, replace(kept, lam=5.0), SolverOptions())
    np.testing.assert_array_equal(a.events[0], b.events[0])
    np.testing.assert_array_equal(a.footprints, b.footprints)
    assert not np.array_equal(a.events[1], b.events[1])
    free = solve_subproblem(sub, CALIBRATED, SolverOptions())
    assert 0 < a.events[0].sum() < free.events[0].sum()


def test_settings_are_checked_and_reach_the_solver():
    """The three settings are off by default, are validated, reach the
    solver's parameters and count in the solve stage only when set."""
    p = SiloParams()
    assert (p.lam_z, p.lam_shape, p.activity_variance) == (
        0.0,
        "gamma",
        "model",
    )
    solve = p.stage_settings("solve")
    for name in ("lam_z", "lam_shape", "activity_variance"):
        assert name not in solve
    on = SiloParams(lam_z=1.5, activity_variance="fixed")
    solve = on.stage_settings("solve")
    assert solve["lam_z"] == 1.5 and solve["activity_variance"] == "fixed"
    assert "lam_shape" not in solve
    sp = on.solver_params()
    assert (sp.lam_z, sp.lam_shape, sp.activity_variance) == (
        1.5,
        "gamma",
        "fixed",
    )
    assert SiloParams(lam_z=LAM_Z_MAX).solver_params().lam_z == LAM_Z_MAX
    for bad in (
        dict(lam_z=-1.0),
        # no tail probability to place the threshold at
        dict(lam_z=LAM_Z_MAX + 0.5),
        dict(lam_z=float("inf")),
        dict(lam_z=float("nan")),
        dict(lam_shape="poisson"),
        dict(activity_variance="held"),
    ):
        with pytest.raises(ValueError):
            SiloParams(**bad)
        with pytest.raises(ValueError):
            SolverParams(**bad)
