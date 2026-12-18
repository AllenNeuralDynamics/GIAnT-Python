"""Test the calibrated event penalty, the fixed-variance fit and the noise-law level.

The tests cover the calibrated event penalty (``lam_z``), the activity fit
with its variance held (``activity_variance='fixed'``), and the
penalty's SD predicted from the F0 network's noise law
(``lam_level='law'``).
"""

import json
import warnings
from argparse import Namespace
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from giant_python.cli_silo import params_from_args
from giant_python.extraction.raster import solver
from giant_python.extraction.raster.baseline_map import noise_law_slope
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
    LAW_CORRELATION,
    SolverParams,
    Subproblem,
    usable_noise_slope,
)
from giant_python.models.params import SiloParams
from giant_python.pipeline.silo_solve import penalty_level, results_attrs

SUBPROBLEM = Path(__file__).parent / "data" / "matlab_solver_subproblem.h5"
PARAMS = SolverParams(valid_kernel=3)
CALIBRATED = replace(PARAMS, lam_z=2.0, activity_variance="fixed")
LAW = replace(CALIBRATED, lam_z=1.5, lam_level="law")


@pytest.fixture(scope="module")
def sub() -> Subproblem:
    """Return a real two-source subproblem.

    Returns
    -------
    Subproblem
        The subproblem stored in the MATLAB solver test file.
    """
    with h5py.File(SUBPROBLEM, "r") as f:
        return Subproblem(
            y=f["in/y"][()].astype(np.float64),
            finv=f["in/finv"][()].astype(np.float64),
            sel=f["in/sel"][()].astype(bool),
            sources_rc=f["in/sources_rc"][()],
        )


def _problem(
    lam: float | torch.Tensor, s0: torch.Tensor | None = None, seed: int = 0
) -> tuple[ActivityProblem, torch.Tensor]:
    """Return a small random activity problem (one member, two sources).

    Returns
    -------
    tuple[ActivityProblem, torch.Tensor]
        The problem and a random events tensor of shape (1, 2, 40) to evaluate it at.
    """
    g = torch.Generator().manual_seed(seed)
    z = torch.rand((1, 6, 40), generator=g, dtype=torch.float64) + 1
    h = torch.rand((1, 6, 2), generator=g, dtype=torch.float64)
    h = h / h.sum(1, keepdim=True)
    b = torch.ones((1, 6, 40), dtype=torch.float64)
    w = torch.rand((1, 6, 40), generator=g, dtype=torch.float64) + 0.5
    k = torch.tensor([0.0, 0.0, 0.5, 0.3, 0.2], dtype=torch.float64)
    s = torch.rand((1, 2, 40), generator=g, dtype=torch.float64)
    return ActivityProblem(z, h, b, k, w, lam, s0), s


def test_a_penalty_per_source_equals_the_scalar_when_constant() -> None:
    """A tensor of one value gives the scalar penalty's loss and gradient.

    Different values add each source's own penalty to its gradient.
    """
    scalar, s = _problem(0.7)
    same, _ = _problem(torch.full((1, 2, 1), 0.7, dtype=torch.float64))
    f0, g0 = scalar.value_grad(s)
    f1, g1 = same.value_grad(s)
    np.testing.assert_allclose(f1.numpy(), f0.numpy(), rtol=1e-12)
    np.testing.assert_allclose(g1.numpy(), g0.numpy(), rtol=1e-12)
    np.testing.assert_allclose(same.value(s).numpy(), scalar.value(s).numpy(), rtol=1e-12)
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


def test_a_penalty_tensor_takes_the_datas_precision(sub: Subproblem) -> None:
    """A penalty per source of another precision than the data is cast to the data's.

    A double one would promote the gradient and the step of a single-precision
    fit, which then fails; the calibrated penalty solves a subproblem in single
    precision as in double.
    """
    double, s = _problem(0.0)
    z, h, b, w = (t.float() for t in (double.z, double.h, double.b, double.w))
    k = torch.tensor([0.0, 0.0, 0.5, 0.3, 0.2])
    lam = torch.tensor([[[0.2], [1.5]]], dtype=torch.float64)
    _, g = ActivityProblem(z, h, b, k, w, lam).value_grad(s.float())
    _, g_single = ActivityProblem(z, h, b, k, w, lam.float()).value_grad(s.float())
    assert g.dtype == torch.float32
    np.testing.assert_array_equal(g.numpy(), g_single.numpy())
    found, _ = fit_activity(z, h, b, k, w, lam, s.float())
    assert found.dtype == torch.float32 and bool(torch.isfinite(found).all())
    in_double = solve_subproblem(sub, CALIBRATED, SolverOptions())
    in_single = solve_subproblem(sub, CALIBRATED, SolverOptions(dtype="float32"))
    for j in range(sub.n_sources):
        x_double = conv_same(in_double.events[0, j], PARAMS.k)
        x_single = conv_same(in_single.events[0, j], PARAMS.k)
        assert np.corrcoef(x_double, x_single)[0, 1] > 0.999


def test_gamma_factor_follows_the_skew() -> None:
    """A statistic without skew has the normal threshold.

    The more it is skewed to the right (a smaller lower third moment), the higher the
    threshold above its median.
    """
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


def test_gamma_factor_rises_with_the_threshold() -> None:
    """The factor is finite and rises with ``lam_z`` up to the limit.

    It comes from the upper tail probability itself, since one minus it
    rounds to 1 from 8.3 SDs on. Above the limit there is no threshold.
    """
    m3 = np.array([1.2, 1.44, 2.0 * np.sqrt(2.0 / np.pi)])
    last = np.zeros(3)
    for lam_z in (2.0, 6.0, 8.0, 8.3, 9.0, 20.0, LAM_Z_MAX):
        f = solver._gamma_factor(m3, lam_z)
        assert np.all(np.isfinite(f)) and np.all(f > last)
        assert f[-1] == pytest.approx(lam_z)
        last = f
    with pytest.raises(ValueError, match="lam_z"):
        solver._gamma_factor(m3, 40.0)


def test_noise_penalty_is_per_source_and_follows_the_noise(sub: Subproblem) -> None:
    """The penalty is one value per source, above the statistic's median by its noise.

    Data with twice the noise give about twice the SD.
    """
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

    def penalty(noise: float) -> np.ndarray:
        """Return the penalty for the baseline plus noise of one SD.

        Returns
        -------
        np.ndarray
            The penalty of each source.
        """
        data = base + noise * rng.standard_normal(base.shape)
        z = bt.pixels_frames([data], 0.0)
        b = bt.pixels_frames([base], 1.0)
        return solver._noise_penalty(bt, z, h, b, k, b + 1).numpy().ravel()

    one, two = penalty(1.0), penalty(2.0)
    assert one.shape == (sub.n_sources,)
    assert np.all(one > 0) and np.all(np.isfinite(one))
    np.testing.assert_allclose(two / one, 2.0, rtol=0.15)


def _two_far_sources(
    n_t: int = 3000, gap_from: int | None = None
) -> tuple[Subproblem, np.ndarray, np.ndarray]:
    """Make noise at two sources whose footprints share no pixel.

    The noise is around a level just above the baseline (the statistic's
    median is positive, as with activity). From frame ``gap_from`` on, the
    second source's pixels are missing (filled with the baseline, 1000 times
    the variance multiplier), as when motion takes them out of the field.

    Returns
    -------
    tuple[Subproblem, np.ndarray, np.ndarray]
        The subproblem, the footprints (pixels x sources) and the baseline.
    """
    sel = np.ones((11, 30), dtype=bool)
    rc = np.array([[5, 6], [5, 23]])
    h = solver.initial_footprints(sel, rc, CALIBRATED.sigma_px, CALIBRATED.valid_kernel)[1]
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


def _penalties(params: SolverParams, n_t: int = 3000, gap_from: int | None = None) -> np.ndarray:
    """Return the two sources' penalties (:func:`_two_far_sources`).

    Returns
    -------
    np.ndarray
        The penalty of each of the two sources.
    """
    member, h, base = _two_far_sources(n_t, gap_from)
    bt = solver._Batch([member], params, SolverOptions())
    z = bt.pixels_frames([member.y[0]], 0.0)
    b = bt.pixels_frames([base], 1.0)
    lam = solver._noise_penalty(bt, z, bt.pixels_sources([h]), b, bt.tensor(params.k), b + 1)
    return lam.numpy().ravel()


@pytest.mark.parametrize("lam_shape", ["normal", "gamma"])
@pytest.mark.parametrize("gap_from", [1800, 900])
def test_noise_is_read_in_each_sources_own_frames(lam_shape: str, gap_from: int) -> None:
    """A source missing pixels in part of the trial has its noise read in its data frames.

    The part missing is 40% or 70% of the trial. The penalty stays that
    of the whole trial, and the other source's is untouched. (The filled
    frames' statistic is next to zero, below the median of the frames
    with data; counted in, it would pull median and SD down.).
    """
    params = replace(CALIBRATED, lam_shape=lam_shape)
    whole = _penalties(params)
    part = _penalties(params, gap_from=gap_from)
    assert part[0] == pytest.approx(whole[0], rel=1e-9)
    assert part[1] == pytest.approx(whole[1], rel=0.1)


def test_a_larger_threshold_is_stricter_up_to_the_limit() -> None:
    """A larger threshold is stricter up to the limit.

    The penalty rises with ``lam_z`` for both shapes, also where the
    cumulative normal probability rounds to 1; no source falls back to
    ``lam``.
    """
    for lam_shape in ("normal", "gamma"):
        last = np.zeros(2)
        for lam_z in (1.5, 3.0, 9.0, LAM_Z_MAX):
            params = replace(CALIBRATED, lam_shape=lam_shape, lam_z=lam_z)
            lam = _penalties(params, n_t=1000)
            assert np.all(np.isfinite(lam)) and np.all(lam > last)
            assert np.all(lam != params.lam)
            last = lam


def test_padded_sources_keep_lam(sub: Subproblem) -> None:
    """In a batch, a member with fewer sources keeps ``lam`` in its padding."""
    fewer = Subproblem(y=sub.y, finv=sub.finv, sel=sub.sel, sources_rc=sub.sources_rc[:1])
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


def test_a_threshold_at_or_below_zero_is_floored_not_lam(sub: Subproblem) -> None:
    """A calibrated threshold at or below zero becomes the floor, never the fixed ``lam``.

    With the baseline far above the data the statistic's centre is far below
    zero; falling back to ``lam`` there would raise the penalty exactly where
    the threshold asks for the lowest one.
    """
    bt = solver._Batch([sub], CALIBRATED, SolverOptions())
    k = bt.tensor(CALIBRATED.k)
    h = bt.pixels_sources(
        [
            solver.initial_footprints(
                sub.sel, sub.sources_rc, CALIBRATED.sigma_px, CALIBRATED.valid_kernel
            )[1]
        ]
    )
    y = np.asarray(sub.y[0], np.float64)
    base = solver.initial_baseline(y, CALIBRATED)
    z = bt.pixels_frames([y], 0.0)
    b = bt.pixels_frames([3.0 * base], 1.0)
    lam = solver._noise_penalty(bt, z, h, b, k, b + 1).numpy()
    assert np.all(lam[0, :, 0] == solver._LAM_FLOOR)


def test_default_settings_leave_the_solver_unchanged(sub: Subproblem) -> None:
    """With ``lam_z`` 0 and the model's variance the result is the default's, bit for bit."""
    a = solve_subproblem(sub, PARAMS, SolverOptions())
    explicit = replace(PARAMS, lam_z=0.0, lam_shape="normal", activity_variance="model")
    b = solve_subproblem(sub, explicit, SolverOptions())
    np.testing.assert_array_equal(a.events, b.events)
    np.testing.assert_array_equal(a.footprints, b.footprints)


def test_calibrated_penalty_is_stricter_with_a_higher_threshold(sub: Subproblem) -> None:
    """The calibrated penalty solves the subproblem; a higher ``lam_z`` keeps fewer events.

    At a low threshold the activity found follows the default's.
    """
    low = solve_subproblem(sub, replace(CALIBRATED, lam_z=1.0), SolverOptions())
    high = solve_subproblem(sub, replace(CALIBRATED, lam_z=2.0), SolverOptions())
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


def test_debias_keeps_a_share_of_the_calibrated_penalty(sub: Subproblem) -> None:
    """The debias refit of channel 1 keeps a share of the calibrated penalty.

    With ``phi`` above 0 the refit keeps that
    share of each source's calibrated penalty, not of ``lam``: ``lam``
    changes channel 2 only, and the share kept lowers the amplitudes.
    """
    kept = replace(CALIBRATED, phi=0.5)
    a = solve_subproblem(sub, kept, SolverOptions())
    b = solve_subproblem(sub, replace(kept, lam=5.0), SolverOptions())
    np.testing.assert_array_equal(a.events[0], b.events[0])
    np.testing.assert_array_equal(a.footprints, b.footprints)
    assert not np.array_equal(a.events[1], b.events[1])
    free = solve_subproblem(sub, CALIBRATED, SolverOptions())
    assert 0 < a.events[0].sum() < free.events[0].sum()


def test_settings_are_checked_and_reach_the_solver() -> None:
    """The three settings are off by default (with MATLAB's baseline).

    They are validated, reach the solver's parameters and count in the solve stage
    only when set.
    """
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


# --------------------------------------------- the SD from the noise law


def test_noise_law_slope_from_bins_from_the_ratio_or_none() -> None:
    """Variance proportional to the baseline gives its slope from the binned medians.

    Too few pixels for three bins give the median ratio;
    no usable pixel gives None.
    """
    rng = np.random.default_rng(4)
    b = np.exp(rng.uniform(np.log(0.5), np.log(60.0), 5000))
    y = 3.2 * b * np.exp(0.05 * rng.standard_normal(b.size))
    slope, method = noise_law_slope(b, y)
    assert method == "bins" and slope == pytest.approx(3.2, rel=0.02)
    # a floor is the intercept, not the slope
    assert noise_law_slope(b, 3.2 * b + 0.05)[0] == pytest.approx(3.2, 1e-3)
    # pixels that are not finite or not positive are left out
    more_b = np.concatenate([b, [np.nan, 0.0, -1.0, 5.0, 5.0]])
    more_y = np.concatenate([y, [1.0, 1.0, 1.0, np.inf, -2.0]])
    assert noise_law_slope(more_b, more_y) == (slope, method)
    few_b, few_y = b[:120], y[:120]
    assert noise_law_slope(few_b, few_y) == (
        np.median(few_y / few_b),
        "ratio",
    )
    for none_b, none_y in (
        ([], []),
        ([np.nan, np.inf], [1.0, 1.0]),
        ([0.0, -2.0], [1.0, 1.0]),
        ([1.0, 2.0], [0.0, -1.0]),
    ):
        assert noise_law_slope(none_b, none_y) is None
    with pytest.raises(ValueError):
        noise_law_slope([1.0, 2.0], [1.0])


def test_usable_slopes_are_finite_and_positive() -> None:
    """Only a finite positive slope is used; anything else means the measured SD."""
    assert usable_noise_slope(0.8) == 0.8
    assert usable_noise_slope(np.float32(2.0)) == 2.0
    for bad in (None, 0.0, -1.0, np.nan, np.inf, True, "x"):
        assert usable_noise_slope(bad) is None


def test_gamma_skew_is_the_whole_over_the_lower_variance() -> None:
    """Without skew the statistic has as much variance below its median as in all.

    A gamma sample's lower skew gives back its variance over
    its variance below the median (about the median).
    """
    normal = 2.0 * np.sqrt(2.0 / np.pi)
    np.testing.assert_allclose(solver._gamma_skew(np.array([normal, 1.8])), 1.0)
    rng = np.random.default_rng(2)
    for shape in (2.0, 8.0, 40.0):
        x = rng.gamma(shape, size=400_000)
        med = np.median(x)
        lo = med - x[x < med]
        v_lo = np.mean(lo**2)
        m3 = np.mean(lo**3) / v_lo**1.5
        assert solver._gamma_skew(np.array([m3]))[0] == pytest.approx(np.var(x) / v_lo, rel=0.03)
    skew = solver._gamma_skew(np.array([1.2, 1.37, 1.44, 1.51, normal]))
    assert np.all(np.diff(skew) < 0) and skew[0] > 1.5


def _sloped(sub: Subproblem, slope: float | None) -> Subproblem:
    """Return the subproblem with a slope of the noise law.

    Returns
    -------
    Subproblem
        A copy of ``sub`` with ``noise_slope`` set to ``slope``.
    """
    return replace(sub, noise_slope=slope)


def _inputs(
    members: list[Subproblem], params: SolverParams
) -> tuple[solver._Batch, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return batch, data, footprints, baseline and kernel of members.

    The footprints and the baseline are the starting ones.

    Returns
    -------
    tuple[solver._Batch, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        The batch, the data ``z``, the footprints ``h``, the baseline ``b`` and the
        kernel ``k``.
    """
    bt = solver._Batch(members, params, SolverOptions())
    h = bt.pixels_sources([
        solver.initial_footprints(m.sel, m.sources_rc, params.sigma_px, params.valid_kernel)[1]
        for m in members
    ])
    ys = [np.asarray(m.y[0], np.float64) for m in members]
    z = bt.pixels_frames(ys, 0.0)
    b = bt.pixels_frames([solver.initial_baseline(y, params) for y in ys], 1)
    return bt, z, h, b, bt.tensor(params.k)


def _member_penalties(members: list[Subproblem], params: SolverParams) -> np.ndarray:
    """Return ``_noise_penalty`` of members.

    The fixed variance is that of the first activity fit (the baseline + 1).

    Returns
    -------
    np.ndarray
        The penalty of each source of each member, of shape (batch, sources, 1).
    """
    bt, z, h, b, k = _inputs(members, params)
    return solver._noise_penalty(bt, z, h, b, k, b + 1).numpy()


def _law_by_hand(sub: Subproblem, params: SolverParams, slope: float) -> np.ndarray:
    """Return the law's penalty of each source of one subproblem, computed here.

    The statistic comes from the activity problem, the rest is done with numpy.

    Returns
    -------
    np.ndarray
        The penalty of each source.
    """
    bt, z, h, b, k = _inputs([sub], params)
    s0 = b + 1
    zero = torch.zeros((1, sub.n_sources, sub.n_frames), dtype=torch.float64)
    _, grad = ActivityProblem(z, h, b, k, bt.w, 0.0, s0).value_grad(zero)
    u = -grad[0].numpy()
    hh, w, s0 = h[0].numpy() ** 2, bt.w[0].numpy(), s0[0].numpy()
    k2 = np.asarray(params.k) ** 2

    def adj(x: np.ndarray) -> np.ndarray:
        """Return the adjoint of the 'same' convolution with k^2.

        Returns
        -------
        np.ndarray
            The adjoint applied to ``x`` along the last axis.
        """
        return conv_same(x, k2[::-1])

    n_t = sub.n_frames
    cover = adj(hh.T @ w)
    full = np.sort(cover, axis=1)[:, max(1, round(0.9 * n_t)) - 1]
    keep = cover > 0.5 * full[:, None]
    x1 = np.maximum(4.0 * adj(hh.T @ (w * (s0 - 1) / s0**2)), 0.0)
    out = []
    for i in range(sub.n_sources):
        kept = np.sort(u[i, keep[i]])
        med = kept[(kept.size - 1) // 2]  # torch's median: the lower one
        below = keep[i] & (u[i] < med)
        dev = u[i, below] - med
        m3 = np.array([-np.mean(dev**3) / np.mean(dev**2) ** 1.5])
        factor, skew = params.lam_z, 1.0
        if params.lam_shape == "gamma":
            factor = solver._gamma_factor(m3, params.lam_z)[0]
            skew = solver._gamma_skew(m3)[0]
        var = params.law_correlation * slope * x1[i, below].mean() / skew
        out.append(med + factor * np.sqrt(var))
    return np.array(out)


@pytest.mark.parametrize("lam_shape", ["gamma", "normal"])
def test_law_penalty_is_the_formula(sub: Subproblem, lam_shape: str) -> None:
    """With a slope the penalty is the median plus the factor times the law's SD.

    The SD is what the noise law predicts (law_correlation x slope x the mean of X1
    below the median, over the skew), as computed independently here;
    it scales with the square root of the slope and the constant.
    """
    params = replace(LAW, lam_shape=lam_shape)
    got = _member_penalties([_sloped(sub, 0.9)], params)[0, :, 0]
    np.testing.assert_allclose(got, _law_by_hand(sub, params, 0.9), 1e-10)
    stricter = _member_penalties([_sloped(sub, 3.6)], params)[0, :, 0]
    same = _member_penalties([_sloped(sub, 1.8)], replace(params, law_correlation=4.3))[0, :, 0]
    np.testing.assert_allclose(stricter, same, rtol=1e-12)
    assert np.all(stricter > got)


def test_members_without_a_slope_keep_the_measured_penalty(sub: Subproblem) -> None:
    """In one batch, a member with a slope gets the law's penalty.

    One without keeps the measured one, bit for bit.
    """
    members = [_sloped(sub, 0.9), _sloped(sub, None)]
    mixed = _member_penalties(members, LAW)
    measured = _member_penalties(members, replace(LAW, lam_level="measured"))
    np.testing.assert_array_equal(mixed[1], measured[1])
    np.testing.assert_allclose(mixed[0, :, 0], _law_by_hand(sub, LAW, 0.9), rtol=1e-10)
    assert not np.allclose(mixed[0], measured[0])
    # the law needs the fit's fixed variance term
    bt, z, h, b, k = _inputs(members, LAW)
    with pytest.raises(ValueError, match="activity_variance"):
        solver._noise_penalty(bt, z, h, b, k, None)


def test_measured_level_is_unchanged_bit_for_bit(sub: Subproblem) -> None:
    """'measured' ignores the slopes, and 'law' without any slope is the measured penalty.

    The penalties and solves are the same, bit for bit.
    """
    measured = replace(LAW, lam_level="measured")
    ref = _member_penalties([sub], measured)
    a = solve_subproblem(sub, measured, SolverOptions())
    for member, params in ((_sloped(sub, 0.9), measured), (sub, LAW)):
        np.testing.assert_array_equal(_member_penalties([member], params), ref)
        r = solve_subproblem(member, params, SolverOptions())
        np.testing.assert_array_equal(r.events, a.events)
        np.testing.assert_array_equal(r.footprints, a.footprints)


def test_law_penalty_solves_and_follows_the_slope(sub: Subproblem) -> None:
    """The law's penalty solves the subproblem.

    A larger slope (more predicted noise) keeps fewer events.
    """
    low = solve_subproblem(_sloped(sub, 0.3), LAW, SolverOptions())
    high = solve_subproblem(_sloped(sub, 3.0), LAW, SolverOptions())
    measured = solve_subproblem(sub, replace(LAW, lam_level="measured"), SolverOptions())
    for r in (low, high):
        assert r.events.min() >= 0 and np.all(np.isfinite(r.events))
        np.testing.assert_allclose(r.footprints.sum(0), 1.0, atol=1e-12)
        assert not np.array_equal(r.events, measured.events)
    n_low = (low.events[0] > 0).sum(1)
    n_high = (high.events[0] > 0).sum(1)
    assert np.all(n_high <= n_low) and np.any(n_high < n_low)


def test_penalty_defaults_follow_the_baseline_source() -> None:
    """The penalty defaults follow the baseline source.

    With MATLAB's baseline the penalty is lam; with the network's the
    calibrated penalty at lam_z 1.5 with the noise law's SD, and the
    activity fit's variance held; explicit values win.
    """
    m, n = SiloParams(), SiloParams(baseline_source="network")
    assert (m.lam_z, m.lam_level, m.activity_variance) == (
        0.0,
        "measured",
        "model",
    )
    assert (n.lam_z, n.lam_level, n.activity_variance) == (
        1.5,
        "law",
        "fixed",
    )
    assert not m.uses_noise_law and n.uses_noise_law
    assert n.law_correlation == LAW_CORRELATION == 2.15
    assert SolverParams.law_correlation == LAW_CORRELATION
    sp = n.solver_params()
    assert (sp.lam_z, sp.lam_level, sp.law_correlation) == (1.5, "law", 2.15)
    assert sp.activity_variance == "fixed"
    # lam_z=0 restores the fixed penalty (the solver as before)
    off = SiloParams(baseline_source="network", lam_z=0.0)
    assert (off.lam_z, off.activity_variance) == (0.0, "model")
    assert not off.uses_noise_law
    assert replace(off.solver_params(), lam_level="measured") == replace(
        sp, lam_z=0.0, lam_level="measured", activity_variance="model"
    )
    measured = SiloParams(baseline_source="network", lam_level="measured")
    assert measured.activity_variance == "fixed"
    assert not measured.uses_noise_law
    # as before the noise law, the measured level may take the model's
    # variance
    held = replace(measured, activity_variance="model")
    assert held.solver_params().activity_variance == "model"
    on = SiloParams(lam_z=1.5, lam_level="law")
    assert on.uses_noise_law and on.activity_variance == "fixed"
    other = SiloParams(baseline_source="network", law_correlation=2.5)
    assert other.solver_params().law_correlation == 2.5


@pytest.mark.parametrize(
    "bad",
    [
        dict(lam_level="network"),
        dict(baseline_source="network", lam_level="other"),
        dict(law_correlation=0.0),
        dict(law_correlation=-1.0),
        dict(law_correlation=float("nan")),
        dict(law_correlation=float("inf")),
        dict(law_correlation=True),
        # the noise law needs the fixed variance term
        dict(baseline_source="network", activity_variance="model"),
        dict(lam_z=1.5, lam_level="law", activity_variance="model"),
        # and the unscaled finv
        dict(baseline_source="network", solver_sd=True),
        dict(lam_z=1.5, lam_level="law", solver_sd=True),
    ],
)
def test_penalty_settings_are_checked(bad: dict[str, Any]) -> None:
    """Bad penalty settings are rejected.

    Unknown levels, a constant that is not a positive finite number,
    and the noise law with the model's variance or with solver_sd are
    rejected.
    """
    with pytest.raises(ValueError):
        SiloParams(**bad)


def test_solver_params_check_the_level() -> None:
    """The solver's type rejects bad penalty settings.

    It rejects an unknown level, a bad constant and the
    noise law with the model's variance (only where it is used).
    """
    for bad in (
        dict(lam_level="other"),
        dict(law_correlation=0.0),
        dict(law_correlation=float("nan")),
        dict(lam_z=1.5, lam_level="law"),
    ):
        with pytest.raises(ValueError):
            SolverParams(**bad)
    with pytest.raises(ValueError, match="activity_variance='fixed'"):
        SolverParams(lam_z=1.5, lam_level="law", activity_variance="model")
    SolverParams(lam_level="law")
    SolverParams(lam_z=1.5, lam_level="law", activity_variance="fixed")
    for ok in (
        dict(baseline_source="network", solver_sd=True, lam_z=0.0),
        dict(baseline_source="network", solver_sd=True, lam_level="measured"),
    ):
        SiloParams(**ok)


def test_penalty_settings_enter_the_stages_they_change() -> None:
    """The penalty's settings enter the stages they change.

    The solve stage counts the level and its constant only with the
    noise law (results of the measured level stay current); prepare
    counts the law, which stores each trial's slope in its container,
    with the frames it is averaged over; localization, plan and collect
    stay valid when only the penalty changes.
    """
    m, n = SiloParams(), SiloParams(baseline_source="network")
    off = SiloParams(baseline_source="network", lam_z=0.0)
    penalty = {"lam_z", "lam_level", "law_correlation", "activity_variance"}
    for stage in ("localize", "plan", "prepare", "solve", "collect"):
        assert not penalty & set(m.stage_settings(stage))
    assert not penalty & set(off.stage_settings("solve"))
    assert "lam_level" not in off.stage_settings("prepare")
    assert not {"lam_level", "variance_model", "motion_thresh"} & set(
        replace(off, variance_model="legacy").stage_settings("prepare")
    )
    solve = n.stage_settings("solve")
    assert {k: solve[k] for k in penalty} == {
        "lam_z": 1.5,
        "lam_level": "law",
        "law_correlation": 2.15,
        "activity_variance": "fixed",
    }
    prep = n.stage_settings("prepare")
    assert prep["lam_level"] == "law"
    assert prep["motion_thresh"] == n.motion_thresh
    assert prep["discard_initial_s"] == n.discard_initial_s
    measured = replace(n, lam_level="measured")
    changed = (
        off,
        measured,
        replace(n, law_correlation=3.0),
        replace(n, lam_z=2.0),
    )
    for other in changed:
        for stage in ("localize", "plan", "collect"):
            assert other.stage_settings(stage) == n.stage_settings(stage)
        assert other.stage_settings("solve") != solve
    for other in changed[2:]:  # the containers' slope is the same
        assert other.stage_settings("prepare") == prep
    assert measured.stage_settings("prepare") != prep
    assert replace(n, motion_thresh=3.0).stage_settings("prepare") != prep
    # the measured level has the calibrated penalty's solve settings of
    # GIAnT-Python#112
    m112 = SiloParams(lam_z=1.5, activity_variance="fixed")
    added = set(m112.stage_settings("solve")) - set(m.stage_settings("solve"))
    assert added == {"lam_z", "activity_variance"}
    assert "lam_level" not in measured.stage_settings("solve")
    # MATLAB's baseline fit in the solver reads no baseline file: no slope
    assert "lam_level" not in replace(n, baseline_mode="fit").stage_settings("prepare")


def test_penalty_settings_are_saved_and_set() -> None:
    """The saved params struct records the penalty's settings where they change the algorithm.

    Saved params and the CLI's --set give the same settings back.
    """
    keys = {"lamZ", "lamLevel", "lawCorrelation", "activityVariance"}
    m, n = SiloParams(), SiloParams(baseline_source="network")
    off = SiloParams(baseline_source="network", lam_z=0.0)
    assert not keys & set(m.to_matlab(2, 80.0))
    assert not keys & set(off.to_matlab(2, 80.0))
    pn = n.to_matlab(2, 80.0)
    assert (pn["lamZ"], pn["lamLevel"], pn["activityVariance"]) == (
        1.5,
        "law",
        "fixed",
    )
    assert "lawCorrelation" not in pn
    other = SiloParams(baseline_source="network", law_correlation=2.5)
    assert other.to_matlab(2, 80.0)["lawCorrelation"] == 2.5
    measured = replace(other, lam_level="measured")
    pm = measured.to_matlab(2, 80.0)
    assert pm["lamZ"] == 1.5 and not {"lamLevel", "lawCorrelation"} & set(pm)
    for p in (m, n, off, other, measured):
        assert SiloParams(**asdict(p)) == p
        assert SiloParams(**json.loads(json.dumps(asdict(p)))) == p
    p = params_from_args(
        Namespace(
            set=[
                "baseline_source=network",
                "lam_level=measured",
                "law_correlation=2.5",
            ]
        )
    )
    assert (p.lam_z, p.lam_level, p.law_correlation) == (1.5, "measured", 2.5)
    p = params_from_args(Namespace(set=["baseline_source=network", "lam_z=0"]))
    assert p.activity_variance == "model" and not p.uses_noise_law


def test_results_record_the_level_and_warn_without_a_slope() -> None:
    """A results file names the level its sources' penalty used and the trial's slope.

    The noise law asked for without a slope warns once
    and uses the measured SD.
    """
    from types import SimpleNamespace

    net = SiloParams(baseline_source="network")
    assert penalty_level(net, 0.8) == "law"
    assert penalty_level(net, None) == "measured"
    assert penalty_level(net, 0.8, extracted=False) == "none"
    assert penalty_level(replace(net, lam_level="measured"), 0.8) == ("measured")
    assert penalty_level(SiloParams(), 0.8) == "none"
    assert penalty_level(SiloParams(lam_z=1.5), 0.8) == "measured"
    c = SimpleNamespace(
        source={"path": 1, "trial": 2},
        params={"plan": "p"},
        pixel_rc=np.zeros((3, 2)),
        sources_rc=np.zeros((1, 2)),
        photon_scale=25.0,
        noise_slope=0.8,
    )
    args = ("c.h5", "h", (0, 1), 1, True, "r")
    opt = SolverOptions()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        attrs = results_attrs(c, *args, net, opt)
        assert attrs["lam_level"] == "law" and attrs["noise_slope"] == 0.8
        median = results_attrs(c, *args, SiloParams(), opt)
        assert median["lam_level"] == "none"
    c.noise_slope = None
    with pytest.warns(UserWarning, match="path 1, trial 2.*measured SD"):
        attrs = results_attrs(c, *args, net, opt)
    assert attrs["lam_level"] == "measured" and np.isnan(attrs["noise_slope"])
    # the reason prepare recorded is named
    c.params["baseline"] = {"noise_law": {"reason": "no varFacDS"}}
    with pytest.warns(UserWarning, match="noise law: no varFacDS"):
        results_attrs(c, *args, net, opt)


def test_jobs_written_before_the_penalty_settings_keep_lam() -> None:
    """A job file written before the penalty's settings existed keeps ``lam``.

    It loads with
    the fixed penalty it was made for, also with the network's baseline;
    one from GIAnT-Python#112 (lam_z and activity_variance, no lam_level)
    with the measured SD; a job written now with its own settings.
    """
    from giant_python.pipeline.silo_solve import job_params

    net = SiloParams(baseline_source="network")
    old = asdict(net)
    for name in ("lam_z", "lam_level", "law_correlation", "activity_variance"):
        del old[name]
    p = job_params({"params": old})
    assert (p.lam_z, p.lam_level, p.activity_variance) == (
        0.0,
        "measured",
        "model",
    )
    assert not p.uses_noise_law
    assert p == replace(net, lam_z=0.0, lam_level="measured", activity_variance="model")
    calpen = {**old, "lam_z": 1.5, "activity_variance": "fixed"}
    p = job_params({"params": calpen})
    assert (p.lam_z, p.lam_level, p.activity_variance) == (
        1.5,
        "measured",
        "fixed",
    )
    # written by this version: every field stored, nothing migrated
    for params in (net, SiloParams(), SiloParams(lam_z=2.0)):
        stored = json.loads(json.dumps(asdict(params)))
        assert None not in (
            stored["lam_z"],
            stored["lam_level"],
            stored["activity_variance"],
        )
        assert job_params({"params": stored}) == params
    # and before valid_kernel existed: MATLAB's 3 x 3
    del old["valid_kernel"]
    assert job_params({"params": old}).valid_kernel == 3
    # and before GIAnT-Python#89: the diagonal SNR (which the solver
    # uses), the freshness variance and the linear warp
    for name in ("snr_mode", "variance_mode", "warp_interp"):
        del old[name]
    p = job_params({"params": old})
    assert (p.snr_mode, p.variance_mode, p.warp_interp) == (
        "diagonal",
        "freshness",
        "linear",
    )
    assert p.solver_params().snr_mode == "diagonal"
    # a job that holds them keeps its own
    kept = job_params({"params": {**old, "snr_mode": "projected"}})
    assert kept.snr_mode == "projected"


def test_the_solver_revision_enters_the_runs_it_concerns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs with the calibrated penalty or unmixing are solved again after a solver revision.

    Their results files and collect checks carry the revision; runs with the
    fixed penalty and no unmixing keep their hashes.
    """
    from giant_python.pipeline import silo_solve

    opt = SolverOptions()
    net = SiloParams(baseline_source="network")
    med = SiloParams(baseline_source="median")
    unmixed = SiloParams(
        baseline_source="network",
        lam_z=0.0,
        unmixing_matrix=((1.0, 0.2), (0.1, 1.0)),
        activity_variance="fixed",
        footprint_variance="fixed",
        debias_variance="fixed",
    )
    for p in (net, unmixed):
        assert silo_solve._solve_record(p, opt)["solver_revision"] == silo_solve.SOLVER_REVISION
    assert "solver_revision" not in silo_solve._solve_record(med, opt)
    before = {k: silo_solve.solve_science(p) for k, p in (("net", net), ("med", med))}
    monkeypatch.setattr(silo_solve, "SOLVER_REVISION", silo_solve.SOLVER_REVISION + 1)
    assert silo_solve.solve_science(net) != before["net"]
    assert silo_solve.solve_science(med) == before["med"]
