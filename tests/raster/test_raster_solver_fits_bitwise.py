"""The fits' memory-saving forms against the forms they replace, bit for bit.

The kernel's shifted additions alternate between two kept tensors, the
loss is evaluated into buffers kept for a whole fit, and the footprint
fit keeps its curvature product while the variance is fixed. Each of these
must give the very same numbers (not merely close ones) as the plain form:
the reference implementations below are the code before those changes.
"""

import numpy as np
import pytest
import torch

from giant_python.extraction.raster import solver_fits as sf
from giant_python.extraction.raster.solver_setup import temporal_kernel

DT = torch.float64


def _same(a, b) -> bool:
    """Equal to the last bit (the sign of zeros and NaNs included)."""
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ai = a.detach().contiguous().view(torch.int64)
    bi = b.detach().contiguous().view(torch.int64)
    return bool(torch.equal(ai, bi))


def _reference_geometric_sum(x, a, taps, back):
    """``_geometric_sum`` as it was: a new tensor for every addition."""

    def shifted_add(y, z, m, c):
        """y + c * (z shifted by m frames, zero-filled)."""
        if m >= y.shape[-1]:
            return y
        out = torch.empty_like(y)
        if back:
            out[..., :m] = y[..., :m]
            torch.add(y[..., m:], z[..., :-m], alpha=c, out=out[..., m:])
        else:
            out[..., -m:] = y[..., -m:]
            torch.add(y[..., :-m], z[..., m:], alpha=c, out=out[..., :-m])
        return out

    y, m = x, 1
    for bit in bin(taps)[3:]:
        y = shifted_add(y, y, m, a**m)
        m *= 2
        if bit == "1":
            y = shifted_add(x, y, 1, a)
            m += 1
    return y


def _reference_loss(z, t, w, s0=None, order=2):
    """``variance_loss`` as the fits evaluated it, new arrays each time."""
    e = z - t
    if s0 is None:
        s = t + 1
        r = e / s
        f = (w * e * r).sum((-2, -1), dtype=torch.float64)
        if order == 0:
            return f, None, None
        g = -w * r * (2 + r)
        if order == 1:
            return f, g, None
        return f, g, 2 * w * (r + 1) ** 2 / s
    ws = w / s0
    f = (ws * e * e).sum((-2, -1), dtype=torch.float64)
    if order == 0:
        return f, None, None
    g = -2 * ws * e
    return f, g, (2 * ws if order == 2 else None)


def _data(seed, batch=1, n_px=37, n_src=3, n_t=1001):
    """Random data, model and weights, with negative zeros among them."""
    rng = np.random.default_rng(seed)
    z = torch.as_tensor(rng.poisson(4.0, (batch, n_px, n_t)), dtype=DT)
    h = torch.as_tensor(rng.random((batch, n_px, n_src)) ** 3, dtype=DT)
    b = torch.as_tensor(1 + rng.random((batch, n_px, n_t)), dtype=DT)
    w = torch.as_tensor(0.5 + rng.random((batch, n_px, n_t)), dtype=DT)
    s = rng.random((batch, n_src, n_t)) * (rng.random((batch, 1, n_t)) < 0.1)
    s = torch.as_tensor(s * 30, dtype=DT)
    return z, h, b, w, s


@pytest.mark.parametrize("taps", [1, 2, 3, 7, 8, 64, 85, 200])
@pytest.mark.parametrize("n_t", [1, 5, 64, 1003])
@pytest.mark.parametrize("back", [True, False])
def test_shifted_additions_into_kept_tensors(taps, n_t, back):
    """Two kept tensors give the sums that a new tensor per addition gave
    (and _geometric_sum, still used with autograd, is unchanged),
    for kernels shorter and longer than the trial, and the second use of
    the same tensors does not depend on the first."""
    rng = np.random.default_rng(taps * 7 + n_t)
    kept = None
    for _ in range(2):
        x = torch.as_tensor(rng.standard_normal((2, 3, n_t)), dtype=DT)
        x[0, 0, ::3] = -0.0
        if kept is None:
            kept = sf._KeptSum(x, 0.93, taps, back)
        ref = _reference_geometric_sum(x, 0.93, taps, back)
        assert _same(kept(x), ref)
        assert _same(sf._geometric_sum(x, 0.93, taps, back), ref)


@pytest.mark.parametrize("tau", [0.7, 4.8, 30.0])
def test_time_kernel_returns_new_tensors(tau):
    """conv and conv_adj equal the reference to the last bit, and a result
    is not changed by the next call (it is not one of the kept tensors)."""
    k = torch.as_tensor(temporal_kernel(tau), dtype=DT)
    kern = sf.TimeKernel(k)
    assert kern.decay is not None
    rng = np.random.default_rng(3)
    x1, x2 = (torch.as_tensor(rng.standard_normal((1, 4, 500))) for _ in "ab")
    for fn, back in ((kern.conv, True), (kern.conv_adj, False)):
        y1 = fn(x1)
        kept = y1.clone()
        y2 = fn(x2)
        taps = kern.lag + 1
        ref1 = kern.gain * _reference_geometric_sum(x1, kern.decay, taps, back)
        ref2 = kern.gain * _reference_geometric_sum(x2, kern.decay, taps, back)
        assert _same(y1, kept) and _same(y1, ref1) and _same(y2, ref2)


@pytest.mark.parametrize("fixed", [False, True])
def test_loss_into_buffers_equals_new_arrays(fixed):
    """_LossWork gives variance_loss's value and derivatives to the last
    bit, evaluation after evaluation (its buffers reused)."""
    z, h, b, w, s = _data(1)
    rng = np.random.default_rng(2)
    s0 = (b + 1.5) if fixed else None
    work = sf._LossWork(w, s0)
    for step in range(3):
        t = b + torch.as_tensor(rng.random(b.shape) * 3, dtype=DT)
        t[0, 0, :5] = -0.0
        for order in (0, 1, 2):
            ref = _reference_loss(z, t, w, s0, order)
            assert all(
                _same(a, r)
                for a, r in zip(sf.variance_loss(z, t, w, s0, order), ref)
            )
            got = work.loss(z, t.clone(), order)
            assert all(_same(a, r) for a, r in zip(got, ref)), (step, order)


def _activity_pair(fixed, seed=4):
    """The same activity problem twice: through _LossWork and as before."""
    z, h, b, w, s = _data(seed)
    k = torch.as_tensor(temporal_kernel(4.8), dtype=DT)
    s0 = (h @ sf.TimeKernel(k).conv(s) + b + 1) if fixed else None
    new = sf.ActivityProblem(z, h, b, k, w, 0.7, s0)
    old = sf.ActivityProblem(z, h, b, k, w, 0.7, s0)
    old._plain = False  # the form before: variance_loss on new arrays
    assert new._plain
    return new, old, s


@pytest.mark.parametrize("fixed", [False, True])
def test_activity_problem_evaluations_unchanged(fixed):
    """Loss, gradient, Hessian products and diagonal of the activity
    problem, at successive points, equal the form before to the last bit."""
    new, old, s = _activity_pair(fixed)
    rng = np.random.default_rng(5)
    for step in range(3):
        x = s + torch.as_tensor(rng.random(s.shape), dtype=DT) * step
        assert _same(new.value(x), old.value(x))
        f1, g1 = new.value_grad(x)
        f0, g0 = old.value_grad(x)
        assert _same(f1, f0) and _same(g1, g0)
        assert _same(new.q, old.q) and _same(new.hess_diag(), old.hess_diag())
        v = torch.as_tensor(rng.standard_normal(s.shape), dtype=DT)
        assert _same(new.hess_mult(v), old.hess_mult(v))


@pytest.mark.parametrize("fixed", [False, True])
def test_footprint_problem_evaluations_unchanged(fixed):
    """The same for the footprint problem; with the variance fixed its
    curvature product is formed once and kept, with the same values."""
    z, h, b, w, s = _data(6)
    k = torch.as_tensor(temporal_kernel(4.8), dtype=DT)
    x = sf.TimeKernel(k).conv(s)
    n_px = z.shape[1]
    rng = np.random.default_rng(7)
    g = torch.as_tensor(
        rng.random((1, n_px, n_px)) * (rng.random((1, n_px, n_px)) < 0.2),
        dtype=DT,
    )
    support = torch.as_tensor(rng.random(h.shape) < 0.5)
    s0 = ((g @ h) @ x + b + 1) if fixed else None
    new = sf.FootprintProblem(z, x, b, g, w, support, s0)
    old = sf.FootprintProblem(z, x, b, g, w, support, s0)
    old._plain = False
    assert new._plain
    kept = None
    for step in range(3):
        hs = h * torch.as_tensor(1 + rng.random(h.shape) * step, dtype=DT)
        assert _same(new.value(hs), old.value(hs))
        f1, g1 = new.value_grad(hs)
        f0, g0 = old.value_grad(hs)
        assert _same(f1, f0) and _same(g1, g0) and _same(new.p, old.p)
        if fixed:
            kept = new.p if kept is None else kept
            assert new.p is kept
        assert _same(new.hess_diag(), old.hess_diag())
        v = torch.as_tensor(rng.standard_normal(h.shape), dtype=DT)
        assert _same(new.hess_mult(v), old.hess_mult(v))


def _fits(monkeypatch, plain, fixed):
    """An activity fit and a footprint fit, through _LossWork or not."""
    if not plain:
        monkeypatch.setattr(sf, "_plain", lambda *a: False)
    z, h, b, w, s_true = _data(8, n_px=21, n_t=400)
    k = torch.as_tensor(temporal_kernel(4.8), dtype=DT)
    kern = sf.TimeKernel(k)
    start = torch.full_like(s_true, 2.0)
    s0 = (h @ kern.conv(s_true) + b + 1) if fixed else None
    s, info_s = sf.fit_activity(z, h, b, k, w, 0.9, start, s0=s0)
    x = kern.conv(s)
    valid = h > 0.05
    g = torch.eye(h.shape[1], dtype=DT)[None] * 0.7 + 0.3 / h.shape[1]
    hs, info_h = sf.fit_footprints(z, x, b, g, w, h * valid, valid, s0=s0)
    monkeypatch.undo()
    return s, hs, info_s, info_h


@pytest.mark.parametrize("fixed", [False, True])
def test_whole_fits_unchanged(monkeypatch, fixed):
    """Whole fits (Newton iterations, conjugate gradients, line searches)
    end at the very same events and footprints either way."""
    s1, hs1, a1, b1 = _fits(monkeypatch, True, fixed)
    s0, hs0, a0, b0 = _fits(monkeypatch, False, fixed)
    assert _same(s1, s0) and _same(hs1, hs0)
    for i1, i0 in ((a1, a0), (b1, b0)):
        assert _same(i1.loss, i0.loss) and _same(i1.iterations, i0.iterations)
        assert i1.evaluations == i0.evaluations
        assert i1.hess_products == i0.hess_products


def test_autograd_still_follows_the_loss():
    """Arrays that need gradients take the old path (no buffers)."""
    z, h, b, w, s = _data(9, n_px=6, n_t=30)
    k = torch.as_tensor(temporal_kernel(3.0), dtype=DT)
    problem = sf.ActivityProblem(z, h, b, k, w, 0.5)
    x = (s + 1).requires_grad_()
    (grad,) = torch.autograd.grad(problem.value(x).sum(), x)
    _, g = problem.value_grad(x.detach())
    assert torch.allclose(grad, g, rtol=1e-9, atol=1e-10)


def test_wls_blocks_in_threads_unchanged(monkeypatch):
    """The noise estimate's per-frame WLS blocks, run in threads, give the
    very arrays that one block after another gives."""
    from concurrent.futures import ThreadPoolExecutor

    from giant_python.extraction.raster import solver_baseline as sbl

    rng = np.random.default_rng(10)
    n_px, n_src, n_f = 40, 3, 1100
    h = rng.random((n_px, n_src)) ** 3
    yb = rng.standard_normal((n_px, n_f)) * 2 + 1
    yb[3, 50:70] = np.nan
    finv = 0.5 + rng.random((n_px, n_f))
    finv[5, ::7] = 80.0
    resid_var = 0.5 + rng.random(n_px)
    monkeypatch.setattr(sbl, "_block_pool", lambda: None)
    one = sbl._per_frame_wls_traces(yb, finv, h, resid_var)
    with ThreadPoolExecutor(3) as pool:
        monkeypatch.setattr(sbl, "_block_pool", lambda: pool)
        threaded = sbl._per_frame_wls_traces(yb, finv, h, resid_var)
    for a, b in zip(one, threaded):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
