"""Faster user-ROI traces: the same row baselines bit for bit, SVD components to rounding."""

from __future__ import annotations

import numpy as np
import pytest

from giant_python.calibration.estimate import slow_baseline_1d, slow_baseline_rows
from giant_python.extraction.raster import trial_data as td

REAL_BUDGET = td.warm_svd_budget


@pytest.fixture(autouse=True)
def no_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the subspace iteration run on these small test matrices.

    On its own it leaves matrices below about a thousand pixels and frames to the Gram SVD
    (cheaper there); the budget tests restore it.
    """
    monkeypatch.setattr(td, "WARM_SVD_MIN_ITER", 0)
    monkeypatch.setattr(td, "warm_svd_budget", lambda m, n, width: td.WARM_SVD_MAX_ITER)


@pytest.mark.parametrize("window, q", [(1000, 0.2), (37, 0.15), (5, 0.5), (4000, 0.2)])
def test_row_baselines_equal_the_per_row_function(window: int, q: float) -> None:
    """Every row's baseline is slow_baseline_1d's, gaps, infinities and empty rows included."""
    rng = np.random.default_rng(window)
    x = rng.normal(10.0, 3.0, (40, 1300))
    x[3, 100:900] = np.nan  # a long gap: knots without 3 values
    x[4] = np.nan  # no value at all
    x[5, ::7] = np.nan  # scattered gaps
    x[6, 50] = np.inf
    x[7, :1297] = np.nan  # three values only
    x[8] = np.round(x[8])  # ties
    want = np.stack([slow_baseline_1d(row, window, q) for row in x])
    np.testing.assert_array_equal(slow_baseline_rows(x, window, q), want)
    assert slow_baseline_rows(x[:0], window, q).shape == (0, 1300)
    with pytest.raises(ValueError, match="rows, frames"):
        slow_baseline_rows(x[0], window, q)


def _low_rank(rng: np.random.Generator, m: int = 300, n: int = 220) -> np.ndarray:
    """Return a rank-3 matrix with distinct singular values plus noise.

    Returns
    -------
    np.ndarray
        (m, n) data.
    """
    u, _ = np.linalg.qr(rng.standard_normal((m, 3)))
    v, _ = np.linalg.qr(rng.standard_normal((n, 3)))
    return (u * [50.0, 20.0, 8.0]) @ v.T + 0.1 * rng.standard_normal((m, n))


def test_warm_svd_equals_the_gram_components() -> None:
    """Components and singular values as leading_svd's to rounding, also from a warm start."""
    rng = np.random.default_rng(1)
    x = _low_rank(rng)
    u0, s0, vt0 = td.leading_svd(x, 3)
    u1, s1, vt1, start = td.warm_leading_svd(x, 3)
    np.testing.assert_allclose(s1, s0, rtol=1e-12)
    np.testing.assert_allclose((u1 * s1) @ vt1, (u0 * s0) @ vt0, atol=1e-9 * s0[0])
    assert start is not None and start.shape == (220, 3 + td.WARM_SVD_OVERSAMPLE)
    x2 = x + 1e-3 * rng.standard_normal(x.shape)  # a small change, as a refilled gap
    u2, s2, vt2, _ = td.warm_leading_svd(x2, 3, start)
    w0, t0, z0 = td.leading_svd(x2, 3)
    np.testing.assert_allclose(s2, t0, rtol=1e-12)
    np.testing.assert_allclose((u2 * s2) @ vt2, (w0 * t0) @ z0, atol=1e-9 * t0[0])


def test_warm_svd_finds_a_leading_direction_the_warm_block_misses() -> None:
    """A warm block without the largest direction still gives the leading components."""
    sv = np.zeros(64)
    sv[:9] = [100.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]
    x = np.diag(sv)
    b = 3 + td.WARM_SVD_OVERSAMPLE
    start = np.eye(64)[:, 1 : 1 + b]  # coordinates 2 to 9: exact singular directions, not the top
    u, s, vt, _ = td.warm_leading_svd(x, 3, start)
    np.testing.assert_allclose(s, [100.0, 9.0, 8.0], rtol=1e-12)
    np.testing.assert_allclose(np.abs(vt[0, 0]), 1.0, rtol=1e-12)


@pytest.mark.parametrize(
    "gap, slope, off",
    [
        (1e-2, 1e-2, 1e-6),
        (1e-3, 1e-4, 1e-6),
        (1e-4, 1e-5, 1e-3),
        (2e-6, 1e-6, 1e-6),
        (5e-6, 3e-7, 1e-5),
    ],
)
def test_warm_svd_is_accurate_for_close_spectra(gap: float, slope: float, off: float) -> None:
    """Close singular values after the k-th and a nearly right warm start: accurate or Gram's.

    A nearly converged warm block barely moves per iteration where the next singular values are
    close to the k-th, so small progress does not show accuracy; the residual bound does.
    """
    rng = np.random.default_rng(4)
    m, n, k = 400, 300, 3
    u0, _ = np.linalg.qr(rng.standard_normal((m, n)))
    v0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    tail = np.maximum(8.0 - gap - slope * np.arange(n - k), 0.01)
    sv = np.concatenate([[10.0, 9.0, 8.0], tail])
    x = (u0 * sv) @ v0.T
    b = k + td.WARM_SVD_OVERSAMPLE
    start, _ = np.linalg.qr(v0[:, :b] + off * rng.standard_normal((n, b)))
    u, s, vt, _ = td.warm_leading_svd(x, k, start)
    want = (u0[:, :k] * sv[:k]) @ v0[:, :k].T
    np.testing.assert_allclose(s, sv[:k], rtol=1e-12)
    np.testing.assert_allclose((u * s) @ vt, want, atol=1e-9 * sv[0])


def test_warm_svd_falls_back_where_the_split_is_undetermined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tied singular values, small data or no convergence: leading_svd's own answer."""
    rng = np.random.default_rng(2)
    u, _ = np.linalg.qr(rng.standard_normal((300, 3)))
    v, _ = np.linalg.qr(rng.standard_normal((220, 3)))
    tied = (u * [30.0, 30.0, 5.0]) @ v.T
    calls = []
    real = td.leading_svd

    def spy(x: np.ndarray, k: int) -> tuple:
        """Record the shape of each fallback call and run the real one.

        Returns
        -------
        tuple
            The real fallback's components.
        """
        calls.append(x.shape)
        return real(x, k)

    monkeypatch.setattr(td, "leading_svd", spy)
    *_, start = td.warm_leading_svd(tied, 2)
    assert start is None and calls
    calls.clear()
    *_, start = td.warm_leading_svd(rng.standard_normal((30, 20)), 3)  # small: no subspace
    assert start is None and calls
    calls.clear()
    monkeypatch.setattr(td, "WARM_SVD_MAX_ITER", 1)
    *_, start = td.warm_leading_svd(_low_rank(rng), 3)
    assert start is None and calls


@pytest.mark.parametrize("rel", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("warm", [False, True])
def test_warm_svd_components_are_accurate_at_close_interior_gaps(rel: float, warm: bool) -> None:
    """Two leading singular values 1e-2 to 1e-6 apart: each component as accurate as the Gram's.

    roi_svd_trace keeps one of the components, so each must be right, not only their span.
    """
    rng = np.random.default_rng(1)
    m, n, k = 400, 300, 3
    u_true, _ = np.linalg.qr(rng.standard_normal((m, n)))
    v_true, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sv = np.concatenate([[10.0, 10.0 * (1 - rel), 5.0], np.linspace(1.0, 0.01, n - 3)])
    x = (u_true * sv) @ v_true.T
    b = k + td.WARM_SVD_OVERSAMPLE
    start = None
    if warm:
        start, _ = np.linalg.qr(v_true[:, :b] + 1e-3 * rng.standard_normal((n, b)))
    *_, vt, sub = td.warm_leading_svd(x, k, start)
    assert sub is not None  # not a fallback

    def sines(rows: np.ndarray) -> np.ndarray:
        """Return the sine of each row's angle to its exact right singular vector.

        Returns
        -------
        ndarray
            One per component.
        """
        return np.array([
            np.linalg.norm(r - (r @ v_true[:, i]) * v_true[:, i]) for i, r in enumerate(rows)
        ])

    gram = sines(td.leading_svd(x, k)[2])
    assert np.all(sines(vt) <= np.maximum(10 * gram, 1e-10))


def test_the_budget_leaves_small_rois_to_the_gram_svd() -> None:
    """Few iterations cost as much as a Gram SVD of a small ROI, hundreds for a soma ROI."""
    assert REAL_BUDGET(64, 4830, 16) < 30 <= REAL_BUDGET(1024, 4830, 16)
    assert REAL_BUDGET(6053, 4830, 16) == td.WARM_SVD_MAX_ITER
    sizes = [64, 128, 256, 512, 1024, 2048]
    budgets = [REAL_BUDGET(m, 4830, 16) for m in sizes]
    assert budgets == sorted(budgets)
    assert REAL_BUDGET(300, 4830, 8) >= REAL_BUDGET(300, 4830, 16)  # a narrower block is cheaper


def test_small_rois_go_to_the_gram_svd_and_slow_ones_stop_at_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the real budget, small data skip the iteration; slow convergence stops at the budget."""
    monkeypatch.setattr(td, "WARM_SVD_MIN_ITER", 30)
    monkeypatch.setattr(td, "warm_svd_budget", REAL_BUDGET)
    rng = np.random.default_rng(5)
    products = []
    real_qr = np.linalg.qr

    def qr(a: np.ndarray, *args: object, **kwargs: object) -> tuple:
        """Count the iterations by their QR factorizations.

        Returns
        -------
        tuple
            The real factorization.
        """
        products.append(a.shape)
        return real_qr(a, *args, **kwargs)

    x = _low_rank(rng, 300, 220)  # 19 iterations cost a Gram SVD: not worth starting
    monkeypatch.setattr(np.linalg, "qr", qr)
    u, s, vt, start = td.warm_leading_svd(x, 3)
    assert start is None and not products
    np.testing.assert_array_equal(s, td.leading_svd(x, 3)[1])
    # converging at a rate of 1 - 1e-6 per iteration: the budget, then the Gram SVD
    m, n = 1100, 900
    u_true, _ = real_qr(rng.standard_normal((m, n)))
    v_true, _ = real_qr(rng.standard_normal((n, n)))
    sv = np.concatenate([[10.0, 9.0, 8.0], 8.0 * (1 - 1e-6) - np.linspace(0.0, 7.0, n - 3)])
    x = (u_true * sv) @ v_true.T
    budget = REAL_BUDGET(m, n, 8)
    assert 30 <= budget < td.WARM_SVD_MAX_ITER
    *_, start = td.warm_leading_svd(x, 3)
    assert start is None and len(products) == budget + 1  # the start block, then one per iteration


@pytest.mark.parametrize("rank", [0, 2])
def test_warm_svd_falls_back_at_once_for_zero_or_rank_deficient_data(
    monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    """A blank ROI (all zeros) or one of rank below k falls back after one product, not 200."""
    rng = np.random.default_rng(rank)
    x = np.zeros((300, 220))
    if rank:
        x = rng.standard_normal((300, rank)) @ rng.standard_normal((rank, 220))
    products = []
    real_qr = np.linalg.qr

    def qr(a: np.ndarray, *args: object, **kwargs: object) -> tuple:
        """Count the iterations by their QR factorizations.

        Returns
        -------
        tuple
            The real factorization.
        """
        products.append(a.shape)
        return real_qr(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "qr", qr)
    u, s, vt, start = td.warm_leading_svd(x, 3, np.linalg.qr(rng.standard_normal((220, 8)))[0])
    monkeypatch.setattr(np.linalg, "qr", real_qr)
    assert start is None and len(products) <= 3  # the start block, the first block, the first Ritz
    want = td.leading_svd(x, 3)
    np.testing.assert_array_equal(s, want[1])
    np.testing.assert_array_equal(u, want[0])


def test_nansvd_with_warm_svds_matches_the_gram_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gap-filling iterations give the same components and ROI trace to rounding."""
    rng = np.random.default_rng(3)
    d = _low_rank(rng, 400, 500) + 100.0
    d[rng.random(d.shape) < 0.02] = np.nan  # scattered gaps
    d[:30, 200:260] = np.nan  # a block of gaps in some pixels
    got = td.nansvd(d, 3, 10, 0.33)
    trace = td.roi_svd_trace(d, 0.33)

    def gram(x: np.ndarray, k: int, start: np.ndarray | None = None) -> tuple:
        """Take the components from the Gram matrix, as before the warm SVDs.

        Returns
        -------
        tuple
            The components and no subspace.
        """
        return (*td.leading_svd(x, k), None)

    monkeypatch.setattr(td, "warm_leading_svd", gram)
    want = td.nansvd(d, 3, 10, 0.33)
    np.testing.assert_allclose(got[1], want[1], rtol=1e-10)
    np.testing.assert_allclose(
        (got[0] * got[1]) @ got[2].T, (want[0] * want[1]) @ want[2].T, atol=1e-8 * want[1][0]
    )
    np.testing.assert_array_equal(got[3], want[3])
    np.testing.assert_allclose(trace, td.roi_svd_trace(d, 0.33), rtol=1e-10, atol=1e-10)
