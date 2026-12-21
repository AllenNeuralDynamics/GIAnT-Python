"""The solver's faster numerics give the values of the straightforward ones.

Each test keeps a reference implementation (the code these replaced) and
compares on random data shaped like a subproblem's.
"""

import math
import warnings

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from giant_python.extraction.raster import solver_baseline as sb
from giant_python.extraction.raster.solver_setup import SolverParams

P = SolverParams()


def _finv(rng: np.random.Generator, n_px: int = 40, n_t: int = 900) -> np.ndarray:
    """Return a variance multiplier with filled (1000 x) samples, like the loader's.

    Returns
    -------
    np.ndarray
        (pixels, frames).
    """
    f = rng.uniform(0.5, 2.0, (n_px, n_t))
    f[rng.random(f.shape) < 0.02] *= 1000.0
    return f


def _spline_reference(
    y: np.ndarray,
    finv: np.ndarray,
    params: SolverParams,
    min_baseline: float,
    active_mask: np.ndarray | None = None,
    shared_drift: np.ndarray | None = None,
    n_irls: int = 3,
) -> np.ndarray:
    """Return fit_ch2_bspline_baseline as one sparse solve per pixel (the code it replaced).

    Returns
    -------
    np.ndarray
        The baseline (pixels, frames).
    """
    n_px, n_t = y.shape
    delta = max(4.0, params.baseline_window_ch2_s * params.analyze_hz * params.baseline_knot_factor)
    basis = sb.bspline_basis(n_t, delta).tocsr()
    n_sp = basis.shape[1]
    pen = sparse.csr_matrix(sb.curvature_penalty(n_sp) * (params.baseline_penalty * delta))
    if shared_drift is not None:
        x = sparse.hstack([basis, sparse.csc_matrix(shared_drift[:, None])], format="csr")
        pen = sparse.block_diag([pen, sparse.csr_matrix([[1e-4 * n_t]])], format="csr")
    else:
        x = basis
    xt = x.T.tocsr()
    ridge = sparse.eye(x.shape[1], format="csr") * 1e-6
    obs = sb._compute_observed_finv_mask(finv) & np.isfinite(y)
    w_base = np.where(obs, 1.0 / finv, 0.0)
    yc = np.where(obs, y, 0.0)
    if active_mask is not None:
        w = np.where(active_mask, w_base * 1e-4, w_base)
        passes = 1
    else:
        w, passes = w_base.copy(), n_irls
    out = np.empty((n_px, n_t))
    for it in range(passes):
        for p in range(n_px):
            wp = w[p]
            if wp.sum() <= 0:
                out[p] = min_baseline
                continue
            gram = (xt @ x.multiply(wp[:, None]) + wp.sum() / n_t * pen + ridge).tocsc()
            out[p] = x @ spsolve(gram, xt @ (wp * yc[p]))
        if active_mask is None and it + 1 < passes:
            resid = yc - out
            for p in range(n_px):
                ok = obs[p]
                if ok.sum() < 8:
                    continue
                r = resid[p, ok]
                neg = r[r <= 0]
                sd = (
                    math.sqrt(np.mean(neg * neg))
                    if neg.size >= 4
                    else 1.4826 * np.median(np.abs(r - np.median(r)))
                )
                if not (math.isfinite(sd) and sd > 0):
                    continue
                th = 1.5 * sd
                w[p] = w_base[p] * np.where(resid[p] > th, th / np.maximum(resid[p], th), 1.0)
    return np.fmax(min_baseline, out)


@pytest.mark.parametrize("variant", ["plain", "drift", "mask"])
def test_spline_baseline_equals_per_pixel_solves(variant: str) -> None:
    """The batched normal equations give the per-pixel sparse solves' baseline."""
    rng = np.random.default_rng(1)
    finv = _finv(rng)
    y = rng.poisson(3.0 + np.sin(np.arange(900) / 90.0)[None], finv.shape).astype(np.float64)
    y[:, 400:420] += 30.0  # a transient for the reweighting
    kw = {}
    if variant == "drift":
        kw["shared_drift"] = np.cos(np.arange(900) / 50.0) * 0.1
    if variant == "mask":
        kw["active_mask"] = rng.random(y.shape) < 0.05
    want = _spline_reference(y, finv, P, 0.01, **kw)
    got = sb.fit_ch2_bspline_baseline(y, finv, P, min_baseline=0.01, **kw)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_row_outer_products() -> None:
    """Row t of the products holds x[t, a] * x[t, b] at a * n + b."""
    rng = np.random.default_rng(2)
    x = sparse.random(30, 5, density=0.4, random_state=3, format="csr")
    out = sb._row_outer_products(x).toarray().reshape(30, 5, 5)
    d = x.toarray()
    np.testing.assert_allclose(out, d[:, :, None] * d[:, None, :])
    w = rng.random((4, 30))
    np.testing.assert_allclose(
        (w @ sb._row_outer_products(x)).reshape(4, 5, 5), np.einsum("pt,ta,tb->pab", w, d, d)
    )


@pytest.mark.parametrize("stat", ["median", "percentile"])
def test_masked_row_stat_is_numpys(stat: str) -> None:
    """The same values as numpy's nan-function, bit for bit, with and without masked rows."""
    rng = np.random.default_rng(4)
    v = rng.random((50, 333))
    mask = np.ones(v.shape, dtype=bool)
    mask[3, 10:20] = False
    mask[7] = False  # a row with nothing
    ref_vals = np.where(mask, v, np.nan)
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        want = (
            np.nanmedian(ref_vals, axis=1)
            if stat == "median"
            else np.nanpercentile(ref_vals, 10, axis=1)
        )
    got = sb.masked_row_stat(v, mask, stat, 10)
    np.testing.assert_array_equal(got, want)
    # one row of values for every row of the mask, as numpy's where broadcasts it
    row = v[:1]
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        ref = np.where(mask, row, np.nan)
        want_b = (
            np.nanmedian(ref, axis=1) if stat == "median" else np.nanpercentile(ref, 10, axis=1)
        )
    np.testing.assert_array_equal(sb.masked_row_stat(row, mask, stat, 10), want_b)


def test_observed_mask_is_cached_by_contents() -> None:
    """The same contents give the same (read-only) mask; changed contents are recomputed."""
    rng = np.random.default_rng(5)
    f = _finv(rng)
    a = sb._observed_finv_mask(f)
    np.testing.assert_array_equal(a, sb._compute_observed_finv_mask(f))
    assert sb._observed_finv_mask(f) is a
    assert sb._observed_finv_mask(f.copy()) is a  # equal contents
    assert not a.flags.writeable
    # a change that keeps the sum: swap a filled and an observed sample of one row
    row = int(np.flatnonzero((f > 100).any(1))[0])
    i = int(np.flatnonzero(f[row] > 100)[0])
    j = int(np.flatnonzero(f[row] < 100)[0])
    f[row, i], f[row, j] = f[row, j], f[row, i]
    b = sb._observed_finv_mask(f)
    np.testing.assert_array_equal(b, sb._compute_observed_finv_mask(f))
    assert b[row, i] and not b[row, j]
    # empty arrays are not cached (and give an empty mask)
    assert sb._observed_finv_mask(np.ones((0, 5))).shape == (0, 5)
    assert sb._observed_finv_mask(np.ones((3, 0))).shape == (3, 0)


def test_spline_long_recordings_and_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-pixel sparse path (many basis columns) and pixel chunks give the same baseline."""
    rng = np.random.default_rng(7)
    finv = _finv(rng)
    y = rng.poisson(3.0, finv.shape).astype(np.float64)
    want = _spline_reference(y, finv, P, 0.01)
    monkeypatch.setattr(sb, "_SPLINE_CHUNK_ENTRIES", 100)
    np.testing.assert_allclose(
        sb.fit_ch2_bspline_baseline(y, finv, P, min_baseline=0.01), want, rtol=1e-10, atol=1e-12
    )
    monkeypatch.setattr(sb, "_SPLINE_BATCH_MAX_COLS", 0)
    np.testing.assert_allclose(
        sb.fit_ch2_bspline_baseline(y, finv, P, min_baseline=0.01), want, rtol=1e-10, atol=1e-12
    )


def _wls_reference(yb: np.ndarray, finv: np.ndarray, h: np.ndarray, resid_var: np.ndarray) -> tuple:
    """Return _per_frame_wls_traces with the normal matrices summed by einsum (the replaced code).

    Returns
    -------
    tuple
        (z, cov, obs).
    """
    fin = np.isfinite(finv) & (finv > 0)
    sub_ref = float(np.nanpercentile(finv[fin], 10))
    row_ref = np.nanpercentile(np.where(fin, finv, np.nan), 10, axis=1, keepdims=True)
    obs_pf = np.isfinite(yb) & fin & (finv <= 50.0 * np.minimum(row_ref, 5.0 * sub_ref))
    obs_ref = np.nanmedian(np.where(obs_pf, finv, np.nan), axis=1)
    rv_scale = resid_var / obs_ref
    inv_rv = 1.0 / resid_var
    info_ref = np.einsum("pk,p,pk->k", h, inv_rv, h)
    w = np.where(obs_pf, 1.0 / (rv_scale[:, None] * finv), 0.0)
    nt = np.einsum("pk,pt,pl->tkl", h, w, h)
    rhs = np.einsum("pk,pt,pt->tk", h, w, np.where(obs_pf, yb, 0.0))
    cov = np.einsum("pk,pt,pk->tk", h, obs_pf * inv_rv[:, None], h)
    return sb._solve_wls_block(nt, rhs, cov >= 0.5 * info_ref[None, :])


def test_per_frame_wls_equals_the_einsum_sums() -> None:
    """Pair products by matrix products give the einsum normal equations' traces."""
    rng = np.random.default_rng(6)
    n_px, n_t = 60, 700
    rows = np.arange(n_px)
    h = np.stack(
        [np.exp(-((rows - c) ** 2) / 20.0) * (np.abs(rows - c) < 12) for c in (10, 18, 45)], 1
    )
    h /= h.sum(0)
    finv = _finv(rng, n_px, n_t)
    yb = rng.normal(size=(n_px, n_t)) + h @ rng.exponential(5.0, (3, n_t))
    resid_var = rng.uniform(0.5, 1.5, n_px)
    z, cov, obs = sb._per_frame_wls_traces(yb, finv, h, resid_var, block_frames=128)
    zr, cr, orf = _wls_reference(yb, finv, h, resid_var)
    np.testing.assert_allclose(z, zr.T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cov, cr.T, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(obs, orf.T)


def test_huber_reweighting_edge_cases_match_the_loop() -> None:
    """The vectorized asymmetric Huber rule equals the per-row loop it replaced.

    Rows: ordinary; fewer than 8 observed samples (weights kept); all residuals zero (SD 0, kept);
    fewer than 4 residuals at or below zero (the MAD fallback).
    """
    rng = np.random.default_rng(9)
    n_t = 60
    resid = rng.normal(size=(5, n_t))
    obs = np.ones(resid.shape, dtype=bool)
    obs[1, 7:] = False  # 7 observed samples
    resid[2] = 0.0  # SD 0
    resid[3] = np.abs(resid[3]) + 0.1
    resid[3, :3] = -0.5  # 3 negatives: the MAD fallback
    resid[4, ::7] = 5.0  # transients
    w_prev = rng.uniform(0.5, 1.0, resid.shape)
    w_base = rng.uniform(0.5, 1.0, resid.shape)
    want = w_prev.copy()
    for p in range(resid.shape[0]):
        ok = obs[p]
        if ok.sum() < 8:
            continue
        r = resid[p, ok]
        neg = r[r <= 0.0]
        sd = (
            math.sqrt(np.mean(neg * neg))
            if neg.size >= 4
            else 1.4826 * float(np.median(np.abs(r - np.median(r))))
        )
        if not (math.isfinite(sd) and sd > 0.0):
            continue
        th = 1.5 * sd
        want[p] = w_base[p] * np.where(resid[p] > th, th / np.maximum(resid[p], th), 1.0)
    scale, use = sb._asymmetric_huber_scale(resid, obs)
    got = np.where(use[:, None], w_base * scale, w_prev)
    np.testing.assert_allclose(got, want, rtol=1e-13)
    assert use.tolist() == [True, False, False, True, True]


@pytest.mark.parametrize(
    "stat, q",
    [
        ("median", 50.0),
        ("percentile", 10.0),
        ("percentile", 0.0),
        ("percentile", 100.0),
        ("percentile", 37.3),
    ],
)
def test_masked_row_stat_partial_rows_equal_numpy(stat: str, q: float) -> None:
    """Rows with masked-out values (sorted all at once) give numpy's NaN functions' bits."""
    rng = np.random.default_rng(11)
    for shape, scale in (((9, 7), 1.0), ((13, 640), 1e5), ((5, 1201), 1e-3)):
        v = rng.normal(0.0, scale, shape)
        v[2] = np.round(v[2], 1)  # ties
        m = rng.random(shape) < 0.6
        m[0] = False  # no value: NaN
        m[1] = False
        m[1, 3] = True  # one value
        got = sb.masked_row_stat(v, m, stat, q)
        w = np.where(m, v, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(w, axis=1) if stat == "median" else np.nanpercentile(w, q, axis=1)
        np.testing.assert_array_equal(got, ref)


def test_row_statistics_and_reweighting_in_chunks_are_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny row chunks (long recordings) give the same row statistics and spline baselines."""
    rng = np.random.default_rng(4)
    v = rng.normal(0.0, 1.0, (23, 301))
    m = rng.random(v.shape) < 0.7
    m[:5] = True  # full rows too
    want = [sb.masked_row_stat(v, m, "median"), sb.masked_row_stat(v, m, "percentile", 10.0)]
    monkeypatch.setattr(sb, "ROW_CHUNK_BYTES", 3 * 301 * 8)  # three rows at a time
    assert sb._rows_per_chunk(301) == 3
    np.testing.assert_array_equal(sb.masked_row_stat(v, m, "median"), want[0])
    np.testing.assert_array_equal(sb.masked_row_stat(v, m, "percentile", 10.0), want[1])


def test_spline_reweighting_in_chunks_is_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Huber reweighting in chunks of pixels gives the same baseline bit for bit."""
    rng = np.random.default_rng(1)
    finv = _finv(rng)
    y = rng.poisson(3.0 + np.sin(np.arange(900) / 90.0)[None], finv.shape).astype(np.float64)
    y[:, 400:420] += 30.0
    want = sb.fit_ch2_bspline_baseline(y, finv, P, min_baseline=0.01)
    monkeypatch.setattr(sb, "ROW_CHUNK_BYTES", 2 * 900 * 8)  # two pixels at a time
    np.testing.assert_array_equal(sb.fit_ch2_bspline_baseline(y, finv, P, min_baseline=0.01), want)
