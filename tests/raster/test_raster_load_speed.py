"""Faster trial loading gives the same numbers as the code it replaces (bit for bit)."""

from __future__ import annotations

import numpy as np
import pytest

from giant_python.extraction.raster import baseline_map as bm
from giant_python.extraction.raster.alignment import _keys_weights


def _bilinear_reference(stack: np.ndarray, rc: np.ndarray, min_weight: float = 0.5) -> tuple:
    """sample_bilinear as it was before the sparse fast path (one neighbour at a time).

    Returns
    -------
    tuple
        (values (n, frames), weight (n,)).
    """
    n_t, n_r, n_c = stack.shape
    n = rc.shape[0]
    r0 = np.floor(rc[:, 0]).astype(np.int64)
    c0 = np.floor(rc[:, 1]).astype(np.int64)
    fr, fc = rc[:, 0] - r0, rc[:, 1] - c0
    corners = (
        (0, 0, (1 - fr) * (1 - fc)),
        (1, 0, fr * (1 - fc)),
        (0, 1, (1 - fr) * fc),
        (1, 1, fr * fc),
    )
    flat = stack.reshape(n_t, -1)
    num, den = np.zeros((n, n_t)), np.zeros((n, n_t))
    for dr, dc, w in corners:
        r, c = r0 + dr, c0 + dc
        inside = (r >= 0) & (r < n_r) & (c >= 0) & (c < n_c) & (w > 0)
        k = np.flatnonzero(inside)
        v = flat[:, r[k] * n_c + c[k]].T.astype(np.float64)
        ok = np.isfinite(v)
        num[k] += np.where(ok, v, 0.0) * w[k, None]
        den[k] += ok * w[k, None]
    good = den >= min_weight - 1e-12
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(good, num / den, np.nan)
    return out, den.min(1) if n_t else np.zeros(n)


def _cubic_reference(stack: np.ndarray, rc: np.ndarray, clamp: bool) -> np.ndarray:
    """sample_spatial's bicubic step as it was before the sparse fast path.

    Returns
    -------
    ndarray
        (n, frames) values.
    """
    out, _ = _bilinear_reference(stack, rc)
    n_t, n_r, n_c = stack.shape
    r0 = np.floor(rc[:, 0]).astype(np.int64)
    c0 = np.floor(rc[:, 1]).astype(np.int64)
    sel = np.flatnonzero((r0 >= 1) & (r0 + 2 < n_r) & (c0 >= 1) & (c0 + 2 < n_c))
    flat = stack.reshape(n_t, -1)
    ri, ci = r0[sel], c0[sel]
    wr = _keys_weights(rc[sel, 0] - ri)
    wc = _keys_weights(rc[sel, 1] - ci)
    acc = np.zeros((sel.size, n_t))
    all_ok = np.ones((sel.size, n_t), dtype=bool)
    lo2 = np.full((sel.size, n_t), np.inf)
    for ia, dr in enumerate((-1, 0, 1, 2)):
        for ib, dc in enumerate((-1, 0, 1, 2)):
            v = flat[:, (ri + dr) * n_c + (ci + dc)].T.astype(np.float64)
            fin = np.isfinite(v)
            all_ok &= fin
            acc += np.where(fin, v, 0.0) * (wr[ia] * wc[ib])[:, None]
            if clamp and dr in (0, 1) and dc in (0, 1):
                lo2 = np.where(fin, np.minimum(lo2, v), lo2)
    if clamp:
        acc = np.maximum(acc, np.minimum(0.0, lo2))
    out[sel] = np.where(all_ok, acc, out[sel])
    return out


def _case(seed: int = 3, dtype: type = np.float16) -> tuple[np.ndarray, np.ndarray]:
    """Return a stack with NaN pixels (always, or in some frames) and positions around it.

    Returns
    -------
    tuple
        (stack (frames, rows, cols), positions (n, 2)).
    """
    rng = np.random.default_rng(seed)
    stack = rng.normal(5.0, 3.0, (37, 14, 19)).astype(dtype)
    stack[:, 3, 4] = np.nan  # never a value
    stack[5:9, 8, 10] = np.nan  # some frames without one
    stack[:, 0, :] = np.nan  # an edge without values
    rc = np.column_stack([rng.uniform(-1.5, 14.5, 400), rng.uniform(-1.5, 19.5, 400)])
    rc[:20] = np.round(rc[:20])  # whole pixels: zero-weight neighbours
    rc[20:30] = [[8.3, 10.6]] * 10  # around the pixel with NaN in some frames
    return stack, rc


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("block", [7, 2048])
def test_bilinear_fast_path_is_bit_identical(dtype: type, block: int) -> None:
    """The sparse product gives the per-neighbour sums exactly, NaN pixels and edges included."""
    stack, rc = _case(dtype=dtype)
    ref, ref_w = _bilinear_reference(stack, rc)
    got, got_w = bm.sample_bilinear(stack, rc, block=block)
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(got_w, ref_w)


@pytest.mark.parametrize("method", ["cubic", "cubic_clamped"])
@pytest.mark.parametrize("block", [5, 2048])
def test_cubic_fast_path_is_bit_identical(method: str, block: int) -> None:
    """Bicubic samples (clamped or not) equal the per-neighbour loop's, fallback included."""
    stack, rc = _case(seed=7)
    ref = _cubic_reference(stack, rc, clamp=method == "cubic_clamped")
    got, _ = bm.sample_spatial(stack, rc, block=block, method=method)
    np.testing.assert_array_equal(got, ref)


def test_sampling_without_values() -> None:
    """No neighbour with a value: NaN samples, zero weight."""
    stack, rc = _case()
    got, w = bm.sample_spatial(np.full((4, 6, 6), np.nan), rc[:5] % 5, method="cubic_clamped")
    assert np.isnan(got).all() and not w.any()
    far, w = bm.sample_bilinear(stack, rc[:3] + 100.0)
    assert np.isnan(far).all() and not w.any()


def test_gather_parts_bound_the_copy_and_keep_the_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    """A small byte budget splits blocks into parts that fit it; the samples stay the same bits."""
    stack, rc = _case(seed=7)
    ref_lin, ref_w = bm.sample_bilinear(stack, rc)
    ref_cub, _ = bm.sample_spatial(stack, rc, method="cubic_clamped")
    budget = 6 * stack.shape[0] * 8  # six pixels' rows
    idx = np.arange(40).reshape(10, 4) * 3
    parts = bm._gather_parts(idx, stack.shape[0], budget)
    assert [p.start for p in parts] == sorted(p.start for p in parts) and parts[-1].stop == 10
    for p in parts:
        used = np.unique(idx[p][idx[p] >= 0]).size
        assert p.stop - p.start == 1 or used * stack.shape[0] * 8 <= budget
    monkeypatch.setattr(bm, "GATHER_BYTES", budget)
    lin, w = bm.sample_bilinear(stack, rc)
    cub, _ = bm.sample_spatial(stack, rc, method="cubic_clamped")
    np.testing.assert_array_equal(lin, ref_lin)
    np.testing.assert_array_equal(w, ref_w)
    np.testing.assert_array_equal(cub, ref_cub)
