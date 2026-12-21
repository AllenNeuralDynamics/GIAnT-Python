"""Faster registration statistics give the same numbers as the code they replace (bit for bit)."""

from __future__ import annotations

import numpy as np
import pytest

from giant_python.registration.stats.geometry import _pair_sums


def _pair_products_reference(
    w_first: np.ndarray, w_partner: np.ndarray, cmin: np.ndarray, lag: int, n_first: int
) -> np.ndarray:
    """Return the per-sample kernel products as formed before GIAnT-Python's frame restriction.

    Returns
    -------
    np.ndarray
        (3, n_first, P, k) products, every frame formed.
    """
    n, _, k = w_first.shape
    out = np.zeros((3, n_first) + w_first.shape[1:])
    m = max(0, min(n_first, n - lag))
    if m == 0:
        return out
    wa = w_first[:m]
    shift = cmin[lag : lag + m] - cmin[:m]
    kk = np.arange(k)[None, None, :] - shift[:, :, None]
    inside = (kk >= 0) & (kk < k)
    wb = np.take_along_axis(w_partner[lag : lag + m], np.clip(kk, 0, k - 1), 2)
    wb = np.where(inside, wb, 0.0)
    out[0, :m] = wa * wb
    out[1, :m] = wa * wa * wb
    out[2, :m] = wa * wb * wb
    return out


@pytest.mark.parametrize("lag", [1, 3, 9, 40])
def test_pair_sums_of_a_group_equal_the_full_products(lag: int) -> None:
    """Only the group's own frames are formed; the sums equal the full products' bit for bit."""
    rng = np.random.default_rng(lag)
    n, p, k = 37, 23, 4
    w = rng.random((n, p, k))
    w[rng.random((n, p, k)) < 0.3] = 0.0
    cmin = np.cumsum(rng.integers(0, 2, (n, p)), axis=0)
    group = rng.random((n, p, k)) < 0.4
    group[5:12] = False  # frames without the group's samples
    wg = np.where(group, w, 0.0)
    frames = np.flatnonzero(group[:30].any(axis=(1, 2)))
    want = _pair_products_reference(wg, w, cmin, lag, 30).sum(3)
    np.testing.assert_array_equal(_pair_sums(wg, w, cmin, lag, 30, frames), want)
    np.testing.assert_array_equal(_pair_sums(wg, w, cmin, lag, 30), want)
