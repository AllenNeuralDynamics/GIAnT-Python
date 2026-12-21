"""Optional compiled (numba) kernels of the trial loader.

When numba is installed (``pip install giant-python[fast]``), these kernels replace loops of
whole-array torch operations with one pass over the data. Each does the same float64 operations in
the same order as the code it replaces (numba without ``fastmath`` does not contract or reorder
them), so the results are the same bits; without numba, or with ``GIANT_NO_NUMBA=1`` in the
environment, the torch code runs.

The kernels run serially and release the GIL: SILo's loaders call them from several threads at once.
"""

from __future__ import annotations

import math
import os

import numpy as np

try:
    if os.environ.get("GIANT_NO_NUMBA", "").strip() not in ("", "0"):
        raise ImportError("GIANT_NO_NUMBA is set")
    import numba
except ImportError:  # pragma: no cover - depends on the environment
    numba = None

AVAILABLE = numba is not None
"""Whether the compiled kernels are used."""


def _interp_points(
    values: np.ndarray,
    weight: np.ndarray,
    weight2: np.ndarray,
    has_w2: bool,
    tpos: np.ndarray,
    n1: int,
    n2: int,
    r_d: np.ndarray,
    c_d: np.ndarray,
    m_r: np.ndarray,
    m_c: np.ndarray,
    kernel_scale: float,
    y: np.ndarray,
    fq: np.ndarray,
) -> None:  # pragma: no cover - compiled; tested through interpolate_points
    """Fill y and fq as ``trial_data._interpolate`` forms them (see :func:`interpolate_points`)."""
    n_ch = values.shape[0]
    for q in range(r_d.shape[0]):
        for f in range(m_r.shape[0]):
            r = r_d[q] + m_r[f]
            c = c_d[q] + m_c[f]
            rf = np.floor(r)
            cf = np.floor(c)
            fr = r - rf
            fc = c - cf
            rc = np.ceil(r)
            cc = np.ceil(c)
            den = 0.0
            num2 = 0.0
            for k in range(4):
                if k == 0:
                    rk, ck, w = rf, cf, (1 - fc) * (1 - fr)
                elif k == 1:
                    rk, ck, w = rf, cc, fc * (1 - fr)
                elif k == 2:
                    rk, ck, w = rc, cf, (1 - fc) * fr
                else:
                    rk, ck, w = rc, cc, fc * fr
                ok = (rk >= 1) and (rk <= n1) and (ck >= 1) and (ck <= n2)
                row = tpos[np.int64(((rk - 1) * n2 + ck) * (1.0 if ok else 0.0))]
                wf = weight[row, f] * w
                if has_w2:
                    w2f = weight2[row, f] * w
                    num2 = w2f if k == 0 else num2 + w2f
                for ch in range(n_ch):
                    term = values[ch, row, f] * wf
                    y[ch, q, f] = term if k == 0 else y[ch, q, f] + term
                den = wf if k == 0 else den + wf
            for ch in range(n_ch):
                y[ch, q, f] = y[ch, q, f] / den
            if has_w2:
                v = num2 * kernel_scale / (den * den)
                if not (den > 0) or math.isinf(v):
                    v = np.nan
            else:
                v = 1.0 / den
                if math.isinf(v):
                    v = np.nan
            fq[q, f] = v


if AVAILABLE:
    # error_model="numpy": x / 0 gives inf or NaN, as in torch (Python semantics would raise)
    _interp_points_jit = numba.njit(cache=True, nogil=True, error_model="numpy")(_interp_points)


def interpolate_points(
    values: np.ndarray,
    weight: np.ndarray,
    weight2: np.ndarray | None,
    tpos: np.ndarray,
    shape: tuple[int, int],
    r_d: np.ndarray,
    c_d: np.ndarray,
    m_r: np.ndarray,
    m_c: np.ndarray,
    kernel_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear interpolation of frames at moving points, compiled (``trial_data._interpolate``).

    Parameters
    ----------
    values : ndarray of float64, shape (channels, rows, frames)
        Frame values per row of the pixel table (NaN in the last row, for pixels outside).
    weight, weight2 : ndarray of float64, shape (rows, frames)
        Summed kernel weights and, optionally, summed squared weights.
    tpos : ndarray of int64
        Row of each one-based row-major pixel of the trimmed image (entry 0: outside).
    shape : (int, int)
        The trimmed image.
    r_d, c_d : ndarray of float64, shape (points,)
        The points' one-based rows and columns.
    m_r, m_c : ndarray of float64, shape (frames,)
        The frames' motion.
    kernel_scale : float
        Pooling-conserved temporal kernel scale (with weight2).

    Returns
    -------
    y : ndarray of float64, shape (channels, points, frames)
    fq : ndarray of float64, shape (points, frames)
        As ``trial_data._weighted_sum`` returns them.

    Raises
    ------
    RuntimeError
        If numba is not available.
    """
    if not AVAILABLE:
        raise RuntimeError("numba is not available")
    y = np.empty((values.shape[0], r_d.shape[0], m_r.shape[0]))
    fq = np.empty((r_d.shape[0], m_r.shape[0]))
    _interp_points_jit(
        values,
        weight,
        weight if weight2 is None else weight2,
        weight2 is not None,
        tpos,
        int(shape[0]),
        int(shape[1]),
        r_d,
        c_d,
        m_r,
        m_c,
        float(kernel_scale),
        y,
        fq,
    )
    return y, fq
