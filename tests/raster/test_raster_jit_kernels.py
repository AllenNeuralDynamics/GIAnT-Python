"""The compiled loader kernels give the torch code's numbers bit for bit (skipped without numba)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from giant_python.extraction.raster import jit_kernels, trial_data

pytestmark = pytest.mark.skipif(not jit_kernels.AVAILABLE, reason="numba is not installed")


def _case(seed: int, n_ch: int = 2) -> tuple:
    """Return interpolation inputs with NaN rows, points off the image and whole-pixel motion.

    Returns
    -------
    tuple
        (values, weight, weight2, tpos, shape, r_d, c_d, m_r, m_c) as torch tensors on the CPU.
    """
    rng = np.random.default_rng(seed)
    n1, n2, n_f = 9, 13, 17
    n_rows = n1 * n2 // 2
    values = rng.normal(5.0, 2.0, (n_ch, n_rows + 1, n_f))
    weight = rng.uniform(0.0, 2.0, (n_rows + 1, n_f))
    weight[rng.random((n_rows + 1, n_f)) < 0.1] = 0.0  # frames without samples
    weight2 = weight * rng.uniform(0.1, 1.0, weight.shape)
    values[:, n_rows] = np.nan
    weight[n_rows] = np.nan
    weight2[n_rows] = np.nan
    tpos = np.full(n1 * n2 + 1, n_rows, dtype=np.int64)
    tpos[1 + rng.choice(n1 * n2, n_rows, replace=False)] = np.arange(n_rows)
    r_d = rng.uniform(-1.0, n1 + 2.0, 40)
    c_d = rng.uniform(-1.0, n2 + 2.0, 40)
    r_d[:5], c_d[:5] = np.round(r_d[:5]), np.round(c_d[:5])
    m_r = rng.normal(0.0, 1.2, n_f)
    m_c = rng.normal(0.0, 1.2, n_f)
    m_r[3], m_c[3] = 1.0, -2.0  # whole-pixel motion: ceil equals floor
    t = torch.from_numpy
    return t(values), t(weight), t(weight2), t(tpos), (n1, n2), t(r_d), t(c_d), t(m_r), t(m_c)


@pytest.mark.parametrize("with_w2", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compiled_interpolation_equals_torch(
    monkeypatch: pytest.MonkeyPatch, seed: int, with_w2: bool
) -> None:
    """Values and variance multipliers: the same bits as the torch code, NaN where it has NaN."""
    values, weight, weight2, tpos, shape, r_d, c_d, m_r, m_c = _case(seed)
    w2 = weight2 if with_w2 else None
    got_y, got_fq = trial_data._interpolate(
        values, weight, tpos, shape, r_d, c_d, m_r, m_c, w2, 1.37
    )
    monkeypatch.setattr(trial_data, "_jit_ok", lambda *a: False)
    want_y, want_fq = trial_data._interpolate(
        values, weight, tpos, shape, r_d, c_d, m_r, m_c, w2, 1.37
    )
    assert torch.isnan(want_y).any() and torch.isnan(want_fq).any()
    torch.testing.assert_close(got_y, want_y, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(got_fq, want_fq, rtol=0, atol=0, equal_nan=True)


def test_compiled_interpolation_needs_cpu_64_bit_tensors() -> None:
    """Float32 tensors (or a GPU) take the torch code."""
    values, weight, weight2, tpos, shape, r_d, c_d, m_r, m_c = _case(0)
    assert trial_data._jit_ok(values, weight, None, tpos, r_d, c_d, m_r, m_c)
    assert not trial_data._jit_ok(values.float(), weight, None, tpos, r_d, c_d, m_r, m_c)
