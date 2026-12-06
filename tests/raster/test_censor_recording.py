"""Tests of the censor decided on a whole recording (prototype)."""

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.extraction.raster.censor_recording import (
    PATTERN_ONE,
    PATTERN_TWO,
    PATTERN_UNCLEAR,
    censored_images,
    decide_path,
    pooled_thresholds,
    to_consensus,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
)


def _events(rows, cols, u, m_major, m_minor, theta=0.0, sharp=0.3, decay=0.4):
    """Recorded maxima at ``(rows, cols)`` (their centroids there)."""
    n = len(rows)

    def full(x):
        """``x`` repeated for every event."""
        return np.broadcast_to(np.asarray(x, float), (n,)).copy()

    return dict(
        row=np.asarray(rows, int),
        col=np.asarray(cols, int),
        u=full(u).astype(np.float32),
        value=full(10.0).astype(np.float32),
        m_major=full(m_major),
        m_minor=full(m_minor),
        cen_dr=np.asarray(rows, float) % 1,
        cen_dc=np.asarray(cols, float) % 1,
        theta=full(theta),
        sharp=full(sharp),
        decay=full(decay),
    )


def _concat(*parts):
    """One record from several groups of events."""
    rec = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rec["weight"] = np.full((80, 80), 0.01, np.float32)
    return rec


def _background(rng, n=400):
    """Point events spread over the field (the recording's point
    population for the thresholds)."""
    r = rng.uniform(5, 75, n)
    c = rng.uniform(5, 75, n)
    m = rng.normal(1.40, 0.04, n)
    return _events(
        np.floor(r), np.floor(c), rng.uniform(9, 30, n), m, m - 0.02
    )


def test_pooled_thresholds_pool_every_record():
    """The recording's thresholds come from all its records together, the
    narrow maxima left out."""
    rng = np.random.default_rng(0)
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    a, b = _background(rng, 200), _background(rng, 200)
    noise = _events([5] * 50, [5] * 50, 12, 3.0, 1.0, sharp=2.0, decay=0.1)
    pooled = pooled_thresholds([_concat(a, noise), None, _concat(b)], p)
    m = np.r_[a["m_major"], b["m_major"]]
    assert pooled["n"] == 400
    assert 1.40 < pooled["thr"][3] < 1.40 + 3 * np.std(m)
    assert np.all(np.abs(pooled["m_point"][2:6] - 1.40) < 0.03)


def test_to_consensus_inverts_the_warp():
    """Positions of a trial's frame go to the consensus points the warp
    maps onto them."""
    shifts = np.array([[0.0, 0.0], [1.5, -2.0]])
    warp = TrialWarp.from_shifts(shifts)
    pos = np.array([[10.0, 20.0], [33.3, 41.7]])
    cons = to_consensus(warp, shifts, 1, pos)
    r, c = warp.coords(1, cons[:, 0], cons[:, 1])
    np.testing.assert_allclose(np.column_stack([r, c]), pos, atol=1e-9)


def test_pattern_censors_two_sources_and_spares_one_large_source():
    """A wide event with point-like events at both ends of its axis (two
    sources) is censored; wide events whose recording shows them centred
    on one place (one large source) are kept; a wide event with nothing
    around it is censored by its width; narrow ones by the narrow rule;
    point events never."""
    rng = np.random.default_rng(1)
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    bg = _background(rng)
    # two sources 3.5 px apart along the columns at (20, 20): private point
    # events at the ends, one joint (wide, elongated) event between them
    ends = _events([20] * 6, [18, 18, 18, 21, 22, 22], 15, 1.4, 1.38)
    joint = _events([20], [20], 20, 2.0, 1.4, theta=np.pi / 2)
    # one large source at (50, 50): wide events, all centred there
    large = _events([50] * 6, [50] * 6, 20, 2.0, 1.9, theta=np.pi / 2)
    alone = _events([65], [20], 20, 2.0, 1.4, theta=0.0)
    narrow = _events([10], [60], 12, 1.4, 1.4, sharp=2.0, decay=0.1)
    rec = _concat(bg, ends, joint, large, alone, narrow)
    shifts = np.zeros((1, 2))
    pooled = pooled_thresholds([rec], p)
    d = decide_path([rec], TrialWarp.from_shifts(shifts), shifts, pooled, p)
    code, tab = d["codes"][0], d["table"]
    n_bg = bg["u"].size
    i_joint = n_bg + 6
    i_large = np.arange(i_joint + 1, i_joint + 7)
    i_alone, i_narrow = i_joint + 7, i_joint + 8
    assert tab["pattern"][i_joint] == PATTERN_TWO and code[i_joint] == 2
    assert np.all(tab["pattern"][i_large] == PATTERN_ONE)
    assert np.all(code[i_large] == 0)
    assert tab["pattern"][i_alone] == PATTERN_UNCLEAR and code[i_alone] == 2
    assert code[i_narrow] == 1
    assert np.mean(code[:n_bg] > 0) < 0.15


def test_censored_images_remove_squared_values_through_the_weights():
    """A censored maximum takes its squared value times its pixel's weight
    out of its trial's image; nothing else changes."""
    rec = _concat(_events([3, 4], [5, 6], 12, 1.4, 1.4))
    act = np.ones((2, 80, 80))
    out = censored_images(act, [rec, None], [np.array([2, 0], np.int8), None])
    assert out[0, 3, 5] == pytest.approx(1.0 - 100 * 0.01, abs=1e-6)
    out[0, 3, 5] = 1.0
    assert np.array_equal(out, act)


def test_spot_evidence_counts_the_censor_table(tmp_path):
    """Per spot, the recorded maxima within the link distance of its
    sources, and how many were wide, censored, two-cluster or one-cloud."""
    from giant_python.extraction.raster.spots import SpotSettings
    from giant_python.pipeline.silo_spots import record_evidence

    f = tmp_path / "path1.h5"
    with h5py.File(f, "w") as h:
        g = h.create_group("censor")
        g["cons_row"] = np.array([10.0, 10.5, 30.0, 30.2], np.float32)
        g["cons_col"] = np.array([10.0, 11.0, 30.0, 29.0], np.float32)
        g["candidate"] = np.array([True, False, True, True])
        g["pattern"] = np.array([PATTERN_TWO, 0, PATTERN_ONE, PATTERN_ONE])
        g["censored"] = np.array([2, 0, 0, 0], np.int8)
    rc = np.array([[10.0, 10.5], [30.0, 29.5]])
    members = [np.array([0]), np.array([1])]
    ev = record_evidence(f, rc, members, SpotSettings())
    assert ev["rec_events"].tolist() == [2, 2]
    assert ev["rec_joint"].tolist() == [1, 0]
    assert ev["rec_two"].tolist() == [1, 0]
    assert ev["rec_one"].tolist() == [0, 2]
    assert (
        record_evidence(tmp_path / "none.h5", rc, members, SpotSettings())
        is None
    )
