"""Tests of large subproblems solved as overlapping parts and fused (split.py)."""

import concurrent.futures as cf
from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage

from giant_python.extraction.raster import split
from giant_python.extraction.raster.seeding import disk_strel
from giant_python.extraction.raster.solver import (
    SubproblemResult,
    solve_subproblem,
    solve_subproblems,
)
from giant_python.extraction.raster.solver_setup import SolverParams, Subproblem, sel_coords
from giant_python.models.params import SiloParams

PARAMS = SolverParams(baseline_mode="fixed")


def _chain(
    n_src: int = 6, spacing: int = 5, n_t: int = 600, seed: int = 0, rect: bool = False
) -> Subproblem:
    """Simulate a row of point sources `spacing` px apart on a flat baseline (Poisson data).

    The selected pixels are the disks of radius 6 around the sources (as the plan's groups), or the
    whole rectangle with rect.

    Returns
    -------
    Subproblem
        The sources' subproblem, with its baseline.
    """
    rng = np.random.default_rng(seed)
    width = spacing * (n_src - 1) + 13
    centres = [(6, 6 + spacing * j) for j in range(n_src)]
    sel = np.zeros((13, width), dtype=bool)
    for r, c in centres:
        sel[r, c] = True
    sel = ndimage.binary_dilation(sel, structure=disk_strel(6)) | rect
    rows, cols = sel_coords(sel)
    h = np.stack(
        [np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * 1.5**2)) for r, c in centres], 1
    )
    h /= h.sum(0)
    ev = np.where(rng.random((n_src, n_t)) < 0.02, rng.exponential(100.0, (n_src, n_t)), 0.0)
    x = np.stack([np.convolve(e, PARAMS.k, mode="same") for e in ev])
    b = np.full((sel.sum(), n_t), 2.0)
    y = rng.poisson(b + h @ x).astype(np.float64)[None]
    return Subproblem(
        y=y,
        finv=np.ones(y.shape[1:]),
        sel=sel,
        sources_rc=np.array(centres),
        pixels=np.arange(sel.sum()) + 100,
        sources=np.arange(n_src) + 10,
        baseline=b,
    )


def _fake_results(parts: list, n_ch: int = 2, n_t: int = 5) -> list:
    """Return results of the parts' shapes: footprints 1 / pixels, events = the parent source index.

    Returns
    -------
    list of SubproblemResult
        One per part.
    """
    out = []
    for p in parts:
        n_px, n_s = p.sub.n_pixels, p.sub.n_sources
        ev = np.broadcast_to(p.src[None, :, None].astype(float), (n_ch, n_s, n_t)).copy()
        out.append(
            SubproblemResult(
                footprints=np.full((n_px, n_s), 1.0 / n_px),
                events=ev,
                ls=ev.copy(),
                f0=np.ones((n_ch, n_s, n_t)),
                snr=np.full(n_s, np.nan),
                f0_image=np.ones((n_ch, n_px)),
            )
        )
    return out


def test_cores_cover_every_source_once_with_their_halos() -> None:
    """Every source is in exactly one core; a part's halo is within the radius of its core."""
    sub = _chain(n_src=9)
    parts = split.split_cores(sub, 2, 6.0)
    owners = np.concatenate([src[own] for src, own in parts])
    assert sorted(owners.tolist()) == list(range(sub.n_sources))
    rc = sub.sources_rc.astype(float)
    for src, own in parts:
        assert own.sum() <= 2
        core, halo = src[own], src[~own]
        for j in halo:
            assert np.min(np.hypot(*(rc[core] - rc[j]).T)) <= 6.0
        others = np.setdiff1d(np.arange(sub.n_sources), src)
        for j in others:
            assert np.min(np.hypot(*(rc[core] - rc[j]).T)) > 6.0


def test_no_split_when_off_or_small() -> None:
    """Off (0) or with at most split_max_sources sources, the subproblem is solved whole."""
    sub = _chain(n_src=4)
    assert split.split_subproblem(sub, PARAMS) is None
    assert split.split_subproblem(sub, replace(PARAMS, split_max_sources=4)) is None
    a = solve_subproblem(sub, PARAMS)
    b = solve_subproblem(sub, replace(PARAMS, split_max_sources=4))
    np.testing.assert_array_equal(a.events, b.events)
    np.testing.assert_array_equal(a.footprints, b.footprints)


def test_parts_keep_the_parents_pixels_and_sources() -> None:
    """A part's pixels and sources are the parent's indices; its data are the parent's rows."""
    sub = _chain(n_src=6)
    parts = split.split_subproblem(sub, replace(PARAMS, split_max_sources=2))
    # 6 -> 3 + 3 -> (1 + 2) + (1 + 2)
    assert parts is not None and [int(p.owned.sum()) for p in parts] == [1, 2, 1, 2]
    for p in parts:
        np.testing.assert_array_equal(p.sub.pixels, sub.pixels[p.pix])
        np.testing.assert_array_equal(p.sub.sources, sub.sources[p.src])
        np.testing.assert_array_equal(p.sub.y, sub.y[:, p.pix])
        np.testing.assert_array_equal(p.sub.baseline, sub.baseline[p.pix])
        # positions follow the crop
        rows, cols = sel_coords(p.sub.sel)
        prow, pcol = sel_coords(sub.sel)
        np.testing.assert_array_equal(rows + p.sub.row0 - sub.row0, prow[p.pix])
        np.testing.assert_array_equal(cols + p.sub.col0 - sub.col0, pcol[p.pix])


def test_fused_result_is_close_to_the_joint_solve() -> None:
    """Sources 5 px apart: the fused traces and footprints are close to the joint solve's."""
    sub = _chain(n_src=6, spacing=5)
    joint = solve_subproblem(sub, PARAMS)
    fused = solve_subproblem(sub, replace(PARAMS, split_max_sources=2, split_halo_px=6.0))
    assert fused.footprints.shape == joint.footprints.shape
    assert fused.events.shape == joint.events.shape
    np.testing.assert_allclose(fused.footprints.sum(0), 1.0, rtol=1e-9)
    for j in range(sub.n_sources):
        assert np.corrcoef(fused.ls[0, j], joint.ls[0, j])[0, 1] > 0.99
        a, b = fused.events[0, j].sum(), joint.events[0, j].sum()
        assert abs(a - b) <= 0.05 * b + 1.0
        cos = fused.footprints[:, j] @ joint.footprints[:, j]
        cos /= np.linalg.norm(fused.footprints[:, j]) * np.linalg.norm(joint.footprints[:, j])
        assert cos > 0.99
    assert len(fused.info["split"]) == 4


def test_pool_path_equals_the_solve_here() -> None:
    """submit_split in a pool gives the same fused results as solve_subproblems here."""
    subs = [_chain(n_src=6, seed=1), _chain(n_src=2, seed=2)]
    p = replace(PARAMS, split_max_sources=2)
    here = solve_subproblems(subs, p)
    done = []
    with cf.ThreadPoolExecutor(2) as pool:
        futures = split.submit_split(pool, subs, p, solve_subproblem, on_done=done.append)
        pooled = [f.result() for f in futures]
    assert len(done) == len(subs)
    for a, b in zip(here, pooled):
        np.testing.assert_allclose(a.events, b.events, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a.footprints, b.footprints, rtol=1e-12, atol=1e-12)


def test_a_failed_part_fails_its_subproblem() -> None:
    """The error of a part reaches the split subproblem's future."""

    def solve(sub: Subproblem, params: SolverParams) -> object:
        """Fail every part.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("part failed")

    with cf.ThreadPoolExecutor(2) as pool:
        (f,) = split.submit_split(
            pool, [_chain(n_src=6)], replace(PARAMS, split_max_sources=2), solve
        )
        with pytest.raises(RuntimeError, match="part failed"):
            f.result()


def test_settings_enter_the_solve_hash_only_when_on() -> None:
    """The solve stage's settings are unchanged with the split off."""
    off = SiloParams(baseline_source="network").stage_settings("solve")
    assert "split_max_sources" not in off
    on = SiloParams(baseline_source="network", split_max_sources=8).stage_settings("solve")
    assert on["split_max_sources"] == 8 and on["split_halo_px"] == 6.0
    sp = SiloParams(baseline_source="network", split_max_sources=8, split_halo_px=7).solver_params()
    assert (sp.split_max_sources, sp.split_halo_px) == (8, 7.0)
    with pytest.raises(ValueError):
        SiloParams(split_max_sources=-1)
    with pytest.raises(ValueError):
        SolverParams(split_halo_px=float("nan"))


def test_pixels_beyond_the_disks_are_solved_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """A subproblem with pixels outside every part (not a plan group) is not split, nor copied."""
    p = replace(PARAMS, split_max_sources=2)
    assert split.split_subproblem(_chain(n_src=6), p) is not None
    calls = []
    real = split.part_subproblem
    monkeypatch.setattr(split, "part_subproblem", lambda *a: calls.append(1) or real(*a))
    assert split.split_subproblem(_chain(n_src=6, rect=True), p) is None
    assert not calls  # decided before any part is made


def test_fusion_places_owned_sources_even_with_nan_snr() -> None:
    """Each source comes from its own core; a NaN SNR (no noise estimate) is kept, not an error."""
    sub = _chain(n_src=6)
    parts = split.split_subproblem(sub, replace(PARAMS, split_max_sources=2))
    fused = split.fuse_results(sub, parts, _fake_results(parts))
    np.testing.assert_array_equal(fused.events[0, :, 0], np.arange(sub.n_sources))
    assert np.isnan(fused.snr).all()
    np.testing.assert_allclose(fused.f0_image, 1.0)


def test_split_subproblems_keep_no_shaft_traces() -> None:
    """The parts' shaft traces are not fused (each part normalizes its own shaft column)."""
    sub = _chain(n_src=6)
    parts = split.split_subproblem(sub, replace(PARAMS, split_max_sources=2))
    results = _fake_results(parts)
    for r in results:
        r.shaft_events_ch2 = np.ones(5)
        r.shaft_ls_ch2 = np.ones(5)
    fused = split.fuse_results(sub, parts, results)
    assert fused.shaft_events_ch2 is None and fused.shaft_ls_ch2 is None


def test_no_split_when_every_part_holds_all_sources() -> None:
    """Nine sources 3 px apart: every core's halo holds them all, so it is solved whole."""
    rng = np.random.default_rng(8)
    centres = [(6 + 3 * i, 6 + 3 * j) for i in range(3) for j in range(3)]
    sel = np.zeros((19, 19), dtype=bool)
    for r, c in centres:
        sel[r, c] = True
    sel = ndimage.binary_dilation(sel, structure=disk_strel(6))
    n_px = int(sel.sum())
    sub = Subproblem(
        y=rng.poisson(2.0, (1, n_px, 50)).astype(np.float64),
        finv=np.ones((n_px, 50)),
        sel=sel,
        sources_rc=np.array(centres),
        baseline=np.full((n_px, 50), 2.0),
    )
    assert (
        split.split_subproblem(sub, replace(PARAMS, split_max_sources=8, split_halo_px=2.0))
        is not None
    )
    calls = []
    real = split.part_subproblem
    split.part_subproblem = lambda *a: calls.append(1) or real(*a)
    try:
        assert split.split_subproblem(sub, replace(PARAMS, split_max_sources=8)) is None
    finally:
        split.part_subproblem = real
    assert not calls  # decided before any part is made


def test_a_cancelled_part_ends_its_subproblem() -> None:
    """A part cancelled in the queue (pool shut down) cancels its subproblem's result."""
    import threading

    gate = threading.Event()

    def solve(sub: Subproblem, params: SolverParams) -> object:
        """Block until the gate opens.

        Returns
        -------
        object
            None.
        """
        gate.wait(10)
        return None

    pool = cf.ThreadPoolExecutor(1)
    (f,) = split.submit_split(pool, [_chain(n_src=6)], replace(PARAMS, split_max_sources=2), solve)
    pool.shutdown(wait=False, cancel_futures=True)
    gate.set()
    with pytest.raises(cf.CancelledError):
        f.result(timeout=10)
