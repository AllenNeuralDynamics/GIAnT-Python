"""Large subproblems solved as overlapping parts and fused (``SolverParams.split_max_sources``).

The plan groups sources whose zones touch (:func:`~.plan.group_sources`), so
that a dense stretch of dendrite becomes one subproblem of tens of sources.
The solver's cost grows faster than its size (dense products over pixels x
sources x frames, per-frame normal matrices of sources x sources, and the
iterations of the slowest source), and the largest subproblem of a trial sets
how long the trial takes however many workers there are.

With ``split_max_sources`` above 0, a subproblem with more sources than that
is solved in parts and fused:

1. **Cores.** Its sources are cut into cores of at most ``split_max_sources``
   by recursive bisection at the median position along the wider axis.
2. **Halos.** Each core is solved with the subproblem's other sources within
   ``split_halo_px`` of any of its sources (centre to centre) as a halo, on
   the selected pixels within ``sel_radius`` of any of them (the plan's rule
   for a group's pixels). A halo source models its own signal where it
   reaches the core's pixels; its result is discarded.
3. **Fusion.** Each source takes its result (footprint, traces, F0, SNR) from
   its own core's part; per-pixel outputs (F0 image, baseline, the gain of the
   baseline step) are averaged over the parts that hold the pixel.

The result has the parent's pixels and sources, so the rest of the pipeline is
unchanged. It is not the joint solve's: sources further than the halo from a
core source are not modelled there, and each part has its own noise and penalty
estimates.
"""

from __future__ import annotations

import concurrent.futures as cf
import functools
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .seeding import disk_strel
from .solver_setup import SolverParams, Subproblem


@dataclass
class SplitPart:
    """One part of a split subproblem.

    Attributes
    ----------
    sub : Subproblem
        The part: its pixels and sources are the parent's (indices in the
        trial's pixel list and the path's source list, as the parent's).
    src : ndarray of int
        Its sources as indices into the parent's sources (increasing).
    pix : ndarray of int
        Its pixels as indices into the parent's pixels (increasing).
    owned : ndarray of bool
        Which of its sources it holds the result of (its core); the others
        are its halo.
    """

    sub: Subproblem
    src: np.ndarray
    pix: np.ndarray
    owned: np.ndarray


def _bisect(rc: np.ndarray, idx: np.ndarray, k: int) -> list[np.ndarray]:
    """Cut sources idx into parts of at most k by recursive median bisection.

    Returns
    -------
    list of ndarray
        The parts, each sorted.
    """
    if len(idx) <= k:
        return [np.sort(idx)]
    pts = rc[idx]
    axis = int(np.argmax(pts.max(0) - pts.min(0)))
    order = idx[np.argsort(pts[:, axis], kind="stable")]
    half = len(order) // 2
    return _bisect(rc, order[:half], k) + _bisect(rc, order[half:], k)


def split_cores(
    sub: Subproblem, max_sources: int, halo_px: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the cores and halos of a subproblem's sources.

    Parameters
    ----------
    sub : Subproblem
        The subproblem.
    max_sources : int
        Largest number of sources of a core.
    halo_px : float
        Halo radius in pixels (centre to centre).

    Returns
    -------
    list of (ndarray, ndarray)
        Per part: its sources (indices into sub's, increasing) and which of
        them are its core. One part with every source when the subproblem
        has at most max_sources.
    """
    n = sub.n_sources
    if max_sources <= 0 or n <= max_sources:
        return [(np.arange(n), np.ones(n, dtype=bool))]
    rc = np.asarray(
        sub.sources_rc_sub if sub.sources_rc_sub is not None else sub.sources_rc, dtype=np.float64
    )
    tree = cKDTree(rc)
    parts = []
    for core in _bisect(rc, np.arange(n), int(max_sources)):
        near = set()
        for hits in tree.query_ball_point(rc[core], float(halo_px)):
            near.update(hits)
        src = np.array(sorted(near | set(core.tolist())), dtype=np.int64)
        parts.append((src, np.isin(src, core)))
    return parts


def part_subproblem(
    sub: Subproblem, src: np.ndarray, sel_radius: int
) -> tuple[Subproblem, np.ndarray]:
    """Return the subproblem of some of sub's sources, on their pixels.

    The pixels are sub's selected pixels within the sel_radius disk
    (:func:`~.seeding.disk_strel`, as the plan's groups) of any of the
    sources, cropped to their bounding box.

    Parameters
    ----------
    sub : Subproblem
        The parent.
    src : ndarray of int
        The part's sources, as increasing indices into sub's.
    sel_radius : int
        Radius of a source's pixels.

    Returns
    -------
    part : Subproblem
        The part.
    pix : ndarray of int
        Its pixels as increasing indices into sub's.
    """
    rc = sub.sources_rc[src]
    mask = np.zeros(sub.sel.shape, dtype=bool)
    mask[rc[:, 0], rc[:, 1]] = True
    mask = ndimage.binary_dilation(mask, structure=disk_strel(int(sel_radius))) & sub.sel
    index = np.full(sub.sel.shape, -1, dtype=np.int64)
    index.T[sub.sel.T] = np.arange(sub.n_pixels)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = mask[r0:r1, c0:c1]
    pix = index[r0:r1, c0:c1].T[crop.T]

    def take(a: np.ndarray | None, axis: int = 0) -> np.ndarray | None:
        """Take the part's pixels of a along axis.

        Returns
        -------
        ndarray or None
            a at the part's pixels; None if a is None.
        """
        return None if a is None else np.take(a, pix, axis=axis)

    origin = np.array([r0, c0])
    part = replace(
        sub,
        y=sub.y[:, pix],
        finv=sub.finv[pix],
        sel=crop,
        sources_rc=sub.sources_rc[src] - origin,
        pixels=None if sub.pixels is None else np.asarray(sub.pixels)[pix],
        sources=None if sub.sources is None else np.asarray(sub.sources)[src],
        row0=int(sub.row0) + int(r0),
        col0=int(sub.col0) + int(c0),
        baseline=take(sub.baseline),
        sources_rc_sub=None if sub.sources_rc_sub is None else sub.sources_rc_sub[src] - origin,
        finv_ch2=take(sub.finv_ch2),
        _coords=None,
    )
    return part, pix


def split_subproblem(sub: Subproblem, params: SolverParams) -> list[SplitPart] | None:
    """Return the parts of a subproblem, or None when it is solved whole.

    Returns
    -------
    list of SplitPart or None
        The parts (:func:`split_cores`, :func:`part_subproblem`); None when
        params.split_max_sources is 0, the subproblem is not larger, or some
        of its pixels lie outside every part (beyond the sel_radius disks of
        its sources, which the plan's groups never have).
    """
    k = int(params.split_max_sources)
    if k <= 0 or sub.n_sources <= k:
        return None
    parts = []
    covered = np.zeros(sub.n_pixels, dtype=bool)
    for src, owned in split_cores(sub, k, params.split_halo_px):
        part, pix = part_subproblem(sub, src, params.sel_radius)
        parts.append(SplitPart(part, src, pix, owned))
        covered[pix] = True
    # a subproblem whose pixels reach beyond its sources' disks (not one the
    # plan made) is solved whole: no part would fit those pixels
    return parts if covered.all() else None


def _pixel_mean(
    parts: Sequence[SplitPart], values: Sequence[np.ndarray | None], n_px: int, axis: int
) -> np.ndarray | None:
    """Average a per-pixel array over the parts that hold each pixel.

    Returns
    -------
    ndarray or None
        The average on the parent's pixels (along axis); None if a part has none.
    """
    if any(v is None for v in values):
        return None
    first = np.asarray(values[0], dtype=np.float64)
    shape = list(first.shape)
    shape[axis] = n_px
    total = np.zeros(shape)
    count = np.zeros(n_px)
    for part, v in zip(parts, values):
        v = np.moveaxis(np.asarray(v, dtype=np.float64), axis, 0)
        t = np.moveaxis(total, axis, 0)
        np.add.at(t, part.pix, v)
        count[part.pix] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.moveaxis(
            np.moveaxis(total, axis, 0) / count.reshape((-1,) + (1,) * (total.ndim - 1)), 0, axis
        )
    return out


def fuse_results(sub: Subproblem, parts: Sequence[SplitPart], results: Sequence) -> object:
    """Fuse the parts' results into one result of the parent subproblem.

    Each source takes its footprint, traces, F0 and SNR from the part whose
    core holds it; the footprint is zero outside that part's pixels. Per-pixel
    outputs are averaged over the parts that hold the pixel. The info keeps
    each part's (``split``) and the sources' penalties (``lam``) when every
    part has them.

    Returns
    -------
    SubproblemResult
        The parent's result.

    Raises
    ------
    ValueError
        If a source of sub is in no part's core.
    """
    from .solver import SubproblemResult

    n_px, n_src = sub.n_pixels, sub.n_sources
    r0 = results[0]
    n_ch, _, n_t = r0.events.shape
    h = np.zeros((n_px, n_src))
    ev, ls, f0 = (np.full((n_ch, n_src, n_t), np.nan) for _ in range(3))
    snr = np.full(n_src, np.nan)
    with_core = all(r.f0_core is not None for r in results)
    with_snr2 = all(r.snr_ch2 is not None for r in results)
    f0_core = np.full((n_ch, n_src, n_t), np.nan) if with_core else None
    snr2 = np.full(n_src, np.nan) if with_snr2 else None
    lam = np.full(n_src, np.nan) if all("lam" in r.info for r in results) else None
    placed = np.zeros(n_src, dtype=bool)
    for part, r in zip(parts, results):
        own = np.flatnonzero(part.owned)
        dst = part.src[own]
        placed[dst] = True
        h[np.ix_(part.pix, dst)] = r.footprints[:, own]
        ev[:, dst], ls[:, dst], f0[:, dst] = r.events[:, own], r.ls[:, own], r.f0[:, own]
        snr[dst] = np.asarray(r.snr)[own]
        if f0_core is not None:
            f0_core[:, dst] = r.f0_core[:, own]
        if snr2 is not None:
            snr2[dst] = np.asarray(r.snr_ch2)[own]
        if lam is not None:
            lam[dst] = np.asarray(r.info["lam"], dtype=np.float64)[own]
    if not placed.all():
        raise ValueError("a source of a split subproblem is in no part's core")
    info: dict = {
        "split": [
            {
                "sources": int(p.sub.n_sources),
                "owned": int(p.owned.sum()),
                "pixels": int(p.sub.n_pixels),
                **r.info,
            }
            for p, r in zip(parts, results)
        ]
    }
    if lam is not None:
        info["lam"] = lam.tolist()
    gains = [
        r.info.get("baseline_step", {}).get("gain")
        if isinstance(r.info.get("baseline_step"), dict)
        else None
        for r in results
    ]
    gain = _pixel_mean(parts, gains, n_px, 0)
    if gain is not None:
        info["baseline_step"] = {"gain": gain}
    f0_image = _pixel_mean(parts, [r.f0_image for r in results], n_px, 1)
    level = _channel2_level(sub, f0_image)
    return SubproblemResult(
        footprints=h,
        events=ev,
        ls=ls,
        f0=f0,
        snr=snr,
        baseline=_pixel_mean(parts, [r.baseline for r in results], n_px, 1),
        info=info,
        f0_image=f0_image,
        f0_core=f0_core,
        snr_ch2=snr2,
        shaft_events_ch2=_fused_shaft(parts, [r.shaft_events_ch2 for r in results], level),
        shaft_ls_ch2=_fused_shaft(parts, [r.shaft_ls_ch2 for r in results], level),
    )


def _channel2_level(sub: Subproblem, f0_image: np.ndarray | None) -> np.ndarray:
    """Return each pixel's channel-2 level, the weight of the solver's shaft column.

    The fused F0 image's channel 2 (each pixel's final baseline over the
    trial), or else the pixel's mean channel-2 data; floored at a small
    positive value.

    Returns
    -------
    np.ndarray
        One level per pixel of sub.
    """
    if f0_image is not None and f0_image.shape[0] > 1 and np.isfinite(f0_image[1]).all():
        level = np.asarray(f0_image[1], dtype=np.float64)
    else:
        y = sub.y[1] if sub.y.shape[0] > 1 else sub.y[0]
        level = np.nanmean(np.asarray(y, dtype=np.float64), axis=1)
    return np.fmax(np.nan_to_num(level, nan=0.0), 1e-6)


def _fused_shaft(
    parts: Sequence[SplitPart], traces: Sequence[np.ndarray | None], level: np.ndarray
) -> np.ndarray | None:
    """Fuse the parts' shaft traces into the parent's.

    The solver's shaft column is the pixels' channel-2 level normalized to
    sum to one over the subproblem, so a shaft whose activity per pixel
    follows that level has, in a part, the trace a(t) times the part's total
    level. The parent's trace is a(t), estimated from the parts that fitted a
    shaft (their traces over their total levels, pooled), times the parent's
    total level.

    Returns
    -------
    np.ndarray or None
        The parent's trace; None if no part fitted a shaft.
    """
    have = [(p, np.asarray(t, dtype=np.float64)) for p, t in zip(parts, traces) if t is not None]
    if not have:
        return None
    total = sum(float(level[p.pix].sum()) for p, _ in have)
    return sum(t for _, t in have) * (float(level.sum()) / total)


def whole_params(params: SolverParams) -> SolverParams:
    """Return params that solve every subproblem whole (for the parts themselves).

    Returns
    -------
    SolverParams
        params with split_max_sources 0.
    """
    if getattr(params, "split_max_sources", 0) <= 0:
        return params
    return replace(params, split_max_sources=0)


def expand(subs: Sequence[Subproblem], params: SolverParams) -> tuple[list[Subproblem], list]:
    """Return the subproblems to solve and how to fuse their results back.

    Returns
    -------
    todo : list of Subproblem
        Every subproblem that is solved whole, and the parts of the others.
    layout : list
        Per subproblem of subs: (index into todo,) when solved whole, or
        (parts, indices into todo) when split.
    """
    if getattr(params, "split_max_sources", 0) <= 0:
        return list(subs), [(i,) for i in range(len(subs))]
    todo: list[Subproblem] = []
    layout: list = []
    for sb in subs:
        parts = split_subproblem(sb, params)
        if parts is None:
            layout.append((len(todo),))
            todo.append(sb)
        else:
            layout.append((parts, list(range(len(todo), len(todo) + len(parts)))))
            todo.extend(p.sub for p in parts)
    return todo, layout


def collapse(subs: Sequence[Subproblem], layout: list, results: Sequence) -> list:
    """Return one result per subproblem of subs from the results of :func:`expand`'s todo.

    Returns
    -------
    list of SubproblemResult
        The results, fused where subproblems were split.
    """
    out = []
    for sb, entry in zip(subs, layout):
        if len(entry) == 1:
            out.append(results[entry[0]])
        else:
            parts, idx = entry
            out.append(fuse_results(sb, parts, [results[i] for i in idx]))
    return out


def submit_split(
    pool: cf.Executor,
    subs: Sequence[Subproblem],
    params: SolverParams,
    solve_one: Callable,
    *args: object,
    on_done: Callable | None = None,
) -> list[cf.Future]:
    """Submit subproblems to a pool, the large ones as their parts; one future per subproblem.

    All tasks (whole subproblems and parts) are submitted largest first. A
    split subproblem's future is resolved with the fused result once its
    parts are done (with the first error of a part, if one fails). Each
    callback is attached as soon as its task exists, so a task done while
    the others are still submitted is counted then.

    Parameters
    ----------
    pool : Executor
        The workers.
    subs : sequence of Subproblem
        The subproblems.
    params : SolverParams
        The solver's parameters (they decide the splits).
    solve_one : callable
        The pool task: solve_one(sub, params, *args) returns a result.
    *args : object
        Passed on to solve_one.
    on_done : callable, optional
        A done callback added to each returned future.

    Returns
    -------
    list of Future
        One per subproblem of subs, in their order.
    """
    todo, layout = expand(subs, params)
    whole = whole_params(params)
    fusions: dict = {}
    owner: dict = {}
    for j, (sb, entry) in enumerate(zip(subs, layout)):
        if len(entry) > 1:
            fusions[j] = _Fusion(sb, entry[0])
            owner.update({i: (j, pos) for pos, i in enumerate(entry[1])})
            if on_done is not None:
                fusions[j].future.add_done_callback(on_done)
    order = np.argsort([-s.n_pixels * s.n_frames * (s.n_sources + 1) for s in todo], kind="stable")
    tasks = {}
    for i in (int(x) for x in order):
        f = pool.submit(solve_one, todo[i], whole, *args)
        if i in owner:
            j, pos = owner[i]
            f.add_done_callback(functools.partial(fusions[j].part_done, pos))
        elif on_done is not None:
            f.add_done_callback(on_done)
        tasks[i] = f
    return [tasks[e[0]] if len(e) == 1 else fusions[j].future for j, e in enumerate(layout)]


class _Fusion:
    """A split subproblem's future, resolved with the fused result of its parts."""

    def __init__(self, sub: Subproblem, parts: list) -> None:
        """Wait for len(parts) part results."""
        self.sub, self.parts = sub, parts
        self.results: list = [None] * len(parts)
        self.left = len(parts)
        self.lock = threading.Lock()
        self.future: cf.Future = cf.Future()

    def part_done(self, pos: int, f: cf.Future) -> None:
        """Keep a part's result; fuse when it is the last (or pass on its error or cancellation)."""
        exc = cf.CancelledError() if f.cancelled() else f.exception()
        with self.lock:
            if self.future.done():
                return
            if exc is not None:
                self.future.set_exception(exc)
                return
            self.results[pos] = f.result()
            self.left -= 1
            if self.left:
                return
        try:
            self.future.set_result(fuse_results(self.sub, self.parts, self.results))
        except Exception as e:  # noqa: BLE001 - passed on to the caller of result()
            self.future.set_exception(e)
