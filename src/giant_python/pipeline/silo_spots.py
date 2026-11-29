"""The spot annotation of a SILo run.

See :mod:`~giant_python.extraction.raster.spots` for the tests and labels.

Run by :func:`~giant_python.pipeline.silo_collect.collect` after the
summaries are written: the kept sources of each path are grouped into spots
(linked within ``spot_link_px``), each multi-source spot gets its sources'
event-train correlation and, from the registered movies, the event test, and
``experiment_summary.h5`` gets per path:

* ``sources/spatial/spot_id`` (1 x kept sources): each source's spot
  (one-based);
* ``sources/spots/`` (1 x spots each): ``label`` (int8, an index into the
  group's ``labels`` attribute,
  :data:`~giant_python.extraction.raster.spots.LABELS`),
  ``n_sources``, ``event_corr``, ``n_events``, ``K``, ``power``,
  ``cloud_major_px``, ``cloud_minor_px``, ``center_row``, ``center_col``
  (zero-based canvas); the group's ``settings`` attribute holds the settings
  (JSON).

The sources and their traces are not changed. The event test reads each
trial's registered movie at the spots' pixels only (frames in blocks), the
network baseline there (or, with the moving median, a running median of the
pixels over ``baseline_window_s``), and SILo's motion discards.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from scipy import ndimage

from ..extraction.raster import spots as sp
from ..extraction.raster.trial import discard_frames
from ..models.params import SiloParams
from .silo_session import SiloSession

_MARGIN_PX = 2.5  # window beyond the fitted region: the spot trace's surround
_BLOCK = 128  # pages read at a time


def settings_of(params: SiloParams) -> sp.SpotSettings:
    """The spot settings of a run."""
    return sp.SpotSettings(
        link_px=params.spot_link_px,
        split_corr=params.spot_split_corr,
        min_snr=params.spot_min_snr,
        min_events=params.spot_min_events,
        min_power=params.spot_min_power,
    )


def _read_pixels(
    path: Path, pages_per_frame: int, page0: int, rows, cols, n_frames=None
) -> np.ndarray:
    """``(frames, pixels)`` float32 of a movie or baseline stored as
    ``(pages, MATLAB cols, MATLAB rows)`` (HDF5: its ``baseline`` dataset or
    the first one; TIFF: its pages, as SILo reads them), at the image
    pixels ``(rows, cols)``, NaN at pixels outside the image: page ``page0 +
    k * pages_per_frame`` is frame ``k``."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)

    def take(blk, n_r, n_c):
        """The pixels of frames ``blk`` of an image ``n_r x n_c``."""
        inside = (rows >= 0) & (rows < n_r) & (cols >= 0) & (cols < n_c)
        v = blk[
            :, np.where(inside, cols, 0), np.where(inside, rows, 0)
        ].astype(np.float32)
        v[:, ~inside] = np.nan
        return v

    if path.suffix == ".h5":
        with h5py.File(path, "r") as f:
            ds = f["baseline"] if "baseline" in f else f[next(iter(f.keys()))]
            n = (
                ds.shape[0] // pages_per_frame
                if n_frames is None
                else int(n_frames)
            )
            n_c, n_r = ds.shape[1], ds.shape[2]
            out = np.empty((n, rows.size), np.float32)
            step = _BLOCK * pages_per_frame
            for a in range(0, n * pages_per_frame, step):
                blk = np.asarray(ds[a : min(a + step, n * pages_per_frame)])[
                    page0::pages_per_frame
                ]
                k0 = a // pages_per_frame
                out[k0 : k0 + blk.shape[0]] = take(blk, n_r, n_c)
            return out
    from ..extraction.raster.trial import _read_tiff_pages

    raw = _read_tiff_pages(path)
    n = raw.shape[0] // pages_per_frame if n_frames is None else int(n_frames)
    return take(
        raw[page0 : n * pages_per_frame : pages_per_frame],
        raw.shape[2],
        raw.shape[1],
    )


def _running_median(x: np.ndarray, window: int) -> np.ndarray:
    """Each pixel's running median over ``window`` frames (NaN filled from
    the nearest valid frame first)."""
    y = x.astype(np.float64)
    for j in range(y.shape[1]):
        v = y[:, j]
        bad = ~np.isfinite(v)
        if bad.all():
            continue
        if bad.any():
            idx = np.where(~bad, np.arange(v.size), 0)
            np.maximum.accumulate(idx, out=idx)
            first = int(np.flatnonzero(~bad)[0])
            idx[:first] = first
            v[:] = v[idx]
    w = max(3, int(window) | 1)
    return ndimage.median_filter(y, size=(w, 1), mode="nearest")


def _to_canvas(warp, t: int, r_t, c_t, iters: int = 30):
    """Canvas position of trial-image positions (the inverse of
    ``warp.coords``, by fixed-point iteration)."""
    r = np.asarray(r_t, dtype=np.float64).copy()
    c = np.asarray(c_t, dtype=np.float64).copy()
    pr, pc = r.copy(), c.copy()
    for _ in range(iters):
        fr, fc = warp.coords(t, pr, pc)
        dr, dc = r - fr, c - fc
        pr, pc = pr + dr, pc + dc
        if np.all(np.abs(dr) < 1e-4) and np.all(np.abs(dc) < 1e-4):
            break
    return pr, pc


def _trial_inputs(session, d, t, warp, baseline_dir):
    """Movie, baseline file (or None), frame rate and ``recNegErr`` of
    trial-path ``(d, t)``; None when it cannot be tested."""
    from ..extraction.raster.baseline_map import baseline_file

    if not session.keep[d, t] or t >= warp.n_trials or not warp.aligned[t]:
        return None
    movie = session.movie(d, t)
    if movie is None or not movie.exists():
        return None
    bfile = None
    if baseline_dir:
        bfile = Path(baseline_file(baseline_dir, movie.name))
        if not bfile.exists():
            return None
    with h5py.File(session.alignment(d, t), "r") as f:
        align_hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
    return movie, bfile, align_hz, rne


def _windows(warp, t, spots, settings):
    """Each spot's centre in trial ``t``'s image and its window's pixels:
    ``(centres, slices, rows, cols)`` with ``rows[slices[j]]`` spot j's."""
    centres, slices, rows, cols = [], [], [], []
    i0 = 0
    for s in spots:
        rt, ct = (
            float(v)
            for v in warp.coords(
                t, np.array(s["center"][0]), np.array(s["center"][1])
            )
        )
        rad = s["extent"] + settings.trim_px + _MARGIN_PX
        rr, cc = np.meshgrid(
            np.arange(math.floor(rt - rad), math.ceil(rt + rad) + 1),
            np.arange(math.floor(ct - rad), math.ceil(ct + rad) + 1),
            indexing="ij",
        )
        m = (rr - rt) ** 2 + (cc - ct) ** 2 <= rad**2
        n = int(m.sum())
        centres.append((rt, ct))
        slices.append(slice(i0, i0 + n))
        rows.append(rr[m])
        cols.append(cc[m])
        i0 += n
    return centres, slices, np.concatenate(rows), np.concatenate(cols)


def _delta_f(session, params, inputs, rows, cols):
    """The movie minus its baseline at the pixels ``(frames, pixels)``,
    NaN at SILo's motion discards and outside the image."""
    movie, bfile, align_hz, rne = inputs
    x = _read_pixels(
        movie, session.num_channels, params.activity_channel - 1, rows, cols
    )
    n_frames = x.shape[0]
    disc = discard_frames(
        rne[:n_frames],
        align_hz,
        params.motion_thresh,
        params.discard_initial_s,
    )
    x[disc[:n_frames]] = np.nan
    if bfile is not None:
        return x - _read_pixels(bfile, 1, 0, rows, cols, n_frames=n_frames)
    window = int(round(params.baseline_window_s * align_hz))
    return x - _running_median(x, window)


def _spot_events(
    session, params, settings, d, warp, spots, baseline_dir, verbose
):
    """Events (canvas positions and errors) of each multi-source spot of
    path ``d`` (zero-based), from every trial that can be tested."""
    keys = ("r", "c", "se_r", "se_c")
    out = [{k: [] for k in keys} for _ in spots]
    for t in range(session.n_trials):
        inputs = (
            _trial_inputs(session, d, t, warp, baseline_dir) if spots else None
        )
        if inputs is None:
            continue
        centres, slices, rows, cols = _windows(warp, t, spots, settings)
        x = _delta_f(session, params, inputs, rows, cols)
        for j, s in enumerate(spots):
            sel = slices[j]
            ev = sp.localize_events(
                x[:, sel],
                rows[sel].astype(float),
                cols[sel].astype(float),
                centres[j],
                s["extent"] + settings.trim_px,
                settings,
            )
            if ev["r"].size:
                r, c = _to_canvas(warp, t, ev["r"], ev["c"])
                for k, v in zip(keys, (r, c, ev["se_r"], ev["se_c"])):
                    out[j][k].extend(np.asarray(v).tolist())
        if verbose:
            print(
                f"spots path {d + 1} trial {t + 1}: {len(spots)} spots",
                flush=True,
            )
    return [{k: np.asarray(v, float) for k, v in o.items()} for o in out]


def annotate_spots(
    session: SiloSession,
    params: SiloParams,
    results: list,
    baseline_dir=None,
    verbose: bool = False,
) -> dict:
    """Group, test and label each path's spots; write them into
    ``experiment_summary.h5``.

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    results : list
        The collected paths (``PathResult`` or None), for their plans'
        across-trial maps.
    baseline_dir : str or Path, optional
        The network's baselines (the moving median of the movie otherwise).
    verbose : bool

    Returns
    -------
    dict
        Per path the number of spots with each label, and the seconds.
    """
    from .silo import baseline_folder

    settings = settings_of(params)
    summary = session.out_dir / "experiment_summary.h5"
    bdir = (
        baseline_folder(session, baseline_dir)
        if params.needs_network_baseline
        else None
    )
    report = {}
    t0 = time.perf_counter()
    for d, res in enumerate(results):
        name = f"Path{d + 1}"
        with h5py.File(summary, "r") as f:
            if f"{name}/sources/spatial/coords" not in f:
                continue
            rc = np.asarray(
                f[f"{name}/sources/spatial/coords"][()], np.float64
            )[1:3].T
            ev = np.asarray(
                f[f"{name}/sources/temporal/events"][()][:, 0, :], np.float64
            ).T
        lab = sp.link_groups(rc, settings.link_px)
        n_spots = int(lab.max()) + 1 if lab.size else 0
        members = [np.flatnonzero(lab == g) for g in range(n_spots)]
        multi = [g for g in range(n_spots) if members[g].size >= 2]
        spots = []
        for g in multi:
            src = rc[members[g]]
            c = src.mean(0)
            spots.append(
                dict(
                    g=g, center=c, extent=float(np.max(np.hypot(*(src - c).T)))
                )
            )
        events = [None] * len(spots)
        if params.spot_event_test and spots and res is not None:
            try:
                events = _spot_events(
                    session,
                    params,
                    settings,
                    d,
                    res.plan.warp,
                    spots,
                    bdir,
                    verbose,
                )
            except (
                OSError,
                KeyError,
            ) as e:  # movies or baselines missing: the test is skipped
                if verbose:
                    print(
                        f"spots path {d + 1}: event test skipped ({e})",
                        flush=True,
                    )
                events = [None] * len(spots)
        out = [
            sp.SpotResult(members[g], "single", center=rc[members[g]].mean(0))
            for g in range(n_spots)
        ]
        for s, e in zip(spots, events):
            g = s["g"]
            corr = sp.event_train_corr(ev[members[g]])
            test = (
                sp.event_test(e, rc[members[g]], settings, seed=g)
                if e is not None
                else {}
            )
            out[g] = sp.SpotResult(
                members[g],
                sp.spot_label(members[g].size, corr, test, settings),
                corr,
                test.get("n_events", 0),
                test.get("K", 0),
                test.get("power", float("nan")),
                test.get("cloud_major", float("nan")),
                test.get("cloud_minor", float("nan")),
                s["center"],
            )
        _write(summary, name, lab, out, settings)
        report[name] = {k: sum(o.label == k for o in out) for k in sp.LABELS}
    report["seconds"] = time.perf_counter() - t0
    return report


def _write(
    summary: Path,
    name: str,
    lab: np.ndarray,
    out: list,
    settings: sp.SpotSettings,
) -> None:
    """Write one path's spot annotation (replacing an earlier one)."""
    with h5py.File(summary, "a") as f:
        g = f[f"{name}/sources"]
        if "spots" in g:
            del g["spots"]
        if "spot_id" in g["spatial"]:
            del g["spatial/spot_id"]
        g["spatial"].create_dataset(
            "spot_id", data=(lab + 1).astype(np.int32)[None, :]
        )
        s = g.create_group("spots")
        code = {k: i for i, k in enumerate(sp.LABELS)}

        def row(v, dt):
            """A MATLAB row vector."""
            return np.asarray(v, dtype=dt)[None, :]

        s.create_dataset(
            "label", data=row([code[o.label] for o in out], np.int8)
        )
        s.create_dataset(
            "n_sources", data=row([o.sources.size for o in out], np.int32)
        )
        s.create_dataset(
            "event_corr", data=row([o.event_corr for o in out], np.float64)
        )
        s.create_dataset(
            "n_events", data=row([o.n_events for o in out], np.int32)
        )
        s.create_dataset("K", data=row([o.K for o in out], np.int32))
        s.create_dataset("power", data=row([o.power for o in out], np.float64))
        s.create_dataset(
            "cloud_major_px",
            data=row([o.cloud_major for o in out], np.float64),
        )
        s.create_dataset(
            "cloud_minor_px",
            data=row([o.cloud_minor for o in out], np.float64),
        )
        s.create_dataset(
            "center_row", data=row([o.center[0] for o in out], np.float64)
        )
        s.create_dataset(
            "center_col", data=row([o.center[1] for o in out], np.float64)
        )
        s.attrs["labels"] = json.dumps(list(sp.LABELS))
        s.attrs["settings"] = json.dumps(settings.to_dict())


def read_spots(summary, d: int) -> Optional[dict]:
    """A path's spot annotation (``d`` one-based), or None without one:
    ``spot_id`` (zero-based, per kept source) and per spot the datasets of
    ``sources/spots`` with ``label`` as strings."""
    with h5py.File(summary, "r") as f:
        key = f"Path{d}/sources/spots"
        if key not in f:
            return None
        g = f[key]
        labels = json.loads(g.attrs["labels"])
        out = {k: np.asarray(g[k][()]).ravel() for k in g}
        out["label"] = np.array([labels[i] for i in out["label"]])
        out["spot_id"] = (
            np.asarray(f[f"Path{d}/sources/spatial/spot_id"][()]).ravel() - 1
        )
        out["settings"] = json.loads(g.attrs["settings"])
    return out
