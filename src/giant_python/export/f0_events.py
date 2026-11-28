"""Event statistics of a SILo run, for simulations matched to a recording.

Written by ``giant export-f0 --event-stats`` as ``event_statistics.json``
next to the trial files. Per path:

* per source: position (canvas), footprint width, SNR, kinetics score, the
  number of events and the rate per minute of kept 200 Hz frames, and the
  event sizes (the peak of ``dF_denoised`` from an onset to the next) in
  SILo's raw units and as dF/F (over ``F0`` at the peak), as quantiles;
* synchrony: for each event, whether another source has an onset within
  ``sync_frames`` 200 Hz frames, against the share expected if sources were
  independent (each source's own rate);
* SILo's kinetics constants (``tau_s``, ``tau2_s``) and frame rate.

An onset is the first frame of a run of positive, finite ``events``. Sizes
are in SILo's raw units: photons need the session's gain (the registration
statistics' photon model), which this record does not assume.
"""

from __future__ import annotations

import numpy as np

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def onsets(ev: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Onset frames of one source: starts of runs of positive, finite
    ``events`` within the kept frames."""
    on = np.isfinite(ev) & (ev > 0) & keep
    if not on.any():
        return np.zeros(0, np.int64)
    prev = np.concatenate([[False], on[:-1]])
    return np.flatnonzero(on & ~prev)


def event_sizes(den: np.ndarray, f0: np.ndarray, starts: np.ndarray):
    """Peak of ``dF_denoised`` from each onset to the next (raw) and over
    ``F0`` at the peak (dF/F)."""
    raw, dff = [], []
    ends = np.concatenate([starts[1:], [den.size]])
    for a, b in zip(starts, ends):
        seg = den[a:b]
        if seg.size == 0 or not np.isfinite(seg).any():
            continue
        k = a + int(np.nanargmax(seg))
        raw.append(float(den[k]))
        if np.isfinite(f0[k]) and f0[k] > 0:
            dff.append(float(den[k] / f0[k]))
    return np.asarray(raw), np.asarray(dff)


def _quantiles(x: np.ndarray) -> dict:
    """Quantiles and mean of a sample (empty: None)."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    out = {f"q{int(100 * q)}": float(np.quantile(x, q)) for q in QUANTILES}
    out["mean"] = float(x.mean())
    return out


def synchrony(starts: list, n_frames: int, keep: np.ndarray, window: int):
    """Share of events with another source's onset within ``window``
    frames, observed and expected for independent sources."""
    n = len(starts)
    if n < 2:
        return {"observed": None, "expected": None, "events": 0}
    T = int(n_frames)
    kept = max(1, int(keep.sum()))
    w = 2 * int(window) + 1
    cover = np.zeros((n, T), bool)
    for s, st in enumerate(starts):
        for d in range(-window, window + 1):
            i = st + d
            cover[s, i[(i >= 0) & (i < T)]] = True
    count = cover.sum(0)  # sources with an onset near each frame
    hits, tot, expect = 0, 0, 0.0
    p = np.array([min(1.0, len(st) * w / kept) for st in starts])
    for s, st in enumerate(starts):
        if st.size == 0:
            continue
        others = count[st] - cover[s, st]
        hits += int(np.sum(others > 0))
        tot += st.size
        q = np.delete(p, s)
        expect += st.size * (1.0 - float(np.prod(1.0 - q)))
    if tot == 0:
        return {"observed": None, "expected": None, "events": 0}
    return {
        "observed": hits / tot,
        "expected": expect / tot,
        "events": int(tot),
    }


def path_statistics(run, d: int, sync_frames: int = 2) -> dict:
    """Event statistics of path ``d`` (one-based) of a SILo run
    (:class:`~giant_python.viewer.run.SiloRun`)."""
    p = run.path(d)
    hz = float(run.param("analyzeHz", 200.0) or 200.0)
    out = {
        "path": d,
        "analyzeHz": hz,
        "tau_s": float(run.param("tau_s", np.nan)),
        "tau2_s": float(run.param("tau2_s", np.nan)),
        "sources": [],
    }
    n = p.sources.n
    if n == 0:
        out["synchrony"] = synchrony([], 0, np.zeros(0, bool), sync_frames)
        return out
    tr = run.traces(d)
    ev, den, f0 = tr["events"], tr["dF_denoised"], tr["F0"]
    keep = ~np.asarray(p.discard, bool)
    minutes = keep.sum() / hz / 60.0
    starts = []
    for s in range(n):
        st = onsets(ev[:, s], keep)
        starts.append(st)
        raw, dff = event_sizes(den[:, s], f0[:, s], st)
        out["sources"].append(
            {
                "rc": [float(v) for v in p.sources.rc[s]],
                "width": float(p.sources.width[s]),
                "snr": float(p.sources.snr[s]),
                "kineticScore": float(p.sources.kinetic_score[s]),
                "events": int(st.size),
                "ratePerMin": (
                    float(st.size / minutes) if minutes > 0 else None
                ),
                "sizeRaw": _quantiles(raw),
                "sizeDff": _quantiles(dff),
                "f0Median": float(np.nanmedian(f0[keep, s])),
            }
        )
    out["keptMinutes"] = float(minutes)
    out["synchronyFrames"] = int(sync_frames)
    out["synchrony"] = synchrony(starts, ev.shape[0], keep, sync_frames)
    return out
