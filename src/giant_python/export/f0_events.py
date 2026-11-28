"""Event statistics of a SILo run, for simulations matched to a recording.

Written by ``giant export-f0 --event-stats`` as ``event_statistics.json``
next to the trial files. Per path:

* per source: position (canvas), footprint width, SNR, kinetics score, its
  noise, the number of events and the rate per minute of kept 200 Hz frames,
  the event sizes (the peak of ``dF_denoised`` in each event) in SILo's raw
  units and as dF/F (over ``F0`` at the peak), as quantiles, and the rates at
  other thresholds (``ratesPerMin``: 3, 4, 5, 6 and 8 SDs);
* synchrony: for each event, whether another source has an onset within
  ``sync_frames`` 200 Hz frames, against the share expected if sources were
  independent (each source's own rate);
* SILo's kinetics constants (``tau_s``, ``tau2_s``) and frame rate.

An event is a run of kept 200 Hz frames where ``dF_denoised`` exceeds ``k``
times the source's noise (the robust SD of ``dF_ls - dF_denoised``), with
``k`` 6 by default. SILo's ``events`` trace also holds the many small events
it fits to noise, and ``dF_denoised`` crosses lower thresholds often without
activity: on the GFP control 847983 (every kept source false) the median
false rate is 62 per minute at 3 SDs (the activity mask's threshold, where
masking noise costs little), 15 at 4, 3 at 5, 0.6 at 6 and 0 at 8. Events
smaller than ``k`` SDs are not counted: the rates and sizes describe the
events above the detection limit. Sizes are in SILo's raw units: photons need
the session's gain (the registration statistics' photon model), which this
record does not assume.
"""

from __future__ import annotations

import numpy as np

from .f0_mask import source_noise

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
EVENT_K = 6.0
RATE_KS = (3.0, 4.0, 5.0, 6.0, 8.0)


def events(den: np.ndarray, threshold: float, keep: np.ndarray):
    """``(starts, ends)`` (end exclusive) of the runs of kept frames where
    ``den`` exceeds ``threshold``."""
    on = np.isfinite(den) & (den > threshold) & keep
    if not on.any():
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def event_sizes(den: np.ndarray, f0: np.ndarray, starts, ends):
    """Peak of ``dF_denoised`` in each event (raw) and over ``F0`` at the
    peak (dF/F)."""
    raw, dff = [], []
    for a, b in zip(starts, ends):
        k = a + int(np.nanargmax(den[a:b]))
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


def path_statistics(
    run, d: int, sync_frames: int = 2, k: float = EVENT_K
) -> dict:
    """Event statistics of path ``d`` (one-based) of a SILo run
    (:class:`~giant_python.viewer.run.SiloRun`); events cross ``k`` noise
    SDs."""
    p = run.path(d)
    hz = float(run.param("analyzeHz", 200.0) or 200.0)
    out = {
        "path": d,
        "analyzeHz": hz,
        "tau_s": float(run.param("tau_s", np.nan)),
        "tau2_s": float(run.param("tau2_s", np.nan)),
        "thresholdSD": float(k),
        "sources": [],
    }
    n = p.sources.n
    if n == 0:
        out["synchrony"] = synchrony([], 0, np.zeros(0, bool), sync_frames)
        return out
    tr = run.traces(d)
    den, f0 = tr["dF_denoised"], tr["F0"]
    keep = ~np.asarray(p.discard, bool)
    sigma = (
        source_noise(tr["dF_ls"], den, p.discard)
        if "dF_ls" in tr
        else np.full(n, np.nan)
    )
    minutes = keep.sum() / hz / 60.0
    starts = []
    for s in range(n):
        thr = k * sigma[s] if np.isfinite(sigma[s]) else np.inf
        st, en = events(den[:, s], thr, keep)
        starts.append(st)
        raw, dff = event_sizes(den[:, s], f0[:, s], st, en)
        rates = {}
        for kk in RATE_KS:
            t_k = kk * sigma[s] if np.isfinite(sigma[s]) else np.inf
            n_k = events(den[:, s], t_k, keep)[0].size
            rates[f"{kk:g}"] = float(n_k / minutes) if minutes > 0 else None
        out["sources"].append(
            {
                "rc": [float(v) for v in p.sources.rc[s]],
                "width": float(p.sources.width[s]),
                "snr": float(p.sources.snr[s]),
                "kineticScore": float(p.sources.kinetic_score[s]),
                "noise": float(sigma[s]),
                "events": int(st.size),
                "ratePerMin": (
                    float(st.size / minutes) if minutes > 0 else None
                ),
                "sizeRaw": _quantiles(raw),
                "sizeDff": _quantiles(dff),
                "ratesPerMin": rates,
                "f0Median": float(np.nanmedian(f0[keep, s])),
            }
        )
    out["keptMinutes"] = float(minutes)
    out["synchronyFrames"] = int(sync_frames)
    out["synchrony"] = synchrony(starts, den.shape[0], keep, sync_frames)
    return out
