"""Raster layout of registered trials, for the F0 network's simulator.

A registered frame is linear in the raw samples: frame formation gives each
raw pixel the weighted mean of its samples around the frame's line time, and
registration resamples the raw pixels by the frame's rigid shift
(:mod:`giant_python.registration.frames`,
:mod:`giant_python.registration.interpolation`). The simulator of
`slap2-F0-network <https://github.com/AllenNeuralDynamics/slap2-F0-network>`_
draws raw photon samples and forms frames as the recording's were formed, so
that its noise has each pixel's own sampling. It does not read raw
recordings; this module writes what it needs, one small file per trial and
imaging path, ``<stem>_F0LAYOUT.h5``:

* which samples every raw pixel gets (the raster's slots: line within the
  cycle, position on the line, pixel, and the slot that shares photon pulses
  with it) and how the trial's frames were formed
  (frame lines, kernel, the frames' motion, the registration window);
* each slot's mean and share of zeros, per channel;
* the single-photon pulses of the trial: histograms of the pulse heights and
  of how a pulse is split between a sample and the next one on its line.

:func:`reference_frames` forms registered frames from such a file and the
samples of its slots. It states what the file means and is checked against
registration's movies; it is written for clarity, not speed.

Only registrations without online compensation are supported
(``compensateOnline`` off, the setting of the F0 training data): with it a
sample's raw pixel depends on its line's online offsets, which this file
does not hold.

Conventions: arrays as h5py reads them, in NumPy's orientation. Slot lines
and frame lines are one-based, as everywhere in GIAnT; cycles, pixel
positions and slot indices are zero-based.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import h5py
import numpy as np

from ..io.slap2_raster import INVALID_SAMPLE

log = logging.getLogger(__name__)

LAYOUT_VERSION = 2
"""Version of the file layout."""

HEIGHT_BINS = 1024
"""Bins of the pulse-height histograms: heights 1 .. ``HEIGHT_BINS`` raw
units, the last bin holding every larger one."""

SPLIT_BINS = 20
"""Bins of the split-fraction histogram over (0, 1)."""

DIM_ZERO_SHARE = 0.95
"""A pair of consecutive samples counts as dim when both are zero in at
least this share of its cycles. A pulse of the pair's earlier slot then
coincides with one of the later slot's own in at most about 2.5% of its
cycles, usually far fewer; such a coincidence is counted as one split pulse.
Brighter pairs are never used: a recording without dim pairs gets empty
histograms."""

MIN_PAIR_CYCLES = 100
"""A pair needs this many cycles with both samples valid."""

PAIR_CHUNK = 2048
"""Pairs whose samples are compared at once."""

_REGISTERED = "_REGISTERED_DOWNSAMPLED-"


def sharing_slots(layout) -> tuple:
    """Which consecutive samples share photon pulses.

    A pulse on the boundary between two consecutive samples of a line is
    split between them only where the scan runs on from one pixel to its
    neighbour. Where it jumps to another part of the raster (from one ROI
    to the next), the two samples share nothing: on a GFP recording
    (847983) consecutive samples of neighbouring pixels correlate by
    0.17-0.22, those across a jump by -0.01.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.

    Returns
    -------
    nxt : ndarray of int
        For each slot, the slot that shares pulses with it: the one sampled
        right after it on its line if that is a pixel within one row and
        one column of its own, else -1.
    start, end : ndarray of bool
        Whether nothing precedes, or follows, the slot that could share a
        pulse with it: it starts or ends its line, or the scan jumps there.
        A slot beside a sample that is not a raster slot (a gap in
        ``slot_pos``) is neither: that sample is not seen.
    """
    from ..registration.stats.gain import next_slots

    nxt = next_slots(layout.slot_line, layout.slot_pos)
    row = (layout.slot_pixel - 1) // layout.n_cols
    col = (layout.slot_pixel - 1) % layout.n_cols
    to = np.maximum(nxt, 0)
    near = (np.abs(row[to] - row) <= 1) & (np.abs(col[to] - col) <= 1)
    jump = (nxt >= 0) & ~near
    after_jump = np.zeros(nxt.size, dtype=bool)
    after_jump[nxt[jump]] = True
    last_pos = layout.n_per_channel[layout.slot_line - 1] - 1
    start = (layout.slot_pos == 0) | after_jump
    end = (layout.slot_pos == last_pos) | jump
    return np.where(jump, -1, nxt), start, end


def layout_path(movie_path: Union[str, Path]) -> Path:
    """The layout file of a registered movie.

    ``<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5`` (or ``.tif``) gives
    ``<stem>_F0LAYOUT.h5`` in the same folder; any other name
    ``<name>_F0LAYOUT.h5``.
    """
    p = Path(movie_path)
    if _REGISTERED in p.name:
        return p.with_name(p.name.split(_REGISTERED, 1)[0] + "_F0LAYOUT.h5")
    return p.with_name(f"{p.stem}_F0LAYOUT.h5")


def slot_statistics(samples) -> dict:
    """Mean and share of zeros of every slot.

    Parameters
    ----------
    samples : torch.Tensor of int16
        ``(channels, slots, cycles)`` raw samples, -32768 where invalid.

    Returns
    -------
    dict
        ``mean`` and ``zero_share`` ``(channels, slots)`` float32 over each
        slot's valid samples (NaN without any) and ``valid_share``
        ``(channels, slots)`` float32.
    """
    import torch

    n_ch, n_slots, n_cycles = samples.shape
    out = {
        k: np.full((n_ch, n_slots), np.nan, np.float32)
        for k in ("mean", "zero_share", "valid_share")
    }
    step = max(1, 4_000_000 // max(1, n_cycles))
    for ch in range(n_ch):
        for a in range(0, n_slots, step):
            x = samples[ch, a : a + step]
            ok = x != INVALID_SAMPLE
            n = ok.sum(1).to(torch.float64)
            total = torch.where(ok, x, 0).to(torch.int64).sum(1)
            zeros = (ok & (x == 0)).sum(1).to(torch.float64)
            some = (n > 0).cpu().numpy()
            n_np = n.cpu().numpy()
            sl = slice(a, a + x.shape[0])
            out["valid_share"][ch, sl] = n_np / max(1, n_cycles)
            mean = np.full(x.shape[0], np.nan)
            zero = np.full(x.shape[0], np.nan)
            mean[some] = total.cpu().numpy()[some] / n_np[some]
            zero[some] = zeros.cpu().numpy()[some] / n_np[some]
            out["mean"][ch, sl] = mean
            out["zero_share"][ch, sl] = zero
    return out


def pulse_statistics(
    samples, nxt: np.ndarray, line_start=None, line_end=None
) -> dict:
    """Single-photon pulses measured on dim pairs of consecutive samples.

    A photon's pulse falls into one sample, or is split between a sample
    and the next one on its line. For a pair of consecutive slots ``(a,
    b)`` that is dim (:data:`DIM_ZERO_SHARE`), a cycle in which ``a`` is
    non-zero, while the samples before ``a`` and after ``b`` on the line
    are zero, holds one whole pulse that arrived in ``a``: its height is
    ``x_a + x_b``, and it is split when ``b`` is non-zero too, by the
    fraction ``x_a / (x_a + x_b)``. Only the pulses of the earlier slot are
    counted: one of the later slot that is split leaves the pair. The
    share of split pulses among the counted ones is therefore the
    probability that a pulse is split, whatever the two slots' rates.

    A line can hold samples that are not raster slots (their positions are
    gaps in ``slot_pos``), and a pulse can be split with such a sample
    unseen. A pair is therefore used only when the sample before ``a`` and
    the one after ``b`` are either slots or do not exist, because ``a``
    starts or ``b`` ends the line.

    Parameters
    ----------
    samples : torch.Tensor of int16
        ``(channels, slots, cycles)`` raw samples of all slots of the lines
        concerned, -32768 where invalid.
    nxt : ndarray of int
        Each slot's next slot on its line, -1 for none
        (:func:`giant_python.registration.stats.gain.next_slots`).
    line_start, line_end : ndarray of bool, optional
        Whether each slot is the first, or the last, sample of its line.
        Default: a slot that no slot precedes starts its line and one that
        none follows ends it (lines of raster slots only).

    Returns
    -------
    dict
        Per channel: ``height_single`` and ``height_split`` ``(channels,
        HEIGHT_BINS)`` int64 histograms of the heights of the unsplit and
        the split pulses of the pairs' earlier slots, ``split_fraction``
        ``(channels, SPLIT_BINS)`` int64,
        ``pairs`` (dim pairs used) and ``pair_cycles`` (their cycles in
        which the pair was isolated), each ``(channels,)``. Without dim
        pairs the histograms are empty: the recording's pulses cannot be
        measured this way, and brighter pairs, in which two pulses often
        coincide, are not used instead. Among the counted pulses, the share
        that are two coinciding pulses is about the pulse rate per pair
        cycle, ``(sum(height_single) + sum(height_split)) / pair_cycles``.
    """
    import torch

    n_ch, n_slots, n_cycles = samples.shape
    nxt = np.asarray(nxt, dtype=np.int64)
    first = np.flatnonzero(nxt >= 0)
    second = nxt[first]
    prev = np.full(n_slots, -1, dtype=np.int64)
    prev[second] = first
    before, after = prev[first], nxt[second]
    # the pair's outer neighbours must be seen, or not exist
    seen = np.ones(first.size, dtype=bool)
    if line_start is not None:
        seen &= (before >= 0) | np.asarray(line_start, dtype=bool)[first]
    if line_end is not None:
        seen &= (after >= 0) | np.asarray(line_end, dtype=bool)[second]
    first, second = first[seen], second[seen]
    before, after = before[seen], after[seen]
    out = {
        "height_single": np.zeros((n_ch, HEIGHT_BINS), np.int64),
        "height_split": np.zeros((n_ch, HEIGHT_BINS), np.int64),
        "split_fraction": np.zeros((n_ch, SPLIT_BINS), np.int64),
        "pairs": np.zeros(n_ch, np.int64),
        "pair_cycles": np.zeros(n_ch, np.int64),
    }
    if first.size == 0:
        return out
    dev = samples.device

    def rows(ch, idx):
        """Samples of slots ``idx`` (zeros and valid where ``idx`` is -1:
        no neighbour on the line)."""
        x = samples[ch, torch.from_numpy(np.maximum(idx, 0)).to(dev)]
        none = torch.from_numpy(idx < 0).to(dev)[:, None]
        return torch.where(none, torch.zeros_like(x), x)

    for ch in range(n_ch):
        both_zero = np.zeros(first.size)
        n_valid = np.zeros(first.size)
        for a in range(0, first.size, PAIR_CHUNK):
            sl = slice(a, a + PAIR_CHUNK)
            xa, xb = rows(ch, first[sl]), rows(ch, second[sl])
            ok = (xa != INVALID_SAMPLE) & (xb != INVALID_SAMPLE)
            n = ok.sum(1).to(torch.float64)
            z = (ok & (xa == 0) & (xb == 0)).sum(1).to(torch.float64)
            n_valid[sl] = n.cpu().numpy()
            both_zero[sl] = (z / n.clamp(min=1)).cpu().numpy()
        dim = np.flatnonzero(
            (n_valid >= MIN_PAIR_CYCLES) & (both_zero >= DIM_ZERO_SHARE)
        )
        out["pairs"][ch] = dim.size
        cycles = 0
        for a in range(0, dim.size, PAIR_CHUNK):
            sel = dim[a : a + PAIR_CHUNK]
            xa, xb = rows(ch, first[sel]), rows(ch, second[sel])
            xp, xq = rows(ch, before[sel]), rows(ch, after[sel])
            alone = (
                (xa != INVALID_SAMPLE)
                & (xb != INVALID_SAMPLE)
                & (xp == 0)
                & (xq == 0)
            )
            xa = torch.where(alone, xa, 0).to(torch.int64)
            xb = torch.where(alone, xb, 0).to(torch.int64)
            height = xa + xb
            cycles += int(alone.sum())
            split = (xa > 0) & (xb > 0)
            single = (xa > 0) & (xb == 0)
            for key, mask in (
                ("height_single", single),
                ("height_split", split),
            ):
                h = height[mask].clamp(1, HEIGHT_BINS) - 1
                out[key][ch] += (
                    torch.bincount(h, minlength=HEIGHT_BINS).cpu().numpy()
                )
            frac = xa[split].to(torch.float64) / height[split]
            bins = (frac * SPLIT_BINS).to(torch.int64).clamp(0, SPLIT_BINS - 1)
            out["split_fraction"][ch] += (
                torch.bincount(bins, minlength=SPLIT_BINS).cpu().numpy()
            )
        out["pair_cycles"][ch] = cycles
    return out


def trial_layout(
    dat: Union[str, Path],
    first_line: float,
    last_line: float,
    adata: Union[str, Path],
    settings: Optional[dict] = None,
    device: str = "cpu",
) -> dict:
    """The layout record of one registered trial and path.

    Parameters
    ----------
    dat : str or Path
        The trial's raw recording.
    first_line, last_line : float
        The trial's line range (trial table).
    adata : str or Path
        The trial's alignment file.
    settings : dict, optional
        The trial table's registration settings, for registrations that do
        not record their own (GIAnT-MATLAB's).
    device : str
        Where the samples are held.

    Returns
    -------
    dict
        ``attrs`` and the arrays :func:`write_layout` stores.

    Raises
    ------
    ValueError
        For a registration that undid the online correction, or whose frame
        times or window differ from the alignment file's.
    """
    from ..pipeline.reg_stats import _source, read_alignment
    from ..pipeline.reg_stats import registration_params
    import torch

    al = read_alignment(adata)
    if al["compensated"]:
        raise ValueError(
            f"{adata}: the registration undid the online correction "
            "(compensateOnline); the layout file supports registrations "
            "without it only"
        )
    params = registration_params(al, settings)
    layout, source, ds = _source(
        dat, first_line, last_line, al, params, device
    )
    former, win = source.former, source.window
    h, w = win.shape
    pad_r, pad_c = al["out_shape"][0] - h, al["out_shape"][1] - w
    if pad_r != pad_c or pad_r < 0 or pad_r % 2:
        raise ValueError(
            f"{adata}: registered frame {al['out_shape']} does not fit the "
            f"window {(h, w)} with an equal margin on every side"
        )
    inside = source.pixels.cpu().numpy()
    ids = former.pixels[inside]  # one-based DMD pixel IDs, ascending
    plane = layout.line_fast_z[layout.slot_line - 1] == former.z_idx
    at = np.minimum(np.searchsorted(ids, layout.slot_pixel), ids.size - 1)
    slots = np.flatnonzero(plane & (ids[at] == layout.slot_pixel))
    nxt_all, line_start, line_end = sharing_slots(layout)
    renumber = np.full(layout.slot_line.size, -1, dtype=np.int64)
    renumber[slots] = np.arange(slots.size)
    nxt = nxt_all[slots]
    nxt = np.where(nxt >= 0, renumber[np.maximum(nxt, 0)], -1)
    samples = former._samples
    stats = slot_statistics(
        samples[:, torch.from_numpy(slots).to(samples.device)]
    )
    pulses = pulse_statistics(
        samples, np.where(plane, nxt_all, -1), line_start, line_end
    )
    p = layout.lines_per_cycle
    dt = int(source.dt)
    attrs = {
        "layout_version": LAYOUT_VERSION,
        "recording": Path(dat).name,
        "alignment": Path(adata).name,
        "lines_per_cycle": int(p),
        "line_period_s": float(layout.line_period_s),
        "total_lines": int(layout.total_lines),
        "dmd_rows": int(layout.n_rows),
        "dmd_cols": int(layout.n_cols),
        "num_channels": int(layout.num_channels),
        "align_hz": float(al["align_hz"]),
        "kernel_dt_lines": dt,
        "reach_lines": int(max(3 * dt, p)),
        "cycle0": int(former.cycle0),
        "n_cycles": int(former.n_cycles),
        "first_line": float(first_line),
        "last_line": float(last_line),
        "window_row0": int(win.trim_rows[0]) - 1,
        "window_col0": int(win.trim_cols[0]) - 1,
        "window_rows": int(h),
        "window_cols": int(w),
        "margin": int(pad_r // 2),
        "unlit_masked": bool(al["unlit_masked"]),
        "compensated": False,
        "dim_zero_share": DIM_ZERO_SHARE,
    }
    return {
        "attrs": attrs,
        "frames/lines": np.asarray(ds, dtype=np.int64),
        "frames/motion": np.asarray(al["motion"], dtype=np.float64),
        "slots/index": slots.astype(np.int64),
        "slots/line": layout.slot_line[slots].astype(np.int32),
        "slots/pos": layout.slot_pos[slots].astype(np.int32),
        "slots/pixel": at[slots].astype(np.int32),
        "slots/next": nxt.astype(np.int32),
        "slots/line_end": line_end[slots].astype(np.uint8),
        "slots/mean": stats["mean"],
        "slots/zero_share": stats["zero_share"],
        "slots/valid_share": stats["valid_share"],
        "pixels/row": win.rows.cpu().numpy().astype(np.int32),
        "pixels/col": win.cols.cpu().numpy().astype(np.int32),
        **{f"photon/{k}": v for k, v in pulses.items()},
    }


def write_layout(path: Union[str, Path], record: dict) -> None:
    """Write a layout record (:func:`trial_layout`) to ``path``.

    The file is written under a temporary name and moved into place.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    try:
        with h5py.File(tmp, "w") as f:
            for key, value in record["attrs"].items():
                f.attrs[key] = value
            for key, value in record.items():
                if key == "attrs":
                    continue
                arr = np.asarray(value)
                f.create_dataset(
                    key,
                    data=arr,
                    compression="gzip" if arr.size > 64 else None,
                    shuffle=arr.size > 64,
                )
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_layout(path: Union[str, Path]) -> dict:
    """Read a layout file.

    Returns
    -------
    dict
        ``attrs`` (dict) and the datasets under their paths
        (``frames/lines`` and so on) as NumPy arrays.
    """
    out = {}
    with h5py.File(path, "r") as f:
        version = int(f.attrs.get("layout_version", 0))
        if version != LAYOUT_VERSION:
            raise ValueError(
                f"{path}: layout version {version}, expected {LAYOUT_VERSION}"
            )
        out["attrs"] = {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in f.attrs.items()
        }

        def visit(name, obj):
            """Collect every dataset."""
            if isinstance(obj, h5py.Dataset):
                out[name] = obj[()]

        f.visititems(visit)
    return out


def _corner_values(image: np.ndarray, rows: np.ndarray, cols: np.ndarray):
    """``image`` at ``rows`` x ``cols``, NaN outside it."""
    h, w = image.shape
    out = image[np.clip(rows, 0, h - 1)][:, np.clip(cols, 0, w - 1)].copy()
    out[(rows < 0) | (rows >= h)] = np.nan
    out[:, (cols < 0) | (cols >= w)] = np.nan
    return out


def reference_frames(
    layout: dict, samples: np.ndarray, frames: Optional[Sequence[int]] = None
) -> np.ndarray:
    """Registered frames of the samples of a layout file's slots.

    The definition of the file's contents: each raw pixel's value at a
    frame is the weighted mean of its valid samples within ``reach_lines``
    of the frame's line, with weights ``exp(-|line distance| /
    kernel_dt_lines)``; the pixel's freshness is the first channel's summed
    weights. The registered pixel ``(i, j)`` (zero-based, on the window
    padded by ``margin``) reads the raw window at ``(i - margin + motion_r,
    j - margin + motion_c)``: the four pixels around that position, each
    with its bilinear coefficient times its freshness. It is NaN where any
    of the four has no valid sample or lies outside the window, and in
    frames without motion.

    Parameters
    ----------
    layout : dict
        A layout file's contents (:func:`read_layout`).
    samples : ndarray
        ``(channels, slots, cycles)`` raw values of the file's slots (in
        its order) for the cycles ``cycle0 ... cycle0 + n_cycles - 1``;
        -32768 marks invalid samples.
    frames : sequence of int, optional
        Zero-based frames to form (default: all).

    Returns
    -------
    ndarray of float64
        ``(channels, frames, window_rows + 2 margin, window_cols + 2
        margin)``.
    """
    at = layout["attrs"]
    p, dt, reach = (
        at["lines_per_cycle"],
        at["kernel_dt_lines"],
        at["reach_lines"],
    )
    h, w, m = at["window_rows"], at["window_cols"], at["margin"]
    lines = layout["frames/lines"]
    motion = layout["frames/motion"]
    slot_line = layout["slots/line"].astype(np.int64)
    pix = layout["slots/pixel"].astype(np.int64)
    flat = layout["pixels/row"].astype(np.int64) * w + layout["pixels/col"]
    n_ch, n_slots, n_cycles = samples.shape
    x = np.asarray(samples, dtype=np.float64)
    valid = np.asarray(samples) != INVALID_SAMPLE
    index = np.arange(lines.size) if frames is None else np.asarray(frames)
    out = np.full((n_ch, index.size, h + 2 * m, w + 2 * m), np.nan)
    cycles = at["cycle0"] + np.arange(n_cycles)
    for k, i in enumerate(index):
        t = int(lines[i])
        if not np.all(np.isfinite(motion[i])):
            continue
        # the cycles with a line in reach, and their samples' weights
        near = np.flatnonzero(
            (cycles * p + p >= t - reach) & (cycles * p + 1 <= t + reach)
        )
        dist = np.abs(t - (cycles[near][None, :] * p + slot_line[:, None]))
        wgt = np.where(dist <= reach, np.exp(-dist / dt), 0.0)
        num = np.zeros((n_ch, h * w))
        den = np.zeros((n_ch, h * w))
        for ch in range(n_ch):
            ok = valid[ch][:, near]
            wv = np.where(ok, wgt, 0.0)
            np.add.at(num[ch], flat[pix], (wv * x[ch][:, near]).sum(1))
            np.add.at(den[ch], flat[pix], wv.sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = np.where(den > 0, num / den, np.nan).reshape(n_ch, h, w)
        fresh = den[0].reshape(h, w)
        # the output grid's positions in the window (zero-based)
        pos_r = np.arange(h + 2 * m) - m + float(motion[i, 0])
        pos_c = np.arange(w + 2 * m) - m + float(motion[i, 1])
        fr = pos_r[0] - np.floor(pos_r[0])
        fc = pos_c[0] - np.floor(pos_c[0])
        r_lo, r_hi = np.floor(pos_r).astype(int), np.ceil(pos_r).astype(int)
        c_lo, c_hi = np.floor(pos_c).astype(int), np.ceil(pos_c).astype(int)
        corners = (
            (r_lo, c_lo, (1 - fc) * (1 - fr)),
            (r_lo, c_hi, fc * (1 - fr)),
            (r_hi, c_lo, (1 - fc) * fr),
            (r_hi, c_hi, fc * fr),
        )
        den_out = np.zeros((h + 2 * m, w + 2 * m))
        num_out = np.zeros((n_ch, h + 2 * m, w + 2 * m))
        for rows, cols, coef in corners:
            cf = coef * _corner_values(fresh, rows, cols)
            den_out += cf
            for ch in range(n_ch):
                num_out[ch] += cf * _corner_values(raw[ch], rows, cols)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, k] = num_out / den_out
    return out


def export_layouts(
    trial_table: Union[str, Path],
    out_dir: Optional[Union[str, Path]] = None,
    *,
    datadr: Optional[Union[str, Path]] = None,
    moco: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    overwrite: bool = False,
    paths: Optional[Sequence[int]] = None,
    trials: Optional[Sequence[int]] = None,
) -> list:
    """Layout files of every registered trial of a trial table.

    Parameters
    ----------
    trial_table : str or Path
        A trial table with ``motion_correction`` (it is not changed).
    out_dir : str or Path, optional
        Folder for the files (default: next to each registered movie).
    datadr, moco : str or Path, optional
        The raw-data folder and the motion-correction folder, if they moved
        since the table was written.
    device : str
        ``'cpu'`` (default), ``'auto'``, ``'cuda'`` or ``'cuda:N'``: where
        each trial's samples are held.
    overwrite : bool
        Write files that exist again.
    paths, trials : sequence of int, optional
        One-based paths (DMDs) and trials (default: all).

    Returns
    -------
    list of dict
        Per trial: ``out``, ``error`` (None if written or kept) and
        ``seconds``.
    """
    from ..io.trial_table import read_trial_table
    from ..pipeline.reg_stats import _grid, _selected, _table_settings
    from ..pipeline.register import recorded_cells
    from ..registration.multiroi import resolve_device

    path = Path(trial_table)
    tt = read_trial_table(path)
    if tt.slap2_info is None:
        raise ValueError("the trial table has no slap2_info")
    files = np.atleast_2d(np.asarray(tt.filename, dtype=object))
    shape = files.shape
    mc = tt.motion_correction or {}
    fn_reg = _grid(mc.get("fn_reg_ds", np.full(shape, "")), shape)
    fn_ad = _grid(mc.get("fn_adata", np.full(shape, "")), shape)
    first = np.asarray(tt.slap2_info.first_line, float).reshape(shape)
    last = np.asarray(tt.slap2_info.last_line, float).reshape(shape)
    present = recorded_cells(files) & recorded_cells(fn_reg)
    present &= _selected(shape, paths, trials)
    moco = Path(moco) if moco else Path(tt.savedr) / "motion_correction"
    datadr = Path(datadr) if datadr else Path(tt.datadr)
    settings = _table_settings(path)
    dev = str(resolve_device(device))
    results = []
    for d, t in zip(*np.nonzero(present)):
        movie, adata = moco / str(fn_reg[d, t]), moco / str(fn_ad[d, t])
        out = layout_path(movie)
        if out_dir is not None:
            out = Path(out_dir) / out.name
        res = {"out": str(out), "error": None, "seconds": 0.0}
        results.append(res)
        if out.exists() and not overwrite:
            log.info("%s exists; skipping", out.name)
            continue
        start = time.perf_counter()
        try:
            if not adata.exists():
                raise FileNotFoundError(f"{adata.name} is missing")
            record = trial_layout(
                datadr / str(files[d, t]),
                float(first[d, t]),
                float(last[d, t]),
                adata,
                settings,
                dev,
            )
            record["attrs"]["path"] = int(d) + 1
            record["attrs"]["trial"] = int(t) + 1
            write_layout(out, record)
        except Exception as exc:  # reported per trial
            log.exception("layout failed for %s", movie.name)
            res["error"] = repr(exc)
        res["seconds"] = time.perf_counter() - start
    return results


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments of ``giant export-f0-layout``."""
    parser.add_argument("trial_table", help="Path to trial_table.h5.")
    parser.add_argument(
        "--out",
        default=None,
        help="Folder for the layout files (default: next to each "
        "registered movie).",
    )
    parser.add_argument(
        "--datadr",
        default=None,
        help="Raw-data folder, if it moved since the table was written.",
    )
    parser.add_argument(
        "--moco",
        default=None,
        help="Motion-correction folder (default: <savedr>/"
        "motion_correction).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="'cpu' (default), 'auto', 'cuda' or 'cuda:N'.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Write layout files that exist again.",
    )
    for name in ("paths", "trials"):
        parser.add_argument(
            f"--{name}",
            type=lambda v: [int(x) for x in v.split(",") if x],
            default=None,
            help=f"One-based {name}, comma-separated (default: all).",
        )


def run_command(args: argparse.Namespace) -> int:
    """Handle ``giant export-f0-layout``; nonzero if a trial failed."""
    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.INFO)
    results = export_layouts(
        args.trial_table,
        args.out,
        datadr=args.datadr,
        moco=args.moco,
        device=args.device,
        overwrite=args.overwrite,
        paths=args.paths,
        trials=args.trials,
    )
    failed = [r for r in results if r["error"] is not None]
    print(
        f"giant export-f0-layout: {len(results) - len(failed)} of "
        f"{len(results)} trials written or kept."
    )
    for r in failed:
        print(f"  failed: {r['out']}: {r['error']}")
    return 1 if failed else 0
