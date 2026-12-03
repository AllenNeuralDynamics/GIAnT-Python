"""Per-trial F0 images from the F0 network's baseline.

slap2-f0 predict-registered writes one <stem>_BASELINE-80Hz.h5 per
trial-path: the baseline of the trial's registered 80 Hz movie, in movie
counts, (frame, MATLAB column, MATLAB row), NaN outside the trial's
valid pixels. For the spine-size readout each trial's baseline is averaged
over its kept frames (those not discarded for motion, as SiLo discards them
from the alignment file's recNegErr, and not in the first or last
trim_s seconds) and resampled into a run's consensus frame through that
run's across-trial map (bilinear, NaN outside the image or next to NaN, as
warp_trial_image). Trials of different sizes are placed at the top left
of the consensus canvas first, as SiLo places them.

The network gives a value at every registered frame, including those that
SiLo discards (it fills them from neighbouring frames); they are left out
here, as GIAnT-MATLAB's F0im leaves out discard_frames.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from ..extraction.raster.alignment import TrialWarp, interp2_linear
from ..extraction.raster.baseline_map import baseline_file
from ..extraction.raster.trial import discard_frames
from .summary_io import TrialMap

ALIGNMENT_SUFFIX = "_ALIGNMENTDATA.h5"


def trim_frames(trim_s: float, align_hz: float) -> int:
    """Frames left out at each end of a trial: round(trim_s * align_hz).

    Returns
    -------
    int
        Number of frames left out at each end of the trial.
    """
    return int(math.floor(trim_s * align_hz + 0.5))


def trim_dropped(keep: np.ndarray, n_trim: int) -> bool:
    """Whether :func:`kept_frames` dropped the trim (a trial too short to trim).

    That is, a kept frame lies within n_trim frames of either end.

    Returns
    -------
    bool
        True if a kept frame lies within n_trim frames of either end of the trial.
    """
    keep = np.asarray(keep, bool).ravel()
    if n_trim <= 0:
        return False
    tail = keep[max(0, keep.size - n_trim) :]
    return bool(keep[:n_trim].any() or tail.any())


def kept_frames(
    rec_neg_err: np.ndarray,
    align_hz: float,
    trim_s: float = 1.0,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> np.ndarray:
    """Select a trial's registered frames that enter its F0 image.

    Frames that SiLo discards for motion (:func:`~giant_python.extraction.
    raster.trial.discard_frames`) are left out, and so are the first and last
    round(trim_s * align_hz) frames. If nothing would remain, the trim is
    dropped (GIAnT-MATLAB averages a trial too short to trim whole).

    Parameters
    ----------
    rec_neg_err : array_like
        The alignment file's recNegErr (one value per registered frame).
    align_hz : float
        Frame rate of the registered movie.
    trim_s : float
        Seconds left out at each end of the trial.
    motion_thresh, discard_initial_s : float
        SiLo's motion threshold and initial discard.

    Returns
    -------
    ndarray of bool, shape (frames,)
    """
    rne = np.asarray(rec_neg_err, dtype=np.float64).ravel()
    keep = ~discard_frames(rne, align_hz, motion_thresh, discard_initial_s)
    n_trim = trim_frames(trim_s, align_hz)
    trimmed = keep.copy()
    if n_trim > 0:
        trimmed[:n_trim] = False
        trimmed[max(0, rne.size - n_trim) :] = False
    return trimmed if trimmed.any() else keep


def read_rec_neg_err(alignment_path: str | Path) -> np.ndarray:
    """``recNegErr`` of an alignment file (one value per registered frame).

    Returns
    -------
    np.ndarray
        The recNegErr values as a flat float64 array, one per registered frame.
    """
    with h5py.File(alignment_path, "r") as f:
        return np.asarray(f["recNegErr"][()], dtype=np.float64).ravel()


def baseline_trial_mean(
    path: str | Path, keep: np.ndarray, chunk: int = 64
) -> tuple[np.ndarray, int]:
    """Mean of a network baseline file over the kept frames.

    The file is read in blocks of chunk frames, so a trial never has to
    fit in memory as float32.

    Parameters
    ----------
    path : str or Path
        A <stem>_BASELINE-80Hz.h5 file.
    keep : ndarray of bool, shape (frames,)
        Frames to average.
    chunk : int
        Frames read at once.

    Returns
    -------
    image : ndarray of float64, shape (rows, cols)
        Movie counts; NaN where no kept frame has a value.
    n_frames : int
        Number of frames averaged.

    Raises
    ------
    ValueError
        If /baseline is not three-dimensional or its frame count differs
        from the size of `keep`.
    """
    keep = np.asarray(keep, dtype=bool).ravel()
    with h5py.File(path, "r") as f:
        ds = f["baseline"]
        if ds.ndim != 3:
            raise ValueError(f"{path}: /baseline must be (frame, col, row)")
        if ds.shape[0] != keep.size:
            raise ValueError(f"{path}: {ds.shape[0]} frames, but {keep.size} frame flags")
        total = np.zeros(ds.shape[1:], np.float64)
        count = np.zeros(ds.shape[1:], np.int64)
        for i0 in range(0, ds.shape[0], chunk):
            k = keep[i0 : i0 + chunk]
            if not k.any():
                continue
            block = np.asarray(ds[i0 : i0 + k.size], dtype=np.float64)[k]
            ok = np.isfinite(block)
            total += np.where(ok, block, 0.0).sum(axis=0)
            count += ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return np.ascontiguousarray(mean.T), int(keep.sum())


def to_consensus(
    image: np.ndarray, trial_map: TrialMap | TrialWarp, trial: int, shape: tuple[int, int]
) -> np.ndarray:
    """Resample a trial's image into the consensus frame.

    Parameters
    ----------
    image : ndarray of shape (rows, cols)
        The image on the trial's registered frame.
    trial_map : object with grid_coords(trial, shape)
        The run's map from consensus to each trial's registered image
        (:class:`~giant_python.spine.summary_io.TrialMap` or
        :class:`~giant_python.extraction.raster.alignment.TrialWarp`).
    trial : int
        Zero-based trial.
    shape : tuple of int
        (rows, cols) of the consensus frame.

    Returns
    -------
    ndarray of float64, shape shape
        NaN outside the image or next to NaN.
    """
    canvas = np.full(tuple(shape), np.nan)
    h = min(shape[0], image.shape[0])
    w = min(shape[1], image.shape[1])
    canvas[:h, :w] = image[:h, :w]
    rows, cols = trial_map.grid_coords(trial, tuple(shape))
    return interp2_linear(canvas, rows, cols)


def file_identity(path: str | Path) -> dict:
    """Return the resolved path, name, size and modification time of a file.

    These are its identity for caching.

    The path keeps files of other folders apart, such as copies that kept
    their modification times.

    Returns
    -------
    dict
        path (resolved), name, size and mtime_ns of the file.
    """
    path = Path(path)
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "name": path.name,
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


@dataclass
class F0Stack:
    """Per-trial F0 images of one imaging path, in a run's consensus frame.

    Attributes
    ----------
    images : ndarray of float32, shape (trials, rows, cols)
        NaN for trials without a baseline or a map.
    n_frames : ndarray of int, shape (trials,)
        Frames averaged per trial (0 without an image).
    untrimmed : ndarray of bool, shape (trials,)
        Trials averaged without the trim, being too short to trim
        (:func:`kept_frames`); their images include the trial's ends.
    inputs : list of dict
        Per trial, the identities of the baseline and alignment files (None
        without an image).
    attrs : dict
        Settings and the first baseline file's attributes (checkpoint,
        step).
    """

    images: np.ndarray
    n_frames: np.ndarray
    untrimmed: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    inputs: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)


def network_f0_stack(
    baseline_dir: str | Path,
    moco_dir: str | Path,
    stems: list,
    trial_map: TrialMap | TrialWarp,
    shape: tuple[int, int],
    align_hz: float = 80.0,
    trim_s: float = 1.0,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
    progress: Callable[[int, int, str | None], None] | None = None,
) -> F0Stack:
    """Per-trial F0 images of one path from the network's baselines.

    Parameters
    ----------
    baseline_dir : str or Path
        Folder of <stem>_BASELINE-80Hz.h5 files.
    moco_dir : str or Path
        Folder of the <stem>_ALIGNMENTDATA.h5 files the baselines were
        predicted from (their recNegErr gives the discarded frames).
    stems : list of str or None
        Each trial's stem (E1T1DMD1), None for a trial to leave out.
    trial_map : TrialMap or TrialWarp
        The run's map from consensus to each trial's registered image.
    shape : tuple of int
        (rows, cols) of the consensus frame.
    align_hz, trim_s, motion_thresh, discard_initial_s : float
        See :func:`kept_frames`.
    progress : callable, optional
        Called with (trial, n_trials, stem) before each trial.

    Returns
    -------
    F0Stack
    """
    n = len(stems)
    images = np.full((n,) + tuple(shape), np.nan, np.float32)
    n_frames = np.zeros(n, np.int64)
    untrimmed = np.zeros(n, bool)
    n_trim = trim_frames(trim_s, align_hz)
    inputs: list = [None] * n
    attrs: dict = {
        "align_hz": float(align_hz),
        "trim_s": float(trim_s),
        "motion_thresh": float(motion_thresh),
        "discard_initial_s": float(discard_initial_s),
    }
    aligned = np.asarray(trial_map.aligned, bool)  # scans every map
    for t, stem in enumerate(stems):
        if progress is not None:
            progress(t, n, stem)
        if stem is None or not aligned[t]:
            continue
        bpath = baseline_file(baseline_dir, stem)
        apath = Path(moco_dir) / f"{stem}{ALIGNMENT_SUFFIX}"
        if not bpath.is_file() or not apath.is_file():
            continue
        keep = kept_frames(
            read_rec_neg_err(apath),
            align_hz,
            trim_s,
            motion_thresh,
            discard_initial_s,
        )
        mean, used = baseline_trial_mean(bpath, keep)
        images[t] = to_consensus(mean, trial_map, t, shape)
        n_frames[t] = used
        untrimmed[t] = used > 0 and trim_dropped(keep, n_trim)
        inputs[t] = {
            "baseline": file_identity(bpath),
            "alignment": file_identity(apath),
        }
        if "checkpoint" not in attrs:
            with h5py.File(bpath, "r") as f:
                for key in ("checkpoint", "step", "precision"):
                    if key in f.attrs:
                        v = f.attrs[key]
                        attrs[key] = v.item() if hasattr(v, "item") else v
    return F0Stack(images, n_frames, untrimmed, inputs, attrs)


def stack_key(*parts: object) -> str:
    """Hash JSON-serializable parts and arrays into a short cache key.

    Returns
    -------
    str
        The first 12 hex digits of the SHA-1 hash of the parts.
    """
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str(p.shape).encode())
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:12]
