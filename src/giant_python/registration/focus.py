"""Loss of in-focus structure in registered frames, for detecting focal shifts.

Each frame of each channel is fitted, by weighted least squares, as
``g * T + a * H``. T is the mean image of the frame's chunk (at most 10 s,
the chunks of recNegErr), H = T - blur(T) is its structure finer than
:data:`SCALE_PX` (8 pixels, 2 um), and the weights 1 / (T + 0.5) are those of
photon counts. g is the frame's gain, and loss = -a / g the share of the
chunk's fine structure that the frame has lost relative to its gain: about 0
for a frame like the others, 0.1 for one whose in-focus structure is 10%
dimmer, 1 for a frame without fine structure. A frame-wide change of
brightness changes g and leaves the loss near 0; a focal shift or a
misregistered frame loses fine structure.

The template is the chunk's mean rather than its median (as recNegErr's is):
at a few photons per pixel the median is quantized and biased, and the fit
then reads a few percent of noise as structure.

Registration saves the statistics in the alignment file (:data:`LOSS_FIELD`
and :data:`GAIN_FIELD`, frames x channels in MATLAB's orientation). For
alignment files made before (or by GIAnT-MATLAB), ``giant focus-stats``
writes them to a sidecar, <stem>_FOCUS-<rate>.h5 (:func:`write_sidecar`),
and without one :func:`trial_path_focus` computes them from the registered
movie. The motion discards that use them are in
:mod:`giant_python.extraction.raster.discards`.
"""

from __future__ import annotations

import logging
import math
import os
import uuid
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

from ..io.registered_movie import SUFFIXES, current_movie
from ..parallel import pool_workers

log = logging.getLogger(__name__)

SCALE_PX = 8.0
"""Gaussian SD (pixels) below which image structure counts as fine."""

CHUNK_S = 10.0
"""Longest template chunk (seconds), as recNegErr's."""

TEMPLATE_NAN_FRACTION = 0.2
"""A template pixel is missing where more of the chunk's frames are NaN."""

MIN_PIXELS = 64
"""Fewest template pixels a fit uses; fewer give NaN."""

FOCUS_VERSION = 1
"""Version of the statistics' definition; saved ones of another are computed again."""

LOSS_FIELD = "focusLoss"
"""Alignment-file field of the per-frame loss of fine structure."""

GAIN_FIELD = "focusGain"
"""Alignment-file field of the per-frame gain."""

_BLOCK_FRAMES = 64
_KEEP_BYTES = 256 * 2**20  # a chunk this small is read once, not twice


def chunk_bounds(n_frames: int, align_hz: float) -> list[tuple[int, int]]:
    """Return recNegErr's template chunks: at most 10 s, of nearly equal length.

    Returns
    -------
    list of (int, int)
        Zero-based [start, stop) frame ranges.
    """
    if n_frames <= 0:
        return []
    n_chunks = math.ceil(n_frames / (align_hz * CHUNK_S))
    e = np.linspace(1, n_frames + 1, n_chunks + 1)
    edges = (np.sign(e) * np.floor(np.abs(e) + 0.5)).astype(int) - 1  # MATLAB round
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def nan_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores NaN pixels (and keeps them NaN).

    Returns
    -------
    np.ndarray
        The blurred image, float64.
    """
    ok = np.isfinite(image)
    num = gaussian_filter(np.where(ok, image, 0.0).astype(np.float64), sigma)
    den = gaussian_filter(ok.astype(np.float64), sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


class _ChunkFit:
    """The template of one channel in one chunk and the fit of frames to it."""

    def __init__(self, total: np.ndarray, count: np.ndarray, n_frames: int) -> None:
        """Form the template from the chunk's per-pixel sum and count of finite samples."""
        with np.errstate(divide="ignore", invalid="ignore"):
            t = total / count
        t[(n_frames - count) > TEMPLATE_NAN_FRACTION * n_frames] = np.nan
        valid = np.isfinite(t) & (t > 0)
        self.idx = np.flatnonzero(valid.ravel())
        if self.idx.size < MIN_PIXELS:
            self.idx = np.zeros(0, int)
            return
        fine = (t - nan_blur(t, SCALE_PX)).ravel()[self.idx]
        tv = t.ravel()[self.idx]
        w = 1.0 / (tv + 0.5)
        self.wt, self.wh = w * tv, w * fine
        self.c_tt, self.c_th, self.c_hh = self.wt * tv, self.wt * fine, self.wh * fine

    def fit(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit (frames, pixels) to g T + a H.

        Returns
        -------
        gain, loss : np.ndarray
            g and -a / g per frame (NaN where the fit is undetermined).
        """
        k = frames.shape[0]
        if self.idx.size == 0:
            return np.full(k, np.nan), np.full(k, np.nan)
        f = frames[:, self.idx].astype(np.float64)
        ok = np.isfinite(f)
        f0 = np.where(ok, f, 0.0)
        okf = ok.astype(np.float64)
        a11, a12, a22 = okf @ self.c_tt, okf @ self.c_th, okf @ self.c_hh
        b1, b2 = f0 @ self.wt, f0 @ self.wh
        with np.errstate(divide="ignore", invalid="ignore"):
            det = a11 * a22 - a12**2
            g = (a22 * b1 - a12 * b2) / det
            a = (a11 * b2 - a12 * b1) / det
            loss = -a / g
        bad = ~(det > 0) | ~np.isfinite(loss)
        g[bad] = np.nan
        loss[bad] = np.nan
        return g, loss


class _Movie:
    """Frames of a registered movie (HDF5 /data or TIFF pages), or of an array."""

    def __init__(self, source: str | Path | np.ndarray, num_channels: int) -> None:
        """Open the movie; an array is (frames, channels, rows, cols)."""
        self.nc = int(num_channels)
        self._h5 = self._tif = self._arr = None
        if isinstance(source, np.ndarray):
            self._arr = source
            self.n_frames = source.shape[0]
            self.shape = source.shape[2:]
            return
        path = Path(source)
        if path.suffix == ".h5" or path.name.endswith(".h5.partial"):
            self._h5 = h5py.File(path, "r")
            self._ds = self._h5[next(iter(self._h5.keys()))]
            n_pages = self._ds.shape[0]
            self.shape = self._ds.shape[1:]
        else:
            import tifffile

            self._tif = tifffile.TiffFile(path)
            n_pages = len(self._tif.pages)
            self.shape = self._tif.pages[0].shape
        self.n_frames = n_pages // self.nc

    def read(self, a: int, b: int) -> np.ndarray:
        """Frames a to b - 1 as (frames, channels, pixels) float32.

        Returns
        -------
        np.ndarray
            The frames, each channel's image flattened.
        """
        if self._arr is not None:
            x = self._arr[a:b]
        elif self._h5 is not None:
            x = self._ds[a * self.nc : b * self.nc]
        else:
            x = self._tif.asarray(key=range(a * self.nc, b * self.nc))
        return np.asarray(x, np.float32).reshape(b - a, self.nc, -1)

    def close(self) -> None:
        """Close the file."""
        if self._h5 is not None:
            self._h5.close()
        if self._tif is not None:
            self._tif.close()


def _blocks(a: int, b: int) -> Iterator[tuple[int, int]]:
    """Split frames a to b - 1 into blocks read at a time.

    Yields
    ------
    (int, int)
        [start, stop) of each block.
    """
    for s in range(a, b, _BLOCK_FRAMES):
        yield s, min(s + _BLOCK_FRAMES, b)


def chunk_sums(movie: _Movie, align_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Sum an open movie's finite samples, and count them, in each template chunk.

    Returns
    -------
    total, count : np.ndarray
        (chunks, channels, rows, cols) of the movie's pages, float64.
    """
    bounds = chunk_bounds(movie.n_frames, align_hz)
    total = np.zeros((len(bounds), movie.nc, int(np.prod(movie.shape))))
    count = np.zeros_like(total)
    for i, (a, b) in enumerate(bounds):
        for s, e in _blocks(a, b):
            x = movie.read(s, e)
            ok = np.isfinite(x)
            total[i] += np.where(ok, x, 0.0).sum(0)
            count[i] += ok.sum(0)
    shape = (len(bounds), movie.nc, *movie.shape)
    return total.reshape(shape), count.reshape(shape)


def focus_statistics(
    movie: str | Path | np.ndarray,
    num_channels: int,
    align_hz: float,
    templates: tuple[np.ndarray, np.ndarray] | None = None,
    also: Callable[[int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute each frame's gain and loss of fine structure, per channel.

    Parameters
    ----------
    movie : str, Path or np.ndarray
        A registered movie (HDF5 or TIFF, channels interleaved), or its
        frames as (frames, channels, rows, cols).
    num_channels : int
        Channels interleaved in the movie.
    align_hz : float
        Frame rate (sets the 10 s template chunks).
    templates : (np.ndarray, np.ndarray), optional
        Per chunk of :func:`chunk_bounds`, channel and pixel, the sum of the
        finite samples and their count, (chunks, channels, rows, cols) each,
        as registration accumulates them while it writes the movie; the
        movie is then read once instead of twice.
    also : callable, optional
        Called with the first frame's index and the frames (frames,
        channels, pixels) of each block that is fitted, for another
        statistic of the same frames (:mod:`.depth`) in the same reading.

    Returns
    -------
    gain, loss : np.ndarray
        (frames, channels) float64; NaN where a frame or template has too
        few pixels.
    """
    mv = _Movie(movie, num_channels)
    try:
        n, nc = mv.n_frames, mv.nc
        n_pix = int(np.prod(mv.shape))
        gain = np.full((n, nc), np.nan)
        loss = np.full((n, nc), np.nan)
        keep = (n_pix * nc * 4) * math.ceil(align_hz * CHUNK_S) <= _KEEP_BYTES
        for ci, (a, b) in enumerate(chunk_bounds(n, align_hz)):
            held = []
            if templates is not None:
                total = np.asarray(templates[0][ci], np.float64).reshape(nc, n_pix)
                count = np.asarray(templates[1][ci], np.float64).reshape(nc, n_pix)
                keep = False
            else:
                total = np.zeros((nc, n_pix))
                count = np.zeros((nc, n_pix))
                for s, e in _blocks(a, b):
                    x = mv.read(s, e)
                    ok = np.isfinite(x)
                    total += np.where(ok, x, 0.0).sum(0)
                    count += ok.sum(0)
                    if keep:
                        held.append(x)
            fits = [
                _ChunkFit(total[c].reshape(mv.shape), count[c].reshape(mv.shape), b - a)
                for c in range(nc)
            ]
            for i, (s, e) in enumerate(_blocks(a, b)):
                x = held[i] if keep else mv.read(s, e)
                if also is not None:
                    also(s, x)
                for c in range(nc):
                    gain[s:e, c], loss[s:e, c] = fits[c].fit(x[:, c])
        return gain, loss
    finally:
        mv.close()


def _oriented(x: np.ndarray, num_channels: int | None) -> np.ndarray:
    """MATLAB frames x channels as stored (channels, frames), back to (frames, channels).

    Returns
    -------
    np.ndarray
        (frames, channels) float64.
    """
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        return x[:, None]
    if num_channels is not None and x.shape[0] == num_channels and x.shape[1] != num_channels:
        return x.T
    return x


def _read_pair(grp: h5py.Group, num_channels: int | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Read gain and loss of the current version from a group, or None.

    Returns
    -------
    (np.ndarray, np.ndarray) or None
        (frames, channels) gain and loss.
    """
    if LOSS_FIELD not in grp or GAIN_FIELD not in grp:
        return None
    if int(grp[LOSS_FIELD].attrs.get("focus_version", 0)) != FOCUS_VERSION:
        return None
    return (
        _oriented(grp[GAIN_FIELD][()], num_channels),
        _oriented(grp[LOSS_FIELD][()], num_channels),
    )


def focus_fields(gain: np.ndarray, loss: np.ndarray) -> dict:
    """Return the alignment-file fields of the statistics (MATLAB frames x channels).

    Returns
    -------
    dict
        :data:`GAIN_FIELD` and :data:`LOSS_FIELD` as float32.
    """
    return {GAIN_FIELD: np.asarray(gain, np.float32), LOSS_FIELD: np.asarray(loss, np.float32)}


def mark_version(grp: h5py.Group) -> None:
    """Record the definition's version and scale on the saved loss."""
    grp[LOSS_FIELD].attrs["focus_version"] = FOCUS_VERSION
    grp[LOSS_FIELD].attrs["scale_px"] = SCALE_PX


def read_focus(alignment_path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the gain and loss that registration saved in an alignment file.

    Returns
    -------
    (np.ndarray, np.ndarray) or None
        (frames, channels) gain and loss; None if the file has none of the
        current :data:`FOCUS_VERSION`.
    """
    with h5py.File(alignment_path, "r") as f:
        nc = int(np.asarray(f["numChannels"]).ravel()[0]) if "numChannels" in f else None
        return _read_pair(f, nc)


def registered_movie(moco_dir: str | Path, stem: str, align_hz: float | None = None) -> Path | None:
    """Return the registered movie of a trial-path, or None.

    The movie at the alignment's rate (<stem>_REGISTERED_DOWNSAMPLED-80Hz
    for 80 Hz) is preferred to one at another rate. Of a TIFF and an HDF5
    file it is the alignment file's
    (:func:`giant_python.io.registered_movie.current_movie`), as SILo and
    the viewer read them.

    Returns
    -------
    Path or None
        <stem>_REGISTERED_DOWNSAMPLED-<rate>.tif or .h5 in moco_dir.
    """
    found = sorted({
        p.stem
        for p in Path(moco_dir).glob(f"{stem}_REGISTERED_DOWNSAMPLED-*")
        if p.suffix in SUFFIXES
    })
    rate = None if align_hz is None else f"-{round(align_hz)}Hz"  # as registration names it
    found.sort(key=lambda name: rate is not None and not name.endswith(rate))
    if not found:
        return None
    return current_movie(moco_dir, found[0], Path(moco_dir) / f"{stem}_ALIGNMENTDATA.h5")


def sidecar_path(movie_path: str | Path) -> Path:
    """Return the sidecar of a registered movie: <stem>_FOCUS-<rate>.h5 beside it.

    Returns
    -------
    Path
        The sidecar's path.
    """
    p = Path(movie_path)
    stem, rest = p.name.split("_REGISTERED_DOWNSAMPLED-", 1)
    return p.with_name(f"{stem}_FOCUS-{rest.rsplit('.', 1)[0]}.h5")


def _digest(alignment: h5py.File) -> str:
    """Identify the registration (frame times and motion) a sidecar was made from.

    Returns
    -------
    str
        :func:`giant_python.registration.stats.io.alignment_digest` of the file.
    """
    from .stats.io import alignment_digest

    return alignment_digest(
        np.asarray(alignment["DSframes"][()]),
        np.asarray(alignment["motionDSr"][()]),
        np.asarray(alignment["motionDSc"][()]),
    )


def write_sidecar(moco_dir: str | Path, stem: str, overwrite: bool = False) -> Path | None:
    """Compute a trial-path's statistics from its movie and save them beside it.

    For registrations whose alignment file has none (made before, or by
    GIAnT-MATLAB). The sidecar records the registration it was made from
    and is ignored once the trial is registered again.

    Returns
    -------
    Path or None
        The sidecar; None if the alignment file has the statistics already
        or there is no movie (nothing written).

    Raises
    ------
    OSError
        If the sidecar cannot be put in place and no up-to-date one is
        there (a folder that cannot be written, for example).
    """
    moco_dir = Path(moco_dir)
    adata = moco_dir / f"{stem}_ALIGNMENTDATA.h5"
    with h5py.File(adata, "r") as f:
        hz = float(np.asarray(f["alignHz"]).ravel()[0])
    movie = registered_movie(moco_dir, stem, hz)
    if movie is None or read_focus(adata) is not None:
        return None
    out = sidecar_path(movie)
    if not overwrite and _read_sidecar(out, adata, movie) is not None:
        return out
    with h5py.File(adata, "r") as f:
        nc = int(np.asarray(f["numChannels"]).ravel()[0])
        digest = _digest(f)
    identity = _movie_identity(movie)  # of the movie that is read, not of a later one
    gain, loss = focus_statistics(movie, nc, hz)
    from ..io.hdf5 import write_matlab_value

    # a temporary file of this writer's own: concurrent SILo stages may write
    # the same sidecar (each also covers its trial's other paths)
    tmp = out.with_name(f"{out.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.partial")
    try:
        with h5py.File(tmp, "w") as f:
            for key, value in focus_fields(gain, loss).items():
                write_matlab_value(f, key, value)
            mark_version(f)
            f.attrs["alignment"] = adata.name
            f.attrs["alignment_digest"] = digest
            f.attrs["movie_identity"] = identity
            f.attrs["numChannels"] = nc
        try:
            os.replace(tmp, out)
        except OSError:
            # another writer put the same statistics in place first (Windows
            # refuses to replace a file that is open for reading)
            if _read_sidecar(out, adata, movie) is None:
                raise
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _movie_identity(movie: Path) -> str:
    """Identify the movie a sidecar was computed from: its name, size and modification time.

    Returns
    -------
    str
        name:size:mtime_ns.
    """
    st = movie.stat()
    return f"{movie.name}:{st.st_size}:{st.st_mtime_ns}"


def _read_sidecar(path: Path, adata: Path, movie: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Read a sidecar made from this registration and this movie, or None.

    A sidecar of another registration (frame times and motion), or of
    another movie file (another format at the same rate, or the movie
    written again), is stale.

    Returns
    -------
    (np.ndarray, np.ndarray) or None
        (frames, channels) gain and loss.
    """
    if not path.exists():
        return None
    with h5py.File(adata, "r") as a, h5py.File(path, "r") as f:
        if f.attrs.get("alignment_digest") != _digest(a):
            return None
        if f.attrs.get("movie_identity") != _movie_identity(movie):
            return None
        return _read_pair(f, int(f.attrs.get("numChannels", 0)) or None)


_CACHE: OrderedDict = OrderedDict()
_CACHE_SIZE = 16


def trial_path_focus(moco_dir: str | Path, stem: str) -> tuple[np.ndarray, float] | None:
    """Return a trial-path's loss of fine structure and its frame rate.

    From its alignment file when registration saved the statistics there,
    else from a sidecar made from this registration (:func:`write_sidecar`),
    else computed from the registered movie (and kept for the next call in
    this process while neither file changes).

    Returns
    -------
    (np.ndarray, float) or None
        The (frames, channels) loss and alignHz; None if the trial-path has
        no alignment file or (without saved statistics) no movie.
    """
    adata = Path(moco_dir) / f"{stem}_ALIGNMENTDATA.h5"
    if not adata.exists():
        return None
    with h5py.File(adata, "r") as f:
        hz = float(np.asarray(f["alignHz"]).ravel()[0])
        nc = int(np.asarray(f["numChannels"]).ravel()[0]) if "numChannels" in f else 1
        saved = _read_pair(f, nc)
    if saved is not None:
        return saved[1], hz
    movie = registered_movie(moco_dir, stem, hz)
    if movie is None:
        return None
    side = _read_sidecar(sidecar_path(movie), adata, movie)
    if side is not None:
        return side[1], hz
    key = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in (adata, movie))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key], hz
    log.info(
        "%s: loss of fine structure computed from the movie (giant focus-stats saves it)", stem
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        loss = focus_statistics(movie, nc, hz)[1]
    _CACHE[key] = loss
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return loss, hz


def _sidecar_job(job: tuple[str, str, bool]) -> tuple[str, str | None, str | None]:
    """Write one trial-path's sidecar (in a worker process).

    Returns
    -------
    (str, str or None, str or None)
        The stem, the sidecar's path (None if none was needed) and the
        error message (None on success).
    """
    moco_dir, stem, overwrite = job
    try:
        out = write_sidecar(moco_dir, stem, overwrite)
    except Exception as exc:  # reported, the other trial-paths go on
        return stem, None, f"{type(exc).__name__}: {exc}"
    return stem, None if out is None else str(out), None


def write_sidecars(
    moco_dir: str | Path,
    overwrite: bool = False,
    workers: int = 1,
    stems: list[str] | None = None,
) -> list[tuple[str, str | None, str | None]]:
    """Write the sidecars of the trial-paths in a motion-correction folder.

    Trial-paths whose alignment files have the statistics (registered since
    December 2026) are skipped, as are sidecars that are up to date unless
    overwrite.

    Parameters
    ----------
    moco_dir : str or Path
        The motion-correction folder.
    overwrite : bool
        Compute up-to-date sidecars again.
    workers : int
        Parallel trial-paths (spawned processes).
    stems : list of str, optional
        The trial-paths (default: every alignment file's).

    Returns
    -------
    list of (str, str or None, str or None)
        Per trial-path: the stem, the sidecar (None if not needed) and the
        error (None on success).
    """
    moco_dir = Path(moco_dir)
    if stems is None:
        stems = sorted(
            p.name[: -len("_ALIGNMENTDATA.h5")] for p in moco_dir.glob("*_ALIGNMENTDATA.h5")
        )
    jobs = [(str(moco_dir), s, bool(overwrite)) for s in stems]
    n = pool_workers(min(int(workers), len(jobs)))
    if n <= 1:
        return [_sidecar_job(j) for j in jobs]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_sidecar_job, jobs))
