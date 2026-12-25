"""Source seeds and their selected pixels in SiLo's consensus frame.

Port of the seeding part of GIAnT-MATLAB's SILo.m (main at 5a0673b):

1. seeds in the combined activity image (:func:`seed_sources`, the
   :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks` path); the
   threshold counts in robust SDs of the image itself (MATLAB's);
2. sources at the seeds' rounded positions, duplicates removed
   (:func:`sources_from_seeds`);
3. each source's selected pixels: a disk of selRadius around it
   (MATLAB's strel('disk', r), :func:`disk_strel`) within the pixels
   imaged in enough trials, and the pruning of sources that this clips
   (:func:`select_source_pixels`).

For peak_method="wmf", the plan seeds the aligned per-trial images with
:func:`~giant_python.extraction.raster.wmf.find_sources_wmf` before using
the same source rounding, pixel selection and pruning.

Positions are zero-based (row, col) in MATLAB's orientation. Pixel lists
are linear indices in MATLAB's column-major order, row + col * rows, so
that a sorted list is in the order of MATLAB's find.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import convolve2d

from .alignment import matlab_round
from .peaks import _MAD_SCALE, get_act_im_peaks

#: How the plan seeds: at the maxima of the recorded events' precision map
#: (``"precision_map"``, :mod:`~giant_python.extraction.raster.precision_map`), where these
#: events exceed their local background (``"local_background"``,
#: :mod:`~giant_python.extraction.raster.background_seeds`), at Gaussian peaks of the combined
#: activity image (``"getactimpeaks"``, MATLAB's) or by whitened matched filtering (``"wmf"``).
SEEDING_METHODS = ("precision_map", "local_background", "getactimpeaks", "wmf")
#: The methods that seed from the events the recording-scope censor records.
EVENT_METHODS = ("precision_map", "local_background")

# offsets of the periodic lines of MATLAB's disk decomposition
_DISK_LINES = {
    4: ((1, 0), (1, 1), (0, 1), (-1, 1)),
    6: ((1, 0), (1, 2), (2, 1), (0, 1), (-1, 2), (-2, 1)),
    8: (
        (1, 0),
        (2, 1),
        (1, 1),
        (1, 2),
        (0, 1),
        (-1, 2),
        (-1, 1),
        (-2, 1),
    ),
}


def _dilate_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dilate one binary shape by another, grown to hold the result.

    This is MATLAB's imdilate(..., 'full').

    Returns
    -------
    np.ndarray
        The boolean dilation of a by b.
    """
    return convolve2d(a.astype(np.int64), b.astype(np.int64)) > 0


def _periodic_line(reps: int, offset: tuple[int, int]) -> np.ndarray:
    """Build MATLAB's strel('periodicline', reps, offset).

    The shape holds the points k * offset for k in -reps .. reps.

    Returns
    -------
    np.ndarray
        The boolean line neighbourhood.
    """
    dr, dc = offset
    line = np.zeros((2 * reps * abs(dr) + 1, 2 * reps * abs(dc) + 1), bool)
    for k in range(-reps, reps + 1):
        line[reps * abs(dr) + k * dr, reps * abs(dc) + k * dc] = True
    return line


def disk_strel(radius: int, n: int = 4) -> np.ndarray:
    """Neighbourhood of MATLAB's strel('disk', radius, n).

    MATLAB approximates the disk by dilating n periodic lines (Adams
    1993; Jones and Soille 1996) and then lines along the rows and columns
    that make up the missing radius. The result is an octagon for n = 4
    and is smaller than the Euclidean disk: 11 x 11 for radius 6, and a full
    5 x 5 square for radius 3. Radii under 3 (or n = 0) give the
    Euclidean disk.

    Parameters
    ----------
    radius : int
        The disk's radius (non-negative).
    n : int
        Number of periodic lines: 0, 4 (MATLAB's default), 6 or 8.

    Returns
    -------
    ndarray of bool
        The square, symmetric neighbourhood with its origin in the centre.

    Raises
    ------
    ValueError
        If radius is negative or n is not 0, 4, 6 or 8.
    """
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must not be negative")
    if n not in (0, 4, 6, 8):
        raise ValueError(f"n must be 0, 4, 6 or 8, not {n}")
    if radius < 3 or n == 0:
        ax = np.arange(-radius, radius + 1)
        return ax[:, None] ** 2 + ax[None, :] ** 2 <= radius**2
    theta = math.pi / (2 * n)
    k = 2 * radius / (1 / math.tan(theta) + 1 / math.sin(theta))
    nhood = np.ones((1, 1), bool)
    for offset in _DISK_LINES[n]:
        reps = math.floor(k / math.hypot(*offset))
        nhood = _dilate_full(nhood, _periodic_line(reps, offset))
    reach = (nhood.shape[0] - 1) // 2  # the shape is symmetric
    length = 2 * (radius - reach - 1) + 1
    if length >= 3:
        nhood = _dilate_full(nhood, np.ones((1, length), bool))
        nhood = _dilate_full(nhood, np.ones((length, 1), bool))
    return nhood


def seed_heights(act_im: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Each source's seed height, as the seed threshold measures it.

    The second-largest value of the 3 x 3 neighbourhood of the source's
    pixel in the combined activity image (the statistic that
    :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks` compares
    with its threshold; NaN pixels and pixels outside the image left out),
    in robust SDs above the image's median: the background of
    :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks` (median
    and MAD-SD of the finite pixels). A first-pass seed at peak_th has
    a height above peak_th.

    Parameters
    ----------
    act_im : ndarray of shape (H, W)
        The image the sources were seeded in (ExtractionPlan.act_im).
    rows, cols : ndarray of int, shape (N,)
        The sources' pixels (zero-based).

    Returns
    -------
    ndarray, shape (N,)
        NaN where fewer than one finite value surrounds the pixel or the
        image has no spread.
    """
    act = np.asarray(act_im, dtype=np.float64)
    vals = act[np.isfinite(act)]
    out = np.full(np.size(rows), np.nan)
    if vals.size == 0:
        return out
    mu = float(np.median(vals))
    sigma = float(np.median(np.abs(vals - mu))) / _MAD_SCALE
    if not sigma > 0:
        return out
    _h, _w = act.shape
    for i, (r, c) in enumerate(zip(np.ravel(rows), np.ravel(cols))):
        r, c = int(r), int(c)
        win = act[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2].ravel()
        win = np.sort(win[np.isfinite(win)])
        if win.size:
            out[i] = (win[-2] if win.size > 1 else win[-1]) - mu
    return out / sigma


def seed_sources(
    act_im: np.ndarray,
    peak_th: float,
    soma_mask: np.ndarray | None = None,
    min_peak_distance: int = 1,
    method: str = "getactimpeaks",
    fit: str = "matlab",
    merge_px: float = 0.0,
    *,
    info: dict | None = None,
    amplitude_rule: str = "matlab",
) -> np.ndarray:
    """Seed sources in the combined activity image.

    Parameters
    ----------
    act_im : ndarray of shape (rows, cols)
        The combined activity image (NaN where not imaged in every valid
        trial).
    peak_th : float
        Threshold in robust SDs of the image (peakth).
    soma_mask : ndarray of bool, optional
        Pixels where no source may be seeded.
    min_peak_distance : int
        minPeakDistance.
    method : str
        "getactimpeaks" (maxima fitted with Gaussians). WMF requires
        the aligned trials, passed to
        :func:`~giant_python.extraction.raster.wmf.find_sources_wmf`; the
        precision map and the local background require the recorded events,
        passed to
        :func:`~giant_python.extraction.raster.precision_map.precision_map_seeds`
        and :func:`~giant_python.extraction.raster.background_seeds.background_seeds`.
    fit : {'matlab', 'local'}
        The Gaussian fits (:func:`~giant_python.extraction.raster.peaks.
        get_act_im_peaks`): MATLAB's, or the faster local ones.
    merge_px : float
        Reject a residual peak that ends closer than this to another peak
        (0: MATLAB's rule only).
    amplitude_rule : {'matlab', 'pixel'}
        The final test of every fitted peak (see
        :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks`).
    info : dict, optional
        Receives the threshold used (peak_th).

    Returns
    -------
    ndarray of shape (n, 4)
        [amplitude, row, col, sigma] of each seed (zero-based, subpixel;
        MATLAB's thetaf).

    Raises
    ------
    ValueError
        If method is unknown, "wmf" (which needs the aligned trials) or
        one of EVENT_METHODS (which need the recorded events).
    """
    method = str(method).lower()
    if method not in SEEDING_METHODS:
        raise ValueError(f"method must be one of {SEEDING_METHODS}, not {method!r}")
    if method == "wmf":
        raise ValueError(
            "WMF needs aligned per-trial activity images; use find_sources_wmf or plan_path"
        )
    if method in EVENT_METHODS:
        raise ValueError(
            f"{method} needs the recorded events of the recording-scope censor; use "
            f"{'precision_map_seeds' if method == 'precision_map' else 'background_seeds'} "
            "or plan_path"
        )
    act_im = np.asarray(act_im, dtype=np.float64)
    mask = None
    if soma_mask is not None and np.any(soma_mask):
        mask = np.asarray(soma_mask, dtype=bool)
    usable = ~np.isnan(act_im) if mask is None else ~np.isnan(act_im) & ~mask
    if not usable.any():  # SILo.m: no sources without a pixel to seed in
        return np.zeros((0, 4))
    if info is not None:
        info.update(peak_th=float(peak_th))
    return get_act_im_peaks(
        act_im,
        peak_th,
        mask,
        min_peak_distance,
        fit,
        merge_px,
        amplitude_rule,
    )


def sources_from_seeds(
    seeds: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sources at the seeds' rounded positions, without duplicates.

    Positions are rounded as MATLAB's round (halves up) and the first
    seed of each pixel is kept, in the seeds' order (unique(..., 'rows',
    'stable')). Positions are clamped to the image (a fit that ends on the
    image's last half pixel rounds to the row or column after it, which
    MATLAB would index out of bounds).

    Parameters
    ----------
    seeds : ndarray of shape (n, 4)
        [amplitude, row, col, sigma] (zero-based); for WMF seeds the
        first column is the matched-filter score and the last is NaN.
    shape : tuple of int
        (rows, cols) of the consensus frame.

    Returns
    -------
    rows, cols : ndarray of int
        The sources' pixels.
    values : ndarray of float
        The seeds' amplitudes (MATLAB's sources.V).
    """
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 4)
    # round in MATLAB's one-based coordinates, where every position is > 0
    rows = matlab_round(seeds[:, 1] + 1).astype(np.int64) - 1
    cols = matlab_round(seeds[:, 2] + 1).astype(np.int64) - 1
    rows = np.clip(rows, 0, shape[0] - 1)
    cols = np.clip(cols, 0, shape[1] - 1)
    _, first = np.unique(rows + cols * shape[0], return_index=True)
    first.sort()
    return rows[first], cols[first], seeds[first, 0]


@dataclass
class SourceSelection:
    """Result of :func:`select_source_pixels`, before pruning.

    Attributes
    ----------
    pixels : list of ndarray of int
        For each source, its selected pixels as sorted column-major linear
        indices (row + col * rows) into the consensus frame.
    keep : ndarray of bool
        Sources that keep more than min_pixels pixels and whose own
        pixel is always valid (MATLAB's keepSources).
    """

    pixels: list
    keep: np.ndarray


def select_source_pixels(
    rows: np.ndarray,
    cols: np.ndarray,
    px_always_valid: np.ndarray,
    sel_radius: int,
    min_pixels: int = 5,
) -> SourceSelection:
    """Each source's selected pixels and which sources survive.

    A source's pixels are MATLAB's strel('disk', sel_radius) around it,
    within the image and within px_always_valid. A source is kept if it
    has more than min_pixels pixels and its own pixel is valid.

    Parameters
    ----------
    rows, cols : ndarray of int
        The sources' pixels (zero-based).
    px_always_valid : ndarray of bool, shape (rows, cols)
        Pixels imaged in enough of the valid trials.
    sel_radius : int
        selRadius (ceil(2 * dXY)).
    min_pixels : int
        A source needs more selected pixels than this.

    Returns
    -------
    SourceSelection
    """
    valid = np.asarray(px_always_valid, dtype=bool)
    h, w = valid.shape
    nhood = disk_strel(sel_radius)
    half = (nhood.shape[0] - 1) // 2
    d_col, d_row = np.nonzero(nhood.T)  # column-major: sorted linear indices
    d_row, d_col = d_row - half, d_col - half
    pixels = []
    keep = np.zeros(len(rows), bool)
    for k, (r, c) in enumerate(zip(rows, cols)):
        rr, cc = r + d_row, c + d_col
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        rr, cc = rr[ok], cc[ok]
        ok = valid[rr, cc]
        pixels.append((rr[ok] + cc[ok] * h).astype(np.int64))
        keep[k] = pixels[k].size > min_pixels and valid[r, c]
    return SourceSelection(pixels, keep)
