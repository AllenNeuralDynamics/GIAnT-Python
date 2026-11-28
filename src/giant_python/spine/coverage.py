"""Pixels that a trial did not image although its images have values there.

SLAP2's online motion correction moves the scan with the tissue. When it
steps (for example by 3 px between two trials), a strip at the end of an
ROI falls outside the scanned pattern for the following trials. The
registered movies hold values near 0 there (many exactly 0) instead of NaN,
so every per-trial image made from them (the mean images, the network's
baseline, SILo's F0) has a dark band that looks imaged. A window that
reaches into the band reads a size that drops in those trials.

:func:`unimaged_pixels` finds the band from the per-trial mean images: in a
trial, pixels below ``frac`` of their median over trials in every mean
channel, connected (8 neighbours) to that trial's pixels without a value or
to the frame's border (the edge of the scan), and then ``dilate`` pixels
around them (registration's interpolation smears the band's edge). The
connection to the edge keeps real dimming inside an ROI from being taken
as a band, and requiring every channel keeps activity or a change in one
channel's brightness from being taken as one.

:func:`window_weight_kept` measures how much of a window's weight remains
on the pixels it is read out at.
"""

from __future__ import annotations

import warnings

import numpy as np

from .rois import RoiSet

_EIGHT = np.ones((3, 3), bool)


def unimaged_pixels(
    channels, frac: float = 0.5, dilate: int = 1
) -> np.ndarray:
    """Pixels each trial did not image, from its mean images.

    Parameters
    ----------
    channels : sequence of ndarray of shape (trials, rows, cols)
        The per-trial mean images of each channel (NaN where a trial has no
        value).
    frac : float
        A pixel is dark in a trial when it is below ``frac`` of its median
        over trials in every channel (0 finds nothing).
    dilate : int
        Pixels added around each trial's band (within its pixels with
        values).

    Returns
    -------
    ndarray of bool, shape (trials, rows, cols)
        True where a trial has values but did not image the pixel.
    """
    from scipy import ndimage

    chans = [np.asarray(c, dtype=np.float64) for c in channels]
    if not chans:
        raise ValueError("give at least one channel's mean images")
    shape = chans[0].shape
    out = np.zeros(shape, bool)
    if frac <= 0:
        return out
    dark = np.ones(shape, bool)
    for c in chans:
        if c.shape != shape:
            raise ValueError("the channels' image stacks differ in shape")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
            med = np.nanmedian(c, axis=0)
        with np.errstate(invalid="ignore"):
            dark &= c < frac * med[None]
    for t in range(shape[0]):
        nan = ~np.isfinite(chans[0][t])
        if nan.all() or not dark[t].any():
            continue
        # the frame's border counts as the scan's edge too
        edge = np.pad(nan, 1, constant_values=True)
        cand = np.pad(dark[t] & ~nan, 1, constant_values=False)
        lab, _ = ndimage.label(cand | edge, structure=_EIGHT)
        touching = np.unique(lab[edge])
        band = np.isin(lab, touching[touching > 0]) & cand
        band = band[1:-1, 1:-1]
        if dilate > 0 and band.any():
            band = ndimage.binary_dilation(
                band, structure=_EIGHT, iterations=int(dilate)
            )
        out[t] = band & ~nan
    return out


def window_weight_kept(rois: RoiSet, valid: np.ndarray) -> np.ndarray:
    """Share of each window's weight on the ``valid`` pixels (0 for a
    window without weight)."""
    vflat = np.asarray(valid, bool).ravel()
    out = np.zeros(len(rois))
    for k in range(len(rois)):
        idx, w = rois.pixels(k)
        tot = float(np.sum(w[w > 0]))
        if tot > 0:
            keep = vflat[idx] & (w > 0)
            out[k] = float(np.sum(w[keep])) / tot
    return out
