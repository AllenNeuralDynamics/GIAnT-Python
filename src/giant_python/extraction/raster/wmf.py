"""Source seeds from whitened matched filtering of aligned raster trials.

Port of GIAnT-MATLAB's ``findSourcesWMF.m`` at ``e61873b``. The input is
(trials, rows, columns) with NaN outside each trial's imaged area. All
positions, including anchors, are zero-based [row, column]. Ties in peak
strength follow MATLAB's column-major search order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MERGE_PX = 6
_Z_PRES = 4
_MIN_TRIALS = 2
_MIN_HALF = 2


@dataclass
class _Filter:
    """Padded FFT filter and the median and scale of its reference image."""

    ks: np.ndarray
    nf: tuple[int, int]
    med: float
    sc: float


def find_sources_wmf(
    act_t, wmf_peak_th, wmf_dip, wmf_deblend_th, nan_thresh, exclude_mask=None
):
    """Return subpixel seeds and matched-filter diagnostics for aligned trials.

    Parameters
    ----------
    act_t : array-like
        Trial images (trials, rows, columns), NaN where unmeasured.
    wmf_peak_th, wmf_dip, wmf_deblend_th : float
        Minimum filtered maximum, intervening dip and residual maximum,
        respectively. Infinite deblending threshold skips the fit.
    nan_thresh : float
        Maximum allowed fraction of missing trials at a pixel.
    exclude_mask : array-like of bool, optional
        Pixels in the common frame excluded from seeding.

    Returns
    -------
    seeds : ndarray
        Zero-based [row, column] positions, strongest first, shape (n, 2).
    info : dict
        Full-data images Z and F, source kernel K, noise autocorrelation R
        and per-seed value, n_trials and added (by deblending).
    """
    raise NotImplementedError


def _trial_images(act_t):
    """Return per-trial robust z images and neighbourhood activity (zT, zA)."""
    raise NotImplementedError


def _combine_trials(z_t, nan_thresh):
    """Robustly standardize the trial mean after the missing-coverage cut."""
    raise NotImplementedError


def _robust_z(a):
    """Standardize the measured pixels by their median and robust scale."""
    raise NotImplementedError


def _robust_scale(v):
    """Return the MAD scale with sample SD and unit-scale fallbacks."""
    raise NotImplementedError


def _filt_nan(a, k):
    """Correlate with zero padding, normalizing by the measured weights."""
    raise NotImplementedError


def _wmf_image(z):
    """Return F, K, R and the normalized frequency-domain filter for Z."""
    raise NotImplementedError


def _source_kernel(z, hw):
    """Estimate a source patch from isolated maxima or Gaussian widths."""
    raise NotImplementedError


def _finish_kernel(k, x, y, hw):
    """Subtract the border median, impose half-turn symmetry and truncate."""
    raise NotImplementedError


def _peak_widths(z):
    """Estimate Gaussian row and column widths from strong peak curvature."""
    raise NotImplementedError


def _apply_filt(flt, z):
    """Apply an existing whitened matched filter and its normalization."""
    raise NotImplementedError


def _half_norm(flt, zh):
    """Normalize the full-data filter on a half's combined image."""
    raise NotImplementedError


def _interp2(image, rows, cols):
    """Linearly interpolate a 2-D image at zero-based row and column queries."""
    raise NotImplementedError


def _candidates(f, z_a, exclude_mask, peak_th, min_trials):
    """Return eligible maxima as sorted zero-based [row, column, value]."""
    raise NotImplementedError


def _keep_candidates(cand, f, fh, dip):
    """Retain separated maxima with a sufficient dip in every available image."""
    raise NotImplementedError


def _centroids(z, kept):
    """Return the positive-Z centroids around the retained integer maxima."""
    raise NotImplementedError


def _finish_seeds(seeds, values, added, anchors, z, z_a, mask, min_trials):
    """Restore gap anchors and return surviving seeds, values, counts and flags."""
    raise NotImplementedError


def _deblend(z, zh, seeds, values, k, flt, th, merge_px, mask, anchors):
    """Fit source positions and add reproducible nearby residual maxima."""
    raise NotImplementedError


def _fit_seeds(z, p, p0, kg, hw, valid, max_shift):
    """Fit amplitudes and bounded subpixel positions, then return the residual."""
    raise NotImplementedError


def _residual_fixed(z, p, kg, hw):
    """Fit amplitudes at fixed positions and return the residual."""
    raise NotImplementedError


def _ridge_ls(a, z):
    """Solve the ridge-regularized sparse normal equations."""
    raise NotImplementedError


def _design(p, kg, hw, height, width, valid, deriv):
    """Build the sampled sparse source design and its column-major pixel list."""
    raise NotImplementedError


def _nan_to_zero(x):
    """Replace NaNs by zero in interpolated source samples."""
    raise NotImplementedError


def _peak_near(f, p):
    """Return the largest filtered value within a clipped 3 x 3 neighbourhood."""
    raise NotImplementedError
