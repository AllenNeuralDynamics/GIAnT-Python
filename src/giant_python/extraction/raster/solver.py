"""SiLo's subproblem solver: sources' footprints, activity and baseline.

Port of ``extractSources`` in GIAnT-MATLAB's ``extractTrial.m`` (main
5a0673b): starting footprints and baseline, then ``nmf_iter`` rounds of
the activity fit, the baseline fit and the footprint fit, the debias
refit of the events found, least squares, channel 2 on the same
footprints, and each source's baseline F0.

It differs from MATLAB in two ways:

- How far the iterative fits go. MATLAB's fmincon runs stop at iteration
  caps; here the activity and footprint fits, which are convex, are
  solved to convergence
  (:mod:`~giant_python.extraction.raster.solver_fits`).
  ``SolverOptions.max_iter`` and ``fit_max_iter`` cap them, for
  diagnosing differences.
- The footprint fit's variance term is held at its value at the fit's
  start (``SolverParams.footprint_variance='fixed'``, the default). With
  MATLAB's loss, whose variance follows the model, the converged
  footprints are too spread out; MATLAB's early stop hides that.
  ``footprint_variance='model'`` gives MATLAB's loss.

**The event penalty.** The activity fit keeps an event of a source at a
frame only where the residual, projected through footprint and kernel
with the loss's weights, exceeds the L1 penalty. By default the penalty
is ``SolverParams.lam`` for every source. With ``SolverParams.lam_z``
above 0 it is set per source and subproblem from the noise of that
source's own statistic (:func:`_noise_penalty`): its median plus
``lam_z`` normal-equivalent SDs, the SD read below the median, where
activity never reaches (``lam_level='measured'``), or predicted from the
F0 network's noise law (``lam_level='law'``, for subproblems with
``Subproblem.noise_slope``). Use it with ``activity_variance='fixed'``,
which holds the variance of the activity fits as the debias refit and the
footprint fit do; with the variance following the model the statistic
carries the squared residual, and its noise cannot be read from below the
median. The debias refit keeps the share ``phi`` of the same penalty.
Channel 2 keeps ``lam``.

**The baseline** of the activity channel (``SolverParams.baseline_mode``;
the variants of the SILo port's baseline test, WP6). ``b_ext`` is
``Subproblem.baseline``, an external baseline (the F0 network's, mapped
to the data by :mod:`~giant_python.extraction.raster.baseline_map`),
bounded below by ``min_baseline``. The baseline enters every fit: the
starting activity (least squares of the data minus the baseline), the
first activity fit, the noise estimate that thresholds the activity for
the baseline step and the footprint fit, then (after the baseline step)
the footprint fit, the second activity fit, the debias refit, least
squares and F0. With ``nmf_iter`` 2 the baseline step runs once, after
the first activity fit.

=================  ====  =========================  =======================
mode               test  baseline of the first fit  baseline step
=================  ====  =========================  =======================
'fit' (default)    R0    ``splitFreq`` of the data  ``fitB``: surround and
                                                    spline per pixel
'fixed'            N0    ``b_ext``                  none: ``b_ext`` held
'gain'             N1    ``b_ext``                  ``g_p b_ext``: one gain
                                                    per pixel
'gain_shared'      N2    ``b_ext``                  ``g_p b_ext c_t``: c
                                                    from the pixels outside
                                                    the footprints
'fit_from'         N3    ``b_ext``                  ``b_ext`` plus ``fitB``
                                                    of the correction
=================  ====  =========================  =======================

In 'gain' and 'gain_shared' each pixel's gain is fitted as ``fitB`` fits
its predictors, jointly with the pixel's sources' contributions (see
:func:`~giant_python.extraction.raster.solver_baseline.fit_network_gain`).
'fit_from' runs ``fitB`` on the data minus ``b_ext`` (surround predictors
from its high-pass, the spline, the sources' contributions) and adds
``b_ext`` back; its weights come from the baseline of the first fit,
``b_ext``. Channel 2 keeps MATLAB's treatment in every mode (its
``splitFreq`` baseline, held).

Subproblems with the same number of frames are fitted together, padded to
a common size, on the CPU or a GPU.
"""

from __future__ import annotations

import functools
import re
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .localization import matlab_prctile
from .solver_baseline import (
    activity_noise,
    compute_floor,
    fit_baseline,
    fit_network_gain,
    initial_baseline,
    source_core_f0,
    source_f0,
    surround_operators,
)
from .solver_fits import (
    ActivityProblem,
    TimeKernel,
    fit_activity,
    fit_footprints,
)
from .solver_setup import (
    LAM_Z_MAX,
    SolverParams,
    Subproblem,
    conv_operator,
    initial_footprints,
    usable_noise_slope,
)

# events below this are dropped before the debias refit (MATLAB: 1e-1)
_EVENT_FLOOR = 0.1
# the fits that SolverOptions.fit_max_iter can name
_FIT_NAME = re.compile(
    r"(activity|footprints)[1-9]\d*|(activity|debias)_ch2|debias"
)


@dataclass(frozen=True)
class SolverOptions:
    """How the iterative fits are run.

    Attributes
    ----------
    device : str
        Torch device of the fits ('cpu', 'cuda', ...).
    dtype : {'float64', 'float32'}
        Precision of the fits. float64 for parity tests; float32 is
        faster on a GPU, with the loss rounded at about 1e-7.
    max_iter : int
        Cap on the Newton iterations of each fit. The fits converge in
        about ten; a small cap imitates MATLAB's unconverged fits.
    fit_max_iter : dict
        Caps for single fits, by name: 'activity1', 'footprints1',
        'activity2', ... (one per outer iteration), 'debias',
        'activity_ch2', 'debias_ch2'. A cap of 0 leaves a fit at its
        start. These are Newton iterations, each far stronger than one of
        MATLAB's fmincon iterations, so MATLAB's caps (10 per outer
        iteration, 15 for channel 2) do not carry over.
    ftol : float or None
        Convergence tolerance of the fits (see
        :func:`~giant_python.extraction.raster.solver_fits.projected_newton`).
    cg_iter : int
        Cap on the conjugate-gradient iterations of a Newton step.
    batch_bytes : float or None
        Subproblems are fitted together while their padded data (one
        pixels x frames array and the four dense pixels x pixels arrays
        of the footprint filter, per member) stay below this size; the
        fits hold about 15 times as much. None: one at a time on the
        CPU, where batches
        are slower (every member is evaluated until the last one
        converges), and 2e8 on a GPU.
    keep_baseline : bool
        Return each subproblem's baseline (pixels x frames per channel).
    """

    device: str = "cpu"
    dtype: str = "float64"
    max_iter: int = 100
    fit_max_iter: dict = field(default_factory=dict)
    ftol: float | None = None
    cg_iter: int = 100
    batch_bytes: float | None = None
    keep_baseline: bool = False

    def __post_init__(self) -> None:
        """Reject options the fits cannot run with."""
        if self.dtype not in ("float64", "float32"):
            raise ValueError(
                f"dtype must be 'float64' or 'float32', not {self.dtype!r}"
            )
        if self.max_iter < 0 or self.cg_iter < 1:
            raise ValueError("max_iter must be >= 0 and cg_iter >= 1")
        if self.ftol is not None and not self.ftol >= 0:
            raise ValueError("ftol must not be negative")
        if self.batch_bytes is not None and not self.batch_bytes >= 0:
            raise ValueError("batch_bytes must not be negative")
        for name, cap in self.fit_max_iter.items():
            if not _FIT_NAME.fullmatch(name):
                raise ValueError(
                    f"fit_max_iter names no fit of the solver: {name!r}"
                )
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
                raise ValueError(
                    f"the cap of {name} must be a whole number >= 0"
                )

    def fit_options(self, name: str) -> dict:
        """Keyword arguments of the fit called ``name``."""
        return dict(
            max_iter=self.fit_max_iter.get(name, self.max_iter),
            ftol=self.ftol,
            cg_iter=self.cg_iter,
        )


@dataclass
class SubproblemResult:
    """Outputs of one subproblem, in the solver's normalized units.

    Attributes
    ----------
    footprints : ndarray of shape (pixels, sources)
        H; each footprint sums to 1.
    events : ndarray of shape (channels, sources, frames)
        S; the denoised activity is its convolution with the kernel.
    ls : ndarray of shape (channels, sources, frames)
        Least-squares activity.
    f0 : ndarray of shape (channels, sources, frames)
        Footprint-weighted baseline of each source.
    snr : ndarray of shape (sources,)
    baseline : ndarray of shape (channels, pixels, frames) or None
    info : dict
        Per fit: iterations, loss, convergence and seconds.
    f0_image : ndarray of shape (channels, pixels) or None
        Each pixel's final baseline averaged over the subproblem's
        ``f0_frames`` (None without them).
    f0_core : ndarray of shape (channels, sources, frames) or None
        Baseline of each source's core (the 3 x 3 pixels around its
        footprint's peak pixel) in footprint units
        (:func:`~giant_python.extraction.raster.solver_baseline.source_core_f0`):
        dF over it is the core's dF/F, which does not depend on the
        footprint's support. None in results written before it existed.
    """

    footprints: np.ndarray
    events: np.ndarray
    ls: np.ndarray
    f0: np.ndarray
    snr: np.ndarray
    baseline: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    f0_image: np.ndarray | None = None
    f0_core: np.ndarray | None = None


def estimate_photon_scale(
    y: np.ndarray,
    finv: np.ndarray,
    q_spatial: np.ndarray | None = None,
    *,
    kernel_scale: float = 1.0,
    deattenuate: bool = False,
) -> float:
    """``extractTrial``'s photon scale for recordings without one.

    From the freshness-weighted variance and mean of each pixel of the
    activity channel (pixels x frames): the 10th percentile, over pixels
    of middling brightness, of the variance above that of dim pixels per
    unit of mean. When ``deattenuate`` is True (or ``q_spatial`` is given),
    divides each observed pixel's squared fluctuations by
    ``(finv / kernel_scale) * q_spatial`` so both subpixel bilinear
    attenuation ``Q_r Q_c`` and exponential temporal-kernel calibration
    ``kappa_dt = sum(w) / sum(w^2)`` are removed.
    """
    y = np.asarray(y, dtype=np.float64)
    finv_a = np.asarray(finv, dtype=np.float64)
    fin_ok = np.isfinite(y) & np.isfinite(finv_a) & (finv_a > 0)
    w = np.where(fin_ok, 1.0 / np.where(fin_ok, finv_a, 1.0), 0.0)
    y0 = np.where(fin_ok, y, 0.0)
    wsum = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(wsum > 0, (w * y0).sum(1) / wsum, np.nan)
    sq = np.where(fin_ok, (y0 - mean[:, None]) ** 2, 0.0)
    if deattenuate or q_spatial is not None:
        q = (
            np.ones(y.shape[0], dtype=np.float64)
            if q_spatial is None
            else np.maximum(np.asarray(q_spatial, dtype=np.float64), 1e-6)
        )
        # Exclude filled frames (finv ~ 1000x median) and non-finite voxels
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref_f = np.nanpercentile(
                np.where(fin_ok, finv_a, np.nan), 25, axis=1, keepdims=True
            )
        obs = fin_ok & (finv_a <= 50.0 * ref_f)
        w_obs = np.where(obs, w, 0.0)
        eff_mult = np.where(
            obs, (finv_a / float(kernel_scale)) * q[:, None], 1.0
        )
        den_sum = w_obs.sum(1)
        var = np.where(
            den_sum > 0,
            np.where(obs, w_obs * sq / eff_mult, 0.0).sum(1)
            / np.maximum(den_sum, 1e-12),
            np.nan,
        )
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            var = (w * sq).sum(1) / wsum
    vb = matlab_prctile(var, 5)
    bright = (mean > matlab_prctile(mean, 40)) & (
        mean < matlab_prctile(mean, 90)
    )
    return matlab_prctile((var[bright] - vb) / mean[bright], 10)


def _check_data(sub: Subproblem, mode: str = "fit") -> None:
    """Reject data the fits cannot weigh.

    The trial loader fills missing samples and gives them a large variance
    multiplier, as MATLAB's does; a NaN that reaches the solver would
    spread through the loss even at zero weight.
    """
    if sub.n_sources == 0:
        raise ValueError("a subproblem has no source")
    if not np.isfinite(sub.y).all():
        raise ValueError(
            "a subproblem's data hold NaN or infinite samples; fill missing "
            "samples and give them a large variance multiplier"
        )
    if not (np.isfinite(sub.finv).all() and (sub.finv > 0).all()):
        raise ValueError(
            "a subproblem's variance multiplier must be positive and finite"
        )
    if mode != "fit" and sub.baseline is None:
        raise ValueError(
            f"baseline_mode {mode!r} needs each subproblem's baseline "
            "(Subproblem.baseline)"
        )


def _lstsq(h: np.ndarray, r: np.ndarray) -> np.ndarray:
    """MATLAB ``h \\ r`` for a tall full-rank h."""
    return np.linalg.lstsq(h, r, rcond=None)[0]


class _Batch:
    """Subproblems padded to a common size, as torch tensors."""

    def __init__(self, subs, params: SolverParams, opt: SolverOptions):
        """Sizes, the sources' mask and the weights 1 / F."""
        self.subs, self.params, self.opt = subs, params, opt
        self.n = len(subs)
        self.dev = torch.device(opt.device)
        self.dt = getattr(torch, opt.dtype)
        self.n_px = [s.n_pixels for s in subs]
        self.n_src = [s.n_sources for s in subs]
        self.p_max, self.s_max = max(self.n_px), max(self.n_src)
        self.n_t = subs[0].n_frames
        self.src_ok = torch.zeros(
            (self.n, self.s_max, 1), dtype=torch.bool, device=self.dev
        )
        for i, n in enumerate(self.n_src):
            self.src_ok[i, :n] = True
        self.w = self.pixels_frames(
            [1.0 / np.asarray(s.finv, np.float64) for s in subs], 0.0
        )

    def tensor(self, a: np.ndarray) -> torch.Tensor:
        """An array on the fits' device, in their precision."""
        return torch.as_tensor(a, dtype=self.dt, device=self.dev)

    def pixels_frames(self, arrays, fill: float) -> torch.Tensor:
        """(batch, pixels, frames) from per-member pixels x frames."""
        out = torch.full(
            (self.n, self.p_max, self.n_t),
            fill,
            dtype=self.dt,
            device=self.dev,
        )
        for i, a in enumerate(arrays):
            out[i, : a.shape[0]] = self.tensor(a)
        return out

    def pixels_sources(self, arrays, dtype=None) -> torch.Tensor:
        """(batch, pixels, sources) from per-member pixels x sources."""
        out = torch.zeros(
            (self.n, self.p_max, self.s_max),
            dtype=dtype or self.dt,
            device=self.dev,
        )
        for i, a in enumerate(arrays):
            out[i, : a.shape[0], : a.shape[1]] = torch.as_tensor(
                a, dtype=out.dtype, device=self.dev
            )
        return out

    def sources_frames(self, arrays) -> torch.Tensor:
        """(batch, sources, frames) from per-member sources x frames."""
        out = torch.zeros(
            (self.n, self.s_max, self.n_t), dtype=self.dt, device=self.dev
        )
        for i, a in enumerate(arrays):
            out[i, : a.shape[0]] = self.tensor(a)
        return out

    def member(self, t: torch.Tensor, i: int, rows: int, cols=None):
        """Member i of a padded tensor, unpadded, as float64 numpy."""
        a = t[i, :rows] if cols is None else t[i, :rows, :cols]
        return a.detach().to("cpu", torch.float64).numpy()


def _note(info, name, fit, seconds):
    """Record how a fit ended, per member."""
    for i, d in enumerate(info):
        d[name] = dict(
            iterations=int(fit.iterations[i]),
            loss=float(fit.loss[i]),
            optimality=float(fit.optimality[i]),
            converged=bool(fit.converged[i]),
            seconds=seconds / len(info),
        )


def _debias(bt, z, h, b, k, s, info, name, lam=None):
    """The debias refit: the events found, refitted without their L1.

    With ``SolverParams.phi`` above 0 the refit keeps that share of the
    penalty of the fit that found the events: ``lam``, a float or one
    value per source (``SolverParams.lam`` when not given).
    """
    p = bt.params
    # without a share kept, the scalar 0 as before
    kept = (p.lam if lam is None else lam) * p.phi if p.phi > 0 else 0.0
    free = s >= _EVENT_FLOOR
    s = torch.where(free, s, torch.zeros_like(s))
    if not bool(free.any()):
        return s
    s0 = None
    if p.debias_variance == "fixed":
        s0 = h @ TimeKernel(k).conv(s) + b + 1
    t0 = time.perf_counter()
    s, fit = fit_activity(
        z,
        h,
        b,
        k,
        bt.w,
        kept,
        s,
        s0=s0,
        free=free,
        **bt.opt.fit_options(name),
    )
    _note(info, name, fit, time.perf_counter() - t0)
    return s


def _baseline_step(b, b_ext, data, sel, p, operators, info):
    """The baseline after an activity fit, by ``p.baseline_mode``.

    ``data`` is ``(y, x_thr, h, finv)`` of one subproblem; ``b`` the
    current baseline, ``b_ext`` the external one (None in 'fit').
    """
    y, xt, h, finv = data
    mode = p.baseline_mode
    if mode == "fixed":
        return b
    if mode in ("fit", "fit_from"):
        offset = b_ext if mode == "fit_from" else None
        return fit_baseline(
            b, y, xt, h, finv, sel, p, operators, False, offset
        )
    shared = mode == "gain_shared"
    b, step = fit_network_gain(b, b_ext, y, xt, h, finv, p, shared, sel)
    info["baseline_step"] = step
    return b


_GAMMA_FACTORS: dict = {}
"""Tables of :func:`_gamma_factor`, one per ``lam_z``."""

_NORMAL_M3 = 2.0 * np.sqrt(2.0 / np.pi)
"""Third absolute moment of a standard normal variable: the lower third
moment, over the lower SD cubed, of a statistic without skew."""


def _gamma_factor(m3: np.ndarray, lam_z: float) -> np.ndarray:
    """Threshold above the median, in lower SDs, from the lower skew.

    For a shifted gamma distribution with the given third moment below
    its median (over its SD below the median, cubed): the quantile at
    the upper tail probability of ``lam_z`` normal SDs, minus the median,
    over the SD below the median. A statistic without skew (``m3`` at or
    above the normal value, 1.596) gives ``lam_z``; one skewed to the
    right (smaller ``m3``) gives more.

    Parameters
    ----------
    m3 : ndarray
    lam_z : float

    Returns
    -------
    ndarray of the shape of ``m3``

    Raises
    ------
    ValueError
        If the tail probability of ``lam_z`` normal SDs is not
        representable (``lam_z`` above ``solver_setup.LAM_Z_MAX``).
    """
    if lam_z not in _GAMMA_FACTORS:
        from scipy import stats

        p_lo = (np.arange(4000) + 0.5) / 8000.0
        # the upper tail itself: one minus it rounds to 1 from 8.3 SDs
        # on, where the quantile is infinite
        tail = stats.norm.sf(lam_z)
        rows = []
        for shape in np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200)):
            g = stats.gamma(shape)
            m = g.ppf(0.5)
            lo = m - g.ppf(p_lo)
            sd = np.sqrt(np.mean(lo**2))
            rows.append((np.mean(lo**3) / sd**3, (g.isf(tail) - m) / sd))
        # the family ends at the normal distribution
        rows.append((_NORMAL_M3, float(lam_z)))
        tab = np.array(rows)
        if not (tail > 0 and np.isfinite(tab).all()):
            raise ValueError(
                f"lam_z = {lam_z!r} has no gamma threshold: the tail "
                "probability of that many normal SDs is not representable "
                f"(lam_z may be at most {LAM_Z_MAX:g})"
            )
        _GAMMA_FACTORS[lam_z] = tab
    tab = _GAMMA_FACTORS[lam_z]
    return np.interp(np.asarray(m3, np.float64), tab[:, 0], tab[:, 1])


@functools.lru_cache(maxsize=1)
def _gamma_skew_table() -> np.ndarray:
    """The table of :func:`_gamma_skew`: per gamma shape, the lower third
    moment over the lower SD cubed, and the whole variance over the
    variance below the median; it ends at the normal distribution."""
    from scipy import stats

    p_lo = (np.arange(4000) + 0.5) / 8000.0
    rows = []
    for shape in np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200)):
        g = stats.gamma(shape)
        lo = g.ppf(0.5) - g.ppf(p_lo)
        v_lo = np.mean(lo**2)
        # the variance of a gamma variable of unit scale is its shape
        rows.append((np.mean(lo**3) / v_lo**1.5, shape / v_lo))
    rows.append((_NORMAL_M3, 1.0))
    return np.array(rows)


def _gamma_skew(m3: np.ndarray) -> np.ndarray:
    """Whole variance over the variance below the median, from the skew.

    For the gamma distribution with the given third moment below its
    median (over its SD below the median, cubed), as :func:`_gamma_factor`
    reads it: its variance over the mean square of its values below the
    median, about the median. 1 for a statistic without skew (``m3`` at
    or above the normal value); more for one skewed to the right.

    Parameters
    ----------
    m3 : ndarray

    Returns
    -------
    ndarray of the shape of ``m3``
    """
    tab = _gamma_skew_table()
    return np.interp(np.asarray(m3, np.float64), tab[:, 0], tab[:, 1])


def _law_penalty(bt, problem, h, s0, below, med, factor, m3, measured):
    """The penalty with the statistic's SD from the network's noise law.

    The network's variance is proportional to the signal, ``a T finv``
    with ``a`` the slope of its noise law in the trial
    (``Subproblem.noise_slope``) and ``T`` the prediction in units of
    ``photon_scale``. For independent samples of that variance the
    statistic ``u`` of a source has the variance ``a X1`` with

        X1 = 4 kernel_sq.conv_adj((h h)^T (w (s0 - 1) / s0^2)),

    ``s0`` the fit's fixed variance term (``s0 - 1`` its prediction:
    the baseline in the first fit, the previous fit's model afterwards).
    Neighbouring pixels and frames are correlated, so the variance is
    ``SolverParams.law_correlation`` times that. ``X1`` is averaged over
    the source's frames below the median of ``u`` (those the measured
    SD is read in), and the variance turned into one below the median
    by the gamma distribution of the statistic's lower skew
    (:func:`_gamma_skew`; 1 with ``lam_shape='normal'``):

        SD_law^2 = law_correlation * a * mean(X1 below) / skew

    and the penalty is ``med + factor * SD_law``, median and factor as
    measured.

    Parameters
    ----------
    bt : _Batch
    problem : ActivityProblem
        The fit at zero activity, with ``s0``.
    h : Tensor of shape (batch, pixels, sources)
    s0 : Tensor of shape (batch, pixels, frames)
    below : Tensor of bool, shape (batch, sources, frames)
        Each source's frames with data below its median.
    med, factor : Tensor of shape (batch, sources, 1)
        The statistic's median and the threshold in SDs.
    m3 : Tensor of shape (batch, sources, 1) or None
        The lower skew (None with ``lam_shape='normal'``).
    measured : Tensor of shape (batch, sources, 1)
        The penalty with the measured SD, kept for the members without a
        usable slope.

    Returns
    -------
    Tensor of shape (batch, sources, 1)
    """
    p = bt.params
    if s0 is None:
        raise ValueError(
            "lam_level='law' needs the fit's fixed variance term "
            "(activity_variance='fixed')"
        )
    slopes = [
        usable_noise_slope(getattr(sb, "noise_slope", None)) for sb in bt.subs
    ]
    if all(a is None for a in slopes):
        return measured
    # the level of the variance, law_correlation times the slope (nan for
    # the members without a slope)
    level = torch.tensor(
        [[[np.nan if a is None else p.law_correlation * a]] for a in slopes],
        dtype=bt.dt,
        device=bt.dev,
    )
    skew = torch.ones_like(med)
    if m3 is not None:
        skew = torch.as_tensor(
            _gamma_skew(m3.cpu().numpy()), dtype=med.dtype, device=med.device
        )
    x1 = 4.0 * problem.kernel_sq.conv_adj(
        (h * h).transpose(1, 2) @ (bt.w * (s0 - 1) / (s0 * s0))
    ).clamp_min(0)
    n_below = below.sum(-1, keepdim=True).clamp_min(1)
    x1_below = torch.where(below, x1, torch.zeros_like(x1))
    x1_mean = x1_below.sum(-1, keepdim=True) / n_below
    law = med + factor * torch.sqrt(level * x1_mean / skew)
    return torch.where(torch.isfinite(level), law, measured)


def _noise_penalty(bt, z, h, b, k, s0=None) -> torch.Tensor:
    """The event penalty of each source, from the noise of its statistic.

    The activity fit keeps an event of source ``i`` at frame ``t`` only
    where ``u_i(t)``, minus the gradient of the data term at ``S = 0``,
    exceeds the penalty: the residual projected through footprint and
    kernel with the loss's weights. Activity only raises ``u``, so its
    noise is read below its median: the median, the SD of the values
    below it and their third moment, over the source's frames with data.
    The penalty is the median plus ``SolverParams.lam_z`` SDs
    (``lam_shape='normal'``), or plus the factor of a gamma distribution
    with the same lower moments at the tail probability of ``lam_z``
    normal SDs (``'gamma'``, :func:`_gamma_factor`), which allows for the
    skew of photon counts.

    The SD is the one measured below the median
    (``SolverParams.lam_level='measured'``), which takes in some of the
    source's own activity, or, with ``lam_level='law'``, the one that the
    F0 network's noise law predicts (:func:`_law_penalty`) for each
    member with a finite positive ``Subproblem.noise_slope``; members
    without one keep the measured SD.

    A source's frames with data are those in which the weight that
    reaches its statistic, summed over footprint and kernel as the
    statistic's variance sums it (both squared), is above half that of
    a frame with data: its 90th percentile over the frames, so that a
    source missing in most of the trial is still read where it has data.
    Filled samples (discarded frames, pixels that motion took out of the
    field) have next to no weight, so a statistic made of them has next
    to no noise; counted in, it would pull median and SD down. (A source
    with data in less than a tenth of the frames is not told apart.)

    Parameters
    ----------
    bt : _Batch
    z, b : Tensor of shape (batch, pixels, frames)
        Data and baseline.
    h : Tensor of shape (batch, pixels, sources)
    k : Tensor
        Temporal kernel.
    s0 : Tensor of shape (batch, pixels, frames), optional
        Fixed variance term of the fit (``activity_variance='fixed'``;
        needed with ``lam_level='law'``).

    Returns
    -------
    Tensor of shape (batch, sources, 1)
        ``SolverParams.lam`` for padded sources and for sources whose
        statistic gives no positive, finite penalty.
    """
    p = bt.params
    zero = torch.zeros((bt.n, bt.s_max, bt.n_t), dtype=bt.dt, device=bt.dev)
    problem = ActivityProblem(z, h, b, k, bt.w, 0.0, s0)
    _, grad = problem.value_grad(zero)
    u = -grad
    # each source's frames with data, from its own pixels and the frames
    # its kernel reaches: filled samples have next to no weight. A frame
    # with data has the weight of the 90th percentile (the source may be
    # missing in most of the trial)
    cover = problem.kernel_sq.conv_adj((h * h).transpose(1, 2) @ bt.w)
    full = cover.kthvalue(max(1, round(0.9 * bt.n_t)), dim=-1, keepdim=True)
    keep = cover > 0.5 * full.values
    un = torch.where(keep, u, torch.full_like(u, float("nan")))
    med = un.nanmedian(dim=-1, keepdim=True).values
    below = (un < med) & keep
    dev = torch.where(below, un - med, torch.zeros_like(un))
    n_below = below.sum(-1, keepdim=True).clamp_min(1)
    sd = torch.sqrt((dev * dev).sum(-1, keepdim=True) / n_below)
    factor = torch.full_like(med, p.lam_z)
    m3 = None
    if p.lam_shape == "gamma":
        m3 = -(dev * dev * dev).sum(-1, keepdim=True) / n_below
        m3 = m3 / sd.clamp_min(1e-300) ** 3
        factor = torch.as_tensor(
            _gamma_factor(m3.cpu().numpy(), p.lam_z),
            dtype=med.dtype,
            device=med.device,
        )
    lam = med + factor * sd
    if p.lam_level == "law":
        lam = _law_penalty(bt, problem, h, s0, below, med, factor, m3, lam)
    ok = bt.src_ok & torch.isfinite(lam) & (lam > 0)
    return torch.where(ok, lam, torch.full_like(lam, p.lam))


def _solve_batch(subs, params: SolverParams, opt: SolverOptions):  # noqa: C901
    """``extractSources`` for subproblems with equal frames and channels."""
    n_ch = subs[0].y.shape[0]
    if n_ch not in (1, 2):
        raise ValueError(
            "the solver fits the activity channel and at most one more; "
            f"a subproblem has {n_ch} channels"
        )
    p = params
    mode = p.baseline_mode
    for sb in subs:
        _check_data(sb, mode)
    bt = _Batch(subs, params, opt)
    info = [dict() for _ in subs]
    y1 = [np.asarray(s.y[0], np.float64) for s in subs]
    finv = [np.asarray(s.finv, np.float64) for s in subs]
    k = bt.tensor(p.k)
    kern = TimeKernel(k)

    # starting values
    t0 = time.perf_counter()
    init = [
        initial_footprints(s.sel, s.sources_rc, p.sigma_px, p.valid_kernel)
        for s in subs
    ]
    b_ext = None
    if mode == "fit":
        b_np = [initial_baseline(y, p) for y in y1]
    else:
        b_ext = [
            np.fmax(p.min_baseline, np.asarray(s.baseline, np.float64))
            for s in subs
        ]
        b_np = [b.copy() for b in b_ext]
    k_peak = p.k[p.k.size // 2]
    s_np = []
    for (_, h0, _), y, b0 in zip(init, y1, b_np):
        ls = _lstsq(h0, y - b0)
        prev = np.concatenate([np.zeros((ls.shape[0], 1)), ls[:, :-1]], 1)
        s_np.append(np.fmax(0, ls - prev) / k_peak)
    z = bt.pixels_frames(y1, 0.0)
    b = bt.pixels_frames(b_np, 1.0)
    hs = bt.pixels_sources([i[0] for i in init])
    h = bt.pixels_sources([i[1] for i in init])
    valid = bt.pixels_sources([i[2] for i in init], dtype=torch.bool)
    s = bt.sources_frames(s_np)
    g_np = [conv_operator(sb.sel, p.hfilter) for sb in subs]
    g = torch.zeros((bt.n, bt.p_max, bt.p_max), dtype=bt.dt, device=bt.dev)
    for i, gi in enumerate(g_np):
        g[i, : gi.shape[0], : gi.shape[0]] = bt.tensor(gi.toarray())
    operators = [
        surround_operators(sb.sel, p) if mode in ("fit", "fit_from") else None
        for sb in subs
    ]
    for d in info:
        d["init_seconds"] = (time.perf_counter() - t0) / bt.n

    snr = [None] * bt.n
    for outer in range(1, p.nmf_iter + 1):
        t0 = time.perf_counter()
        free = bt.src_ok.expand_as(s)
        name = f"activity{outer}"
        opts = opt.fit_options(name)
        s0a = None
        if p.activity_variance == "fixed":
            # the variance held at the baseline (first fit) or at the
            # previous fit's model, so the loss is quadratic in T
            s0a = b + 1 if outer == 1 else h @ kern.conv(s) + b + 1
        lam = p.lam
        if p.lam_z > 0:
            lam = _noise_penalty(bt, z, h, b, k, s0a)
        s, fit = fit_activity(
            z, h, b, k, bt.w, lam, s, s0=s0a, free=free, **opts
        )
        _note(info, name, fit, time.perf_counter() - t0)
        x = kern.conv(s)
        if outer == p.nmf_iter:
            break
        t0 = time.perf_counter()
        x_thr = []
        for i in range(bt.n):
            npx, nsrc = bt.n_px[i], bt.n_src[i]
            xi = bt.member(x, i, nsrc)
            hi = bt.member(h, i, npx, nsrc)
            _, noise, _ = activity_noise(
                y1[i], finv[i], b_np[i], hi, xi, p.tau_frames, p.snr_mode
            )
            floor = compute_floor(xi, p.denoise_window, p.baseline_window)
            xt = np.fmax(0, xi - floor - noise[:, None])
            b_np[i] = _baseline_step(
                b_np[i],
                None if b_ext is None else b_ext[i],
                (y1[i], xt, hi, finv[i]),
                subs[i].sel,
                p,
                operators[i],
                info[i],
            )
            x_thr.append(xt)
        b = bt.pixels_frames(b_np, 1.0)
        for d in info:
            d[f"baseline{outer}_seconds"] = (time.perf_counter() - t0) / bt.n
        t0 = time.perf_counter()
        name = f"footprints{outer}"
        opts = opt.fit_options(name)
        x_t = bt.sources_frames(x_thr)
        s0 = None
        if p.footprint_variance == "fixed":
            # the model at the fit's start: the starting Hs through the filter
            s0 = (g @ hs) @ x_t + b + 1
        hs, fit = fit_footprints(z, x_t, b, g, bt.w, hs, valid, s0=s0, **opts)
        _note(info, name, fit, time.perf_counter() - t0)
        h = g @ hs
        norm = h.sum(1, keepdim=True)
        norm = torch.where(norm > 0, norm, torch.ones_like(norm))
        h, hs = h / norm, hs / norm
        s = s * norm.transpose(1, 2)

    # the share phi of the last activity fit's penalty (per source with
    # lam_z)
    s = _debias(bt, z, h, b, k, s, info, "debias", lam)
    x = kern.conv(s)

    results = []
    y2 = b2_np = ls2 = None
    if n_ch > 1:
        y2 = [np.asarray(sb.y[1], np.float64) for sb in subs]
        b2_np = [initial_baseline(y, p) for y in y2]
    h_np = [bt.member(h, i, bt.n_px[i], bt.n_src[i]) for i in range(bt.n)]
    ls1 = []
    for i in range(bt.n):
        xi = bt.member(x, i, bt.n_src[i])
        _, _, snr[i] = activity_noise(
            y1[i], finv[i], b_np[i], h_np[i], xi, p.tau_frames, p.snr_mode
        )
        snr[i] = np.real(snr[i])
        ls1.append(_lstsq(h_np[i], y1[i] - b_np[i]))

    s2 = None
    if n_ch > 1:
        # channel 2 on the same footprints, from its own starting baseline
        k2 = bt.tensor(p.k2)
        ls2 = [_lstsq(hh, y - bb) for hh, y, bb in zip(h_np, y2, b2_np)]
        z2 = bt.pixels_frames(y2, 0.0)
        b2 = bt.pixels_frames(b2_np, 1.0)
        start = bt.sources_frames(ls2)
        t0 = time.perf_counter()
        free2 = bt.src_ok.expand_as(start)
        opts = opt.fit_options("activity_ch2")
        s2, fit = fit_activity(
            z2, h, b2, k2, bt.w, p.lam, start, free=free2, **opts
        )
        _note(info, "activity_ch2", fit, time.perf_counter() - t0)
        s2 = _debias(bt, z2, h, b2, k2, s2, info, "debias_ch2")

    for i in range(bt.n):
        nsrc = bt.n_src[i]
        ev = [bt.member(s, i, nsrc)]
        ls = [ls1[i]]
        base = [b_np[i]]
        if n_ch > 1:
            ev.append(bt.member(s2, i, nsrc))
            ls.append(ls2[i])
            base.append(b2_np[i])
        results.append(
            SubproblemResult(
                footprints=h_np[i],
                events=np.stack(ev),
                ls=np.stack(ls),
                f0=np.stack([source_f0(h_np[i], bb) for bb in base]),
                snr=snr[i],
                baseline=np.stack(base) if opt.keep_baseline else None,
                info=info[i],
                f0_image=_f0_image(base, subs[i].f0_frames),
                f0_core=np.stack(
                    [
                        source_core_f0(h_np[i], bb, *subs[i].coords)
                        for bb in base
                    ]
                ),
            )
        )
    return results


def _f0_image(base: list, frames) -> np.ndarray | None:
    """Each channel's final baseline (pixels x frames) averaged over
    ``frames`` (channels x pixels); None without frames."""
    if frames is None:
        return None
    frames = np.asarray(frames, dtype=bool).ravel()
    n_t = np.asarray(base[0]).shape[1]
    if frames.size != n_t:
        raise ValueError(
            f"f0_frames has {frames.size} frames; the subproblem has {n_t}"
        )
    if not frames.any():
        return np.full((len(base), np.asarray(base[0]).shape[0]), np.nan)
    return np.stack(
        [np.asarray(b, dtype=np.float64)[:, frames].mean(axis=1) for b in base]
    )


def solve_subproblems(
    subs: list[Subproblem],
    params: SolverParams,
    options: SolverOptions | None = None,
) -> list[SubproblemResult]:
    """Solve subproblems, batching those of equal length.

    Subproblems with the same number of frames and channels are padded to
    a common number of pixels and sources and fitted together, in batches
    of at most ``options.batch_bytes`` of padded data, formed in order of
    size so that little is padded. Results agree with those of single
    solves within the fits' tolerance, not bit for bit.
    """
    opt = options or SolverOptions()
    itemsize = 8 if opt.dtype == "float64" else 4
    limit = opt.batch_bytes
    if limit is None:
        limit = 0.0 if torch.device(opt.device).type == "cpu" else 2e8
    results: list = [None] * len(subs)
    groups: dict = {}
    for i, sb in enumerate(subs):
        groups.setdefault((sb.n_frames, sb.y.shape[0]), []).append(i)
    for idx in groups.values():
        idx = sorted(idx, key=lambda i: (subs[i].n_pixels, subs[i].n_sources))
        start = 0
        while start < len(idx):
            stop = start + 1
            while stop < len(idx):
                # sorted by size: the candidate is the batch's largest
                n_px = subs[idx[stop]].n_pixels
                per_member = n_px * subs[idx[stop]].n_frames + 4 * n_px**2
                if (stop - start + 1) * per_member * itemsize > limit:
                    break
                stop += 1
            chunk = idx[start:stop]
            out = _solve_batch([subs[i] for i in chunk], params, opt)
            for i, r in zip(chunk, out):
                results[i] = r
            start = stop
    return results


def solve_subproblem(
    sub: Subproblem,
    params: SolverParams,
    options: SolverOptions | None = None,
) -> SubproblemResult:
    """Solve one subproblem (MATLAB's ``extractSubproblem``)."""
    return solve_subproblems([sub], params, options)[0]


@dataclass
class TrialResult:
    """A trial's sources, assembled from its subproblems.

    In movie units (the solver's outputs times the photon scale), as
    MATLAB's ``assembleResults`` returns them. NaN where no subproblem
    covers a pixel or source.

    Attributes
    ----------
    footprints : ndarray of float32, shape (pixels, sources)
        Over the trial's selected pixels, in column-major order.
    events, ls, f0 : ndarray of shape (channels, sources, frames)
    snr : ndarray of shape (sources,)
    f0_image : ndarray of shape (channels, pixels) or None
        Each selected pixel's final baseline averaged over the trial's
        kept frames: the mean over the subproblems that hold the pixel
        (NaN where none does); None when the subproblems have no F0
        images.
    f0_core : ndarray of shape (channels, sources, frames) or None
        Each source's core baseline in footprint units
        (:attr:`SubproblemResult.f0_core`); None when a subproblem has
        none (results written before it existed).
    """

    footprints: np.ndarray
    events: np.ndarray
    ls: np.ndarray
    f0: np.ndarray
    snr: np.ndarray
    f0_image: np.ndarray | None = None
    f0_core: np.ndarray | None = None


def _check_placement(index, count: int, size: int, what: str) -> None:
    """Reject indices that would put results in the wrong place."""
    index = np.asarray(index)
    if index.shape != (count,):
        raise ValueError(
            f"a subproblem has {count} {what} and {index.size} indices "
            "for them"
        )
    if index.size and (index.min() < 0 or index.max() >= size):
        raise ValueError(
            f"a subproblem's {what} indices must lie in 0..{size - 1}; "
            f"they span {index.min()}..{index.max()}"
        )
    if np.unique(index).size != index.size:
        raise ValueError(f"a subproblem's {what} indices repeat")


def check_result(
    pixels, sources, shapes: dict, n_pixels: int, n_sources: int, want_ct
) -> None:
    """Reject a subproblem's result that :func:`assemble_results` cannot
    put in place.

    Parameters
    ----------
    pixels, sources : ndarray or None
        The subproblem's placement.
    shapes : dict
        The shapes of the result's ``footprints``, ``events``, ``ls``,
        ``f0`` and ``snr`` (the shapes only, so that a results file can be
        checked without reading its traces), and optionally ``f0_core``
        (missing or None: the result has none).
    n_pixels, n_sources : int
        The trial's pixels and sources.
    want_ct : tuple
        The trial's ``(channels, frames)``.

    Raises
    ------
    ValueError
        As :func:`assemble_results` does.
    """
    if pixels is None or sources is None:
        raise ValueError(
            "a subproblem needs its pixels and sources to be assembled"
        )
    _check_placement(pixels, shapes["footprints"][0], n_pixels, "pixels")
    n_src = shapes["footprints"][1]
    _check_placement(sources, n_src, n_sources, "sources")
    want = (want_ct[0], n_src, want_ct[1])
    for name in ("events", "ls", "f0", "f0_core"):
        if shapes.get(name) is None and name == "f0_core":
            continue
        if shapes[name] != want:
            raise ValueError(
                f"a result's {name} are {shapes[name]}; the "
                f"trial's channels and frames and its sources give {want}"
            )
    if shapes["snr"] != want[1:2]:
        raise ValueError("a result needs one SNR per source")


def check_f0_image(shape: tuple, n_ch: int, n_px: int) -> None:
    """Reject a subproblem's F0 image of ``shape`` that is not its
    channels by its pixels (as :func:`assemble_results` does)."""
    if shape != (n_ch, n_px):
        raise ValueError(
            f"a result's f0_image is {shape}; its channels and "
            f"pixels give {(n_ch, n_px)}"
        )


def check_discard(n_discard: int, n_frames: int) -> None:
    """Reject a discard mask of ``n_discard`` frames for a trial of
    ``n_frames`` (as :func:`process_result` does)."""
    if n_discard != n_frames:
        raise ValueError(
            f"discard has {n_discard} frames; the trial has {n_frames}"
        )


def assemble_results(
    subs: list[Subproblem],
    results: list[SubproblemResult],
    n_pixels: int,
    n_sources: int,
    photon_scale: float,
) -> TrialResult:
    """Put a trial's subproblem results together (``assembleResults``).

    Each subproblem's ``pixels`` and ``sources`` say where its footprints
    and traces go. Footprints and SNR do not depend on the scale; events,
    least squares and F0 go back to movie units. The F0 images of
    subproblems that share a pixel are averaged (in network gain modes
    each has its own gain there); there is a trial F0 image only when
    every subproblem has one, and core baselines (``f0_core``) only when
    every subproblem has them.
    """
    if len(subs) != len(results) or not results:
        raise ValueError(
            f"{len(subs)} subproblems and {len(results)} results: one "
            "result per subproblem is needed, and at least one"
        )
    n_ch, _, n_t = results[0].events.shape
    h = np.full((n_pixels, n_sources), np.nan, dtype=np.float32)
    shape = (n_ch, n_sources, n_t)
    ev, ls, f0 = (np.full(shape, np.nan) for _ in range(3))
    snr = np.full(n_sources, np.nan)
    with_image = all(r.f0_image is not None for r in results)
    with_core = all(r.f0_core is not None for r in results)
    f0_core = np.full(shape, np.nan) if with_core else None
    img_sum = np.zeros((n_ch, n_pixels))
    img_n = np.zeros(n_pixels)
    for sb, r in zip(subs, results):
        shapes = {
            name: getattr(r, name).shape
            for name in ("footprints", "events", "ls", "f0")
        }
        shapes["snr"] = np.shape(r.snr)
        if with_core:
            shapes["f0_core"] = np.shape(r.f0_core)
        check_result(
            sb.pixels, sb.sources, shapes, n_pixels, n_sources, (n_ch, n_t)
        )
        h[np.ix_(sb.pixels, sb.sources)] = r.footprints
        ev[:, sb.sources] = r.events
        ls[:, sb.sources] = r.ls
        f0[:, sb.sources] = r.f0
        if with_core:
            f0_core[:, sb.sources] = r.f0_core
        snr[sb.sources] = r.snr
        if with_image:
            img = np.asarray(r.f0_image, dtype=np.float64)
            check_f0_image(img.shape, n_ch, r.footprints.shape[0])
            img_sum[:, sb.pixels] += img
            img_n[sb.pixels] += 1
    image = None
    if with_image:
        with np.errstate(invalid="ignore", divide="ignore"):
            image = np.where(img_n > 0, img_sum / img_n, np.nan) * photon_scale
    return TrialResult(
        footprints=h,
        events=ev * photon_scale,
        ls=ls * photon_scale,
        f0=f0 * photon_scale,
        snr=snr,
        f0_image=image,
        f0_core=None if f0_core is None else f0_core * photon_scale,
    )


@dataclass
class TrialActivity:
    """A trial's outputs as SILo stores them (MATLAB's ``processResult``).

    Attributes
    ----------
    footprints : ndarray of shape (pixels, sources)
    events, denoised, ls : ndarray of shape (channels, sources, frames)
        NaN at the discarded frames (the events of channel 2 are not, as
        in MATLAB).
    f0 : ndarray of shape (channels, sources, frames)
    snr : ndarray of shape (sources,)
    f0_image : ndarray of shape (channels, pixels) or None
        As :attr:`TrialResult.f0_image`.
    f0_core : ndarray of shape (channels, sources, frames) or None
        As :attr:`TrialResult.f0_core` (not blanked, as ``f0``).
    """

    footprints: np.ndarray
    events: np.ndarray
    denoised: np.ndarray
    ls: np.ndarray
    f0: np.ndarray
    snr: np.ndarray
    f0_image: np.ndarray | None = None
    f0_core: np.ndarray | None = None


def conv_same(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """MATLAB ``convn(x, k, 'same')`` along the last axis (k of odd length)."""
    x = np.asarray(x, dtype=np.float64)
    c, n = len(k) // 2, x.shape[-1]
    rows = x.reshape(-1, n)
    out = np.stack([np.convolve(row, k)[c : c + n] for row in rows])
    return out.reshape(x.shape)


def process_result(
    trial: TrialResult, params: SolverParams, discard: np.ndarray
) -> TrialActivity:
    """A trial's activity traces (``processResult``).

    The denoised activity is the events convolved with the kernel (channel
    2 with its own); events, denoised activity and least squares are NaN
    at the discarded frames. MATLAB blanks the events with
    ``events(:, discard) = nan``, which reaches channel 1 only; channel
    2's events keep their values here too, so that the outputs agree.
    """
    discard = np.asarray(discard, dtype=bool).ravel()
    check_discard(discard.size, trial.events.shape[2])
    denoised = np.empty_like(trial.events)
    denoised[0] = conv_same(trial.events[0], params.k)
    for ch in range(1, trial.events.shape[0]):
        denoised[ch] = conv_same(trial.events[ch], params.k2)
    events, ls = trial.events.copy(), trial.ls.copy()
    events[0][:, discard] = np.nan
    denoised[:, :, discard] = np.nan
    ls[:, :, discard] = np.nan
    return TrialActivity(
        footprints=trial.footprints,
        events=events,
        denoised=denoised,
        ls=ls,
        f0=trial.f0,
        snr=trial.snr,
        f0_image=trial.f0_image,
        f0_core=trial.f0_core,
    )
