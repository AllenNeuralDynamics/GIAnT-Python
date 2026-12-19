Variance factors, spatial pooling, and sub-pixel interpolation
==============================================================

SLAP2 raster recordings form frames from sparse, irregular line scans with an
exponential temporal kernel and resample them onto a motion-corrected pixel
grid. Both steps introduce structured correlations—in time across adjacent
frames and in space across neighbouring pixels—that make **single-voxel
variance** fundamentally different from **ROI-pooled variance**. This page
explains how GIAnT-Python models those quantities across registration,
localization, the F0 network, across-trial patchwise alignment, and NMF source
extraction.

From raw samples to ``freshness`` and ``varFacDS``
--------------------------------------------------

1. **Exponential frame formation** (:class:`~giant_python.registration.frames.FrameFormer`,
   :class:`~giant_python.registration.frames.PixelFormer`):
   At frame line-time :math:`t`, each valid sample :math:`x_s` on scan line
   :math:`l_s` at raw pixel :math:`k` within :math:`|t - l_s| \le R`
   (:math:`R = \max(3\Delta t, P)` in 80 Hz registration; :math:`R - 1` in
   200 Hz extraction) receives weight
   :math:`w_s(t) = \exp(-|t - l_s| / \Delta t)`. Raw pixel :math:`k`'s frame
   value and **freshness** are:

   .. math::

      Y_k(t) = \frac{\sum_{s \in k} w_s(t)\, x_s}{F_{1,k}(t)}, \qquad
      F_{1,k}(t) = \sum_{s \in k} w_s(t), \qquad
      F_{2,k}(t) = \sum_{s \in k} w_s(t)^2.

2. **Freshness-weighted bilinear resampling**
   (:func:`~giant_python.registration.interpolation.interp_frame` at 80 Hz;
   :func:`~giant_python.extraction.raster.trial_data.frames_at` at 200 Hz):
   For a shift with fractional row and column offsets
   :math:`(f_r, f_c) \in [0, 1)^2` and bilinear corner weights
   :math:`c_t(a, b) \in \{(1-f_r)(1-f_c),\, (1-f_r)f_c,\, f_r(1-f_c),\, f_r f_c\}`
   (:math:`\sum_{a,b} c_t(a, b) = 1`), each output pixel :math:`p` is a linear
   combination of raw samples:

   .. math::

      X_t(p) = \frac{\sum_{a,b} c_t(a,b)\, F_{1,k_{ab}}(t)\, Y_{k_{ab}}(t)}{D_t(p)}
             = \sum_s a_{ts}(p)\, x_s, \qquad
      a_{ts}(p) = \frac{c_t(a,b)\, w_s(t)}{D_t(p)},

   where the interpolated freshness is
   :math:`D_t(p) = \sum_{a,b} c_t(a,b)\, F_{1,k_{ab}}(t)` and registration's
   variance factor is :math:`\operatorname{varFacDS}_t(p) = 1 / D_t(p)`.

Single-voxel variance versus ROI-pooled variance
------------------------------------------------

Under compound-Poisson photon noise with brightness-dependent single-slot gain
:math:`g_2(\mu) = \mathbb{E}[A^2]/\mathbb{E}[A]` and consecutive-slot
charge-splitting covariance :math:`c_2(\mu)` (:doc:`reg_stats`), the exact
single-frame variance of :math:`X_t(p)` is:

.. math::

   \operatorname{Var}\!\big(X_t(p)\big) = \mu \Big[
      g_2(\mu) \sum_s a_{ts}(p)^2
      + 2\, c_2(\mu) \sum_{(s,\, s+1)} a_{ts}(p)\, a_{t,s+1}(p)
   \Big].

When the four bilinear corners have similar raw statistics
(:math:`F_{1,k_{ab}} \approx F_1`, :math:`F_{2,k_{ab}} \approx F_2`), the own-sample
geometric sum factors into three pieces:

.. math::

   \sum_s a_{ts}(p)^2
   \;=\; \underbrace{\frac{1}{F_1}}_{\operatorname{varFacDS}}
   \;\times\; \underbrace{\frac{F_2}{F_1}}_{\text{temporal kernel } (< 1)}
   \;\times\; \underbrace{Q(f_r)\, Q(f_c)}_{\text{sub-pixel bilinear } \in [0.25,\, 1.0]},
   \qquad Q(f) = (1 - f)^2 + f^2.

Why ``varFacDS`` omits :math:`Q(f_r) Q(f_c)` (spatial pooling conservation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At half-pixel alignment :math:`(f_r, f_c) = (0.5, 0.5)`, single-pixel variance
drops to :math:`Q(0.5)^2 = 0.25`—four times smaller than at integer alignment
:math:`(0, 0)`—while :math:`\operatorname{varFacDS} = 1 / F_1` is unchanged.
That missing variance did not disappear: bilinear interpolation moved it into
positive nearest-neighbour covariance :math:`f(1 - f)` along each axis. When
summing or fitting across a multi-pixel ROI footprint, own variance and
neighbour covariances telescope back to 1 at every sub-pixel shift:

.. math::

   \underbrace{(1 - f)^2 + f^2}_{\text{own variance } Q(f)}
   \;+\; \underbrace{2\, f(1 - f)}_{\pm 1\text{ neighbour covariances}}
   \;\equiv\; (1 - f + f)^2 \;=\; 1 \qquad \forall\, f \in [0, 1].

In any **diagonal** pixel-summed loss—such as NMF's
:func:`~giant_python.extraction.raster.solver_fits.variance_loss`,
:math:`\sum_{p,t} (Z_{pt} - T_{pt})^2 / [\operatorname{finv}_{pt}(T_{pt} + 1)]`—using
a variance multiplier **without** :math:`Q(f_r) Q(f_c)` acts as the exact
diagonal inflation needed to prevent half-pixel frames (where 4 adjacent pixels
share the same raw noise) from being over-weighted by :math:`4\times`.

Why omitting :math:`Q(f_r) Q(f_c)` also protects source localization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In :func:`~giant_python.extraction.raster.localization.localize_sources`, each
frame is Z-scored per voxel and then smoothed in space by a Gaussian filter of
width :math:`\sigma_{\text{px}} = 1.33\text{ px}` before finding :math:`3\times 3\times 3`
local maxima. Convolving raw pixel noise with bilinear :math:`[1 - f,\, f]` and
then a Gaussian :math:`h` gives post-filter variance proportional to:

.. math::

   \| [1 - f,\, f] * h \|_2^2
   = \|h\|_2^2 \Big[ 1 - 2 f(1 - f)\big(1 - \rho_h(1)\big) \Big],
   \qquad \rho_h(1) = e^{-1 / (4\sigma_{\text{px}}^2)} \approx 0.868.

Even at :math:`(f_r, f_c) = (0.5, 0.5)`, the 2-D post-Gaussian variance dips by
only :math:`1 - 0.934^2 \approx 13\%`. If single-voxel Z-scoring divided each
frame by :math:`\sqrt{Q(f_r) Q(f_c)} = 0.5`, half-pixel motion frames would be
amplified :math:`4\times` in variance (:math:`3.5\times` after the Gaussian
filter), producing bursts of motion-locked false peaks.

Where ``1 / D_t`` introduces bias—and how GIAnT-Python corrects each stage
--------------------------------------------------------------------------

1. **Exponential temporal kernel mismatch and 200 Hz scan-phase beating
   (``variance_mode='kernel'``)**:
   Spatial pooling cancels :math:`Q(f_r) Q(f_c)`, **not** :math:`F_2 / F_1 < 1`.
   Because :math:`w_s(t) = e^{-|t - l_s|/\Delta t} \in (0, 1]`,
   :math:`1 / F_1` equals :math:`F_2 / F_1^2` only for a boxcar kernel. At
   200 Hz extraction, where :math:`\Delta t` spans roughly one scan cycle,
   frames landing on a scan line versus midway between cycles beat in phase so
   that :math:`1 / F_1` and :math:`F_2 / F_1^2` oscillate with different
   amplitudes. Setting ``variance_mode='kernel'`` (the default in
   :class:`~giant_python.models.params.SiloParams`) replaces :math:`1 / D_t(p)`
   with the **pooling-conserved kernel variance multiplier**:

   .. math::

      \operatorname{finv}_t^{\star}(p)
      = \kappa_{\Delta t}\,
        \frac{\sum_{a,b} c_t(a,b)\, F_{2,k_{ab}}(t)}
             {\left(\sum_{a,b} c_t(a,b)\, F_{1,k_{ab}}(t)\right)^2},

   calibrated by the dense-line ratio
   :math:`\kappa_{\Delta t} = \sum_{|u| \le R} e^{-|u|/\Delta t} / \sum_{|u| \le R} e^{-2|u|/\Delta t}`.
   For uniform corners :math:`\sum_{a,b} c_t(a,b) = 1` cancels out (preserving
   exact sub-pixel ROI pooling invariance), while at every scan phase and window
   boundary the temporal weight :math:`F_2 / F_1^2` is exact.

2. **Patchwise alignment and optimistic diagonal SNR (``snr_mode='projected'``)**:
   With ``inter_trial_alignment='patchwise'`` (the default), across-trial
   warped coordinates ``trial_rc`` vary smoothly across non-integer values over
   the field of view. When within-trial motion is small, one dendritic patch
   can sit near :math:`(f_r, f_c) \approx (0, 0)` (:math:`Q_r Q_c \approx 1`)
   throughout a trial while another sits near :math:`(0.5, 0.5)`
   (:math:`Q_r Q_c \approx 0.25`). MATLAB's
   :func:`~giant_python.extraction.raster.solver_baseline.activity_noise`
   (``snr_mode='diagonal'``) measures per-pixel negative residual variance and
   inverts :math:`H^\top \operatorname{diag}(\sigma_p^{-2}) H / \tau` assuming
   independent pixels and independent frames—underestimating trace noise SD and
   inflating ``SNR`` by :math:`\sim 1.5\text{--}2\times` on half-pixel patches.
   ``snr_mode='projected'`` (the default in ``SiloParams``) instead projects
   residuals directly through the WLS trace extractor
   :math:`u_t = (H^\top D^{-1} H)^{-1} H^\top D^{-1} r_t` and measures trace
   noise from the negative side of :math:`u_t` plus short-lag quiet
   autocorrelation, capturing spatial bilinear covariance, slot-pair sharing,
   and 200 Hz temporal overlap on each source's exact patch.

3. **Pooling-deattenuated F0 network ``/sd`` in localization and NMF
   (``localization_sd=True``; ``solver_sd``, off by default)**:
   ``slap2-f0 predict-registered --sd`` predicts single-voxel baseline noise SD
   (which includes :math:`\sqrt{\overline{Q_r Q_c}}` as well as local PMT gain
   :math:`g_2(\mu)`, pair covariance, and dark/readout noise).

   * In **localization**, ``localization_sd=True`` scales ``/sd`` by
     :math:`\sqrt{\operatorname{varFacDS}_t / \overline{\operatorname{varFacDS}}}`
     over retained frames (tracking slot-dropout spikes without dividing by
     :math:`Q_r Q_c`) and decomposes excess/zero-baseline variance into
     correlated Gaussian additive noise plus compound-Poisson shot noise in
     :func:`~giant_python.extraction.raster.null.null_movie`.
   * In **NMF extraction**, ``solver_sd=True`` divides the 80 Hz single-voxel
     variance :math:`(\text{sd} / \text{photon\_scale})^2` by the trial's 80 Hz
     bilinear factor :math:`\bar{q}_{80} = \overline{Q(f_r) Q(f_c)}` before
     scaling ``trial.finv`` (:func:`~giant_python.extraction.raster.baseline_map.apply_trial_sd_finv`),
     delivering the network's readout floor and local gain to the solver
     without over-weighting half-pixel frames.

     ``solver_sd`` is off by default. The solver's variance model is
     :math:`(T + 1)\,\operatorname{finv}` with the prediction :math:`T` in
     units of ``photon_scale`` (25 counts), and its event penalty ``lam`` is
     tuned to that model. On GFP recording 847983 the network's variance
     agrees with the variance measured in the registered movie to within 4%
     at every brightness, and it is 0.2 times the model's variance on the
     dimmest pixels and 4 to 5 times on the brightest. With the network's
     variance and the same ``lam`` the solver finds far fewer false events,
     and it also drops real events on bright structures: of injected events
     of size 4 and 8 at the sources on the brightest structures (15% of the
     sources) it found 37%, against 98% without the option. At pixels with
     activity the network's variance also takes in part of the events' own
     variance (20% higher where injected events raise the mean by 7%), which
     adds to the effect. The calibrated penalty's noise law (below) takes
     the level of the network's variance into the penalty instead, without
     scaling ``finv``; it cannot be combined with ``solver_sd``, so
     ``--set solver_sd=true`` needs ``lam_z=0`` or ``lam_level=measured``
     with the network baseline.

Where cubic interpolation helps—and where bilinear must stay
------------------------------------------------------------

Keys' bicubic convolution (:math:`a = -1/2`,
:class:`~giant_python.extraction.raster.alignment.CubicInterpolant`) has
half-pixel weights :math:`(-\tfrac{1}{16}, \tfrac{9}{16}, \tfrac{9}{16}, -\tfrac{1}{16})`:

* **Across-trial Gauss-Newton alignment** (:func:`~giant_python.extraction.raster.alignment.align_trials_patchwise`,
  :func:`~giant_python.extraction.raster.alignment.align_trials_affine`):
  Uses Keys' bicubic on variance-stabilized trial images so sub-pixel step
  updates see :math:`C^1`-continuous intensities without pixel-locking bias.
* **Warping summary/mean images and mapping 80 Hz F0 baselines**
  (``warp_interp='cubic_clamped'``, the default in ``SiloParams``):
  Extraction data ``y`` at 200 Hz are interpolated **once** from raw raster
  samples at ``trial_rc + motion(t)``, whereas 80 Hz F0 baselines live on the
  already-interpolated registered grid and are resampled **a second time** at
  ``trial_rc`` (:func:`~giant_python.extraction.raster.baseline_map.map_baseline`).
  A second bilinear pass at half-integer ``trial_rc`` attenuates a
  :math:`\sigma = 1.33\text{ px}` dendritic/spine peak by :math:`\sim 8\text{--}13\%`.
  ``cubic_clamped`` (:func:`~giant_python.extraction.raster.alignment.interp2_cubic_clamped`,
  :func:`~giant_python.extraction.raster.baseline_map.sample_spatial`) applies
  Keys' bicubic where all 16 neighbours are valid—reconstructing :math:`>97\%`
  of sub-pixel Gaussian peaks—clamped below at :math:`\min(0, \min_{2\times 2})`
  so isolated impulses never ring negative, with automatic fallback to
  renormalized bilinear weights next to ``NaN`` mask borders.
* **Single-frame raw movies (80 Hz registration and 200 Hz extraction) stay
  bilinear**:
  At SLAP2's :math:`0.03\text{--}1` photons per pixel and frame, unclamped
  :math:`-\tfrac{1}{16}` lobes create negative ringing around single-photon
  pulses, a :math:`4\times 4` stencil hits unlit DMD mask borders on most
  dendrites, and bilinear's :math:`2\times 2` stencil keeps noise correlations
  strictly nearest-neighbour.

A calibrated event penalty (``lam_z``; on with the network baseline)
--------------------------------------------------------------------

With the network baseline (``baseline_source='network'``) the calibrated
penalty is on by default since 2026-12-05: ``lam_z = 1.5``, its SD
predicted from the network's noise law (``lam_level='law'``, below) and the
activity fit's variance held (``activity_variance='fixed'``). ``lam_z=0``
restores the fixed penalty ``lam`` (and, left unset, ``activity_variance``
then returns to ``'model'``); comparisons with GIAnT-MATLAB should set
``lam_z=0``. With MATLAB's baseline (``baseline_source='median'``) the
penalty stays ``lam`` unless ``lam_z`` is set.

The activity fit keeps an event of a source at a frame only where a
statistic :math:`u`, the residual projected through footprint and kernel with
the loss's weights (minus the gradient of the data term at zero activity),
exceeds the L1 penalty. With one penalty ``lam`` for every source, the
threshold differs between sources in units of the statistic's own noise: on
sensor recording 780125 the default ``lam = 0.9`` lies 2.0 to 2.6 noise SDs
above the median for sources of intermediate brightness, 3.7 to 5.4 for the
dimmest and 4.5 for the brightest, so bright sources lose events that dimmer
ones keep.

``lam_z > 0`` sets the penalty per source and subproblem from the noise of
that source's own statistic
(:func:`~giant_python.extraction.raster.solver._noise_penalty`). Activity only
raises :math:`u`, so its noise is read below its median: the median, the SD of
the values below it and their third moment, over the source's frames with
data (``lam_level='measured'``; the noise law's SD replaces the measured one
with ``lam_level='law'``, below). Those are the frames in which the weight
that reaches the source's statistic through footprint and kernel is above
half that of a frame with data (its 90th percentile over the frames):
samples filled in for discarded
frames, or for pixels that motion took out of the field, have next to no
weight, and a statistic made of them has next to no noise.

* ``lam_shape='gamma'`` (the default) places the threshold at the quantile of
  a shifted gamma distribution with those lower moments, at the upper tail
  probability of ``lam_z`` normal SDs. The statistic sums few photons at dim
  sources and is skewed to the right; on GFP without events its 99th
  percentile lies 2.7 (bright) to 4.5 (dim) lower SDs above the median, where
  a normal distribution has 2.3, and the gamma fit predicts 3.0 to 4.3.
  ``lam_shape='normal'`` uses the median plus ``lam_z`` SDs.
* ``activity_variance='fixed'`` holds the variance of the activity fits at
  the baseline + 1 in the first fit and at the previous fit's model + 1
  afterwards, as the debias refit and the footprint fit hold theirs. Use it
  with ``lam_z``: with the model's variance :math:`T + 1` the squared residual
  enters :math:`u`, its noise is far more skewed (99th percentile 3.5 to 6.3
  SDs above the median) and cannot be predicted from below the median. On its
  own, with ``lam = 0.9``, the fixed variance is far stricter than the
  default.

With MATLAB's baseline, ``giant silo ... --set lam_z=1.5`` switches it on
(``activity_variance`` then defaults to ``'fixed'``); ``lam`` then applies to
channel 2 only. ``lam_z`` may be at most 37, the largest number of normal SDs
whose tail probability is representable.

At any level the penalty drops the events below its threshold, and the
debias refit, which removes the shrinkage of the events that were kept, does
not bring them back. Small events are therefore lost systematically from
``events`` and ``dF_denoised``. The least-squares trace ``dF_ls`` has no
threshold and keeps them in proportion to their size, but it is noisier and
more susceptible to mixing of overlapping sources. See "The denoised and
least-squares traces" in :doc:`silo`, which also gives the effect of a lower
``lam_z``.

The SD from the network's noise law (``lam_level='law'``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The SD measured below the median takes in the source's own activity (small
events and their tails reach below the median), so the measured penalty is
too strict at active sources. ``lam_level='law'`` predicts the SD instead,
from the F0 network's noise law and the fit's own prediction:

* **The law.** The network's variance (``/sd`` of its baseline files) grows
  in proportion to the baseline. When a trial is prepared (and in the
  streamed run, when it is loaded) its variance per pixel, in units of
  ``photon_scale`` (the factor of ``solver_sd``,
  :func:`~giant_python.extraction.raster.baseline_map.trial_sd_scale`, times
  :math:`b + 1`), is fitted against the pixel's mean baseline :math:`b` over
  the frames the trial keeps
  (:func:`~giant_python.extraction.raster.baseline_map.trial_noise_slope`):
  medians in 14 bins of :math:`\log b` between its 1st and 99th percentiles,
  bins of at least 50 pixels, least squares in :math:`\log(a b + c)`. The
  slope :math:`a` is the trial's level of the law; with fewer than three such
  bins it is the median of the ratio. The factor is taken against the
  registration's ``varFacDS`` (the alignment file's ``/slap2/varFacDS``), as
  the law was validated; the stand-in that ``solver_sd`` uses without it,
  each pixel's median variance multiplier, is the fill value of the
  discarded or missing frames at pixels missing in most frames and would
  make the slope far too low, so a trial without ``varFacDS`` has no slope.
  The slope is stored in the container with the baseline (``/baseline``
  attribute ``noise_slope``) and reaches every subproblem of the trial
  (``Subproblem.noise_slope``).
* **The prediction.** For independent samples whose variance is
  :math:`a\,T\,\operatorname{finv}`, :math:`T = s_0 - 1` the fit's prediction
  (the baseline in the first activity fit, the previous fit's model
  afterwards), the statistic of a source has the variance :math:`a X_1` with

  .. math::

     X_1 = 4\,\mathcal{K}_2^{*}\!\left[(h \circ h)^{\top}
           \frac{w\,(s_0 - 1)}{s_0^{2}}\right],

  :math:`h` the footprint, :math:`w = 1/\operatorname{finv}` and
  :math:`\mathcal{K}_2^{*}` the adjoint of convolution with the squared
  kernel. Neighbouring pixels and frames are correlated, which the
  independent-sample prediction leaves out; the measured variance is
  ``law_correlation`` :math:`\kappa = 2.15` times the prediction where the
  only activity is injected (GFP and sensor recordings of two rigs). The SD
  is

  .. math::

     \mathrm{SD}_{\mathrm{law}}^{2} = \frac{\kappa\, a\,
        \overline{X_1}}{\mathrm{skew}},

  :math:`\overline{X_1}` the mean of :math:`X_1` over the source's frames
  below the median of :math:`u` (those the measured SD is read in), and
  skew the whole variance over the variance below the median of the gamma
  distribution with the statistic's lower skew (1 with
  ``lam_shape='normal'``). The penalty is the median plus the same factor as
  before times :math:`\mathrm{SD}_{\mathrm{law}}`.
* **Fallback.** A trial without a slope (its baseline file has no ``/sd``,
  its alignment file has no ``varFacDS``, no pixel gives a value, or the
  solver does not read the network's baseline, ``baseline_mode='fit'``) uses
  the measured SD, with a warning per trial that names the reason when
  prepare recorded one. Each results file records the level its sources used
  (attribute ``lam_level``: ``'law'``, ``'measured'`` or ``'none'``) and the
  slope (``noise_slope``, NaN without one); the baseline's identity in the
  summary holds the fit (``noise_law``: slope, method, pixels, and the
  ``reason`` when there is no slope).

The law needs the fixed variance term (``activity_variance='fixed'``) and the
unscaled ``finv``, so it cannot be combined with ``activity_variance='model'``
or ``solver_sd``. ``law_correlation`` sets :math:`\kappa`.

On injected ground truth from four recordings and two rigs, the law's SD is
within 2% of the measured SD at sources whose only activity is injected.
False events per source per minute were 136 to 142 with the law's penalty at
``lam_z = 1.5`` against 149 to 158 with the fixed penalty (``lam_z = 0``,
``lam = 0.9``), and bright sources (F0 above 1,500) recovered 0.80 of the
events of 1.5 to 2 unit sizes against 0.53 to 0.64.

The measured level (``lam_level='measured'``), measured on eight
injected-event sets from four recordings (four designs on GFP recording
847983, sensor recording 780125 in two sets of trials, sensor recording
885233, and one recording of an external rig): false events per source per
minute, as the range over the sets of the median of a brightness group:

==========================  =======================  ===================
baseline of the source      ``lam = 0.9`` (fixed)    ``lam_z = 1.5``
==========================  =======================  ===================
below 450 counts            75 to 195                120 to 144
450 to 1,500                164 to 209               122 to 154
above 1,500                 31 to 97                 134 to 158
all sources                 89 to 189                122 to 145
==========================  =======================  ===================

With ``lam_z = 2`` the rate is 46 to 56 for all sources. At ``lam_z = 1.5``
dim and intermediate sources recover the same share of the injected events as
with ``lam`` (within 0.07), and bright sources recover more (events of
1.5 to 2.5 times the unit size: 0.53 to 0.68 with ``lam``, 0.67 to 0.86).
At equal false-event rates the two recover about the same; the small events
of the nine brightest sources of 780125 are recovered 0.06 less. The fixed
variance was examined on injected events only, three of the four recordings
come from one rig, and the brightest group holds 3 to 9 sources per set.

Physical ``photon_scale`` and unified noise-law extraction
----------------------------------------------------------

With ``baseline_source='network'``, GIAnT-Python calibrates both the data
units and the solver's objective directly from PMT detection physics and the
F0 network's affine noise law:

1. **Automatic physical photon scale (``photon_scale='auto'``)**:
   Under compound-Poisson single-photon detection, a pixel with mean rate
   :math:`\lambda` and random single-photon pulse amplitudes :math:`A_n` has
   :math:`\mathbb{E}[X] = \lambda \mathbb{E}[A]` and
   :math:`\operatorname{Var}(X) = \lambda \mathbb{E}[A^2] = g_2\, \mathbb{E}[X]`,
   where :math:`g_2 = \mathbb{E}[A^2]/\mathbb{E}[A]` (~115--135 raw counts on
   SLAP2 PMTs, rig- and high-voltage-dependent, rather than MATLAB's hardcoded
   25 counts). :func:`~giant_python.extraction.raster.trial_data.measure_trial_photon_scale`
   reads :math:`g_2` and the dimensionless Campbell pulse skewness
   :math:`\gamma_3 = g_3 / g_2^2` (:math:`g_3 = \mathbb{E}[A^3]/\mathbb{E}[A]`,
   ~1.36--1.40) from the digest-verified ``*_REGSTATS-80Hz.h5`` sidecar when
   present, or measures them directly from drift-immune second differences
   :math:`d_c = 2 x_c - x_{c-1} - x_{c+1}` across consecutive raw scan cycles
   (:math:`\mathbb{E}[d^2] = 6 g_2 \mu`, :math:`\mathbb{E}[d^3] = 6 g_3 \mu`).
   Dividing raw counts by :math:`g_2` expresses :math:`Z = X / g_2` in **exact
   noise-equivalent photons**, where the F0 network's noise-law slope is
   :math:`a \approx 1.0`. ``experiment_summary.h5`` records the session median
   in ``/params/photonScale`` alongside ``photonScaleMode = 'auto'`` (while all
   output traces ``events``, ``dF_denoised``, ``dF_ls``, ``F0`` and ``F0_core``
   are multiplied back to raw movie counts).

2. **Dimensionless variance-law objective (``variance_model='law'``)**:
   :func:`~giant_python.extraction.raster.baseline_map.noise_law_fit` retains
   both the slope :math:`a` and additive floor :math:`c` of the trial's
   pooling-deattenuated noise law :math:`y(b) = a b + c` (stored as
   ``noise_slope`` and ``noise_intercept`` on ``/baseline``). Holding the
   variance denominator of the activity, footprint, gain, and debias fits at
   :math:`s_0 = a T_0 + c_{\mathrm{eff}}` instead of legacy :math:`T_0 + 1`
   eliminates the :math:`20\text{--}25\times` core-versus-skirt pixel weight
   distortion of the 25-count floor, makes the entire solver strictly
   invariant to ``photon_scale``, and simplifies the independent-sample score
   variance to exact Bartlett Fisher form:

   .. math::

      X_1(t) = 4\,\mathcal{K}_2^{*}\!\left[(h \circ h)^{\top}
               \frac{w}{s_0}\right](t)
             = 2\,\operatorname{diag}\!\big(\nabla_S^2 \mathcal{L}_{\mathrm{data}}\big)(t).

3. **Per-frame penalty, Campbell skewness, leave-one-out quiet centering, and
   gap-masked WLS readout**:

   * ``lam_per_frame=True`` evaluates :math:`\mathrm{SD}_{\mathrm{law}}(t)` at
     every frame :math:`t` so scan-phase and motion ``finv`` fluctuations track
     the instantaneous noise level, while frames with :math:`\le 2\%` Fisher
     coverage (motion-discarded gaps) hold :math:`S_{i,t} = 0`.
   * ``lam_skew='campbell'`` computes each source's shifted-gamma skewness
     analytically from Campbell's third cumulant (:math:`\propto \gamma_3`)
     instead of noisy empirical third moments.
   * ``lam_corr_mode='footprint'`` decomposes the correlation factor into
     exact 200 Hz temporal kernel overlap
     (:func:`~giant_python.extraction.raster.solver_setup.temporal_correlation_ratio`)
     and spatial footprint correlation
     (:func:`~giant_python.extraction.raster.solver_setup.spatial_correlation_ratio`).
   * ``lam_center='quiet'`` evaluates the null score in leave-one-out form
     (subtracting overlapping neighbours :math:`H_{-i} X_{-i}` in subsequent
     outer iterations) and centers on non-burst frames, preventing high-rate
     endogenous activity from inflating :math:`\lambda`.
   * ``consistent_init=True`` preserves continuous sub-pixel seed coordinates
     ``sources_rc_sub`` from the plan into a bilinearly shifted cross
     initialized directly through ``G @ hs``; ``skip_activity_floor=True``
     omits MATLAB's 4-s ``computeFloor`` subtraction when using the network
     baseline; ``gain_prior_sd=0.25`` places a mild Gaussian prior around unit
     pixel gain; ``gain_full_activity=True`` fits that gain, and the
     footprints, beside the sources' whole fitted activity (``fitB`` passes
     both only the activity above one noise SD per frame, so the gain takes
     in the rest of every event and the baseline sits above the data's quiet
     level: 1.3--1.6% on simulated photon-counting data with activity 3.5% of
     the baseline, 0.5--0.8% with the whole activity; with the gain at the
     quiet level, footprints fitted against thresholded activity inflate the
     activity's rescale by 20--35% and lose real events at bright sources);
     ``ls_mode='wls'`` computes ``dF_ls`` by synthetic-sample-masked
     WLS (reused by ``snr_mode='projected'``); ``debias_support='positive'``
     thresholds active-set support in physical photons (~0.02 photons); and
     channel-2 outlier fills are tracked in ``finv_ch2`` with discarded frames
     blanked across all channels.
   * A calibrated threshold at or below zero (a null statistic centred far
     below zero, or a frame with a small predicted SD) is raised to a floor
     of :math:`10^{-6}`, which keeps every event the data support; the fixed
     ``lam`` remains only where the penalty cannot be computed.
   * With ``unmixing_matrix`` set, the activity channel is unmixed as
     :math:`B_1 + W_{00}(Y_1 - B_1) + W_{01}(Y_2 - B_2)` and the fits'
     variance denominator is
     :math:`W_{00}^2 s_0(T) + W_{01}^2 (F_2/F_1)\, s_{0,2}(B_2)`: channel 1's
     term follows the model's prediction :math:`T`, channel 2's propagated
     shot noise its smooth baseline. Neither reads a frame's data or its
     neighbours' (200 Hz frames share samples), since a variance that rises
     with the data down-weights upward excursions and shrinks the fitted
     events (2.3x on a 2026 iGluSnFR4f recording). :math:`B_2` for this step
     must sit at channel 2's quiet level, since any static part of
     :math:`Y_2 - B_2` moves channel 1's level by :math:`W_{01}` times it. Its
     reweighting finds transients in the residual summed over ``tau2_s``,
     per pixel and over the subproblem's pixels, against the SD of those
     sums below their median: tested sample by sample (1.5 SDs of the
     negative residuals), photon-counting data lose every single photon as a
     transient and the fit sits far below channel 2's level (2--4x on SLAP2
     recordings, which lowered channel 1 by 8%), and without reweighting the
     fit takes in the mean of channel 2's transients. Weak transients
     confined to a few dim pixels are only partly left out.
