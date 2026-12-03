Training data for the F0 network
================================

``giant export-f0`` writes training data for the SLAP2 F0 network
(`slap2-F0-network <https://github.com/AllenNeuralDynamics/slap2-F0-network>`_)
from a ``giant silo`` run: per trial and imaging path, the registered 80 Hz
movie and SILo's fitted activity on the same grid, so that the network's
training target is ``movie - activity``. It replaces slap2-F0-network's MATLAB
exporter (``code/matlab/exportF0TrainingData.m``) for runs made with
GIAnT-Python, and writes the same file layout, which ``slap2_f0.io.TrialFile``
reads unchanged.

The exporter lives in GIAnT-Python because it reads SILo's outputs (footprints,
traces, the across-trial maps, the 200 Hz frame lines and discards) and uses
the renderer of ``giant view``; GIAnT-Python does not import slap2-f0, and
slap2-f0 needs only the HDF5 layout below.

Usage
-----

.. code-block:: text

   giant export-f0 RUN OUT [--table TRIAL_TABLE] [--moco-dir MOTION_CORRECTION]
                   [--baseline-dir BASELINES] [--data-dir RAW]
                   [--kernel exact|matched|exporter] [--interp linear|cubic]
                   [--blur SIGMA] [--channels C ...] [--var-fac mean|full]
                   [--paths D ...] [--trials T ...] [--workers N]
                   [--label TEXT] [--giant-ref REF] [--deflate N]
                   [--activity-mask [--mask-k K] [--mask-margin PX]
                    [--mask-widen TAU] [--mask-share FRAMES]
                    [--mask-spots none|seeds]] [--event-stats]

``RUN`` is the run folder (``experiment_summary.h5`` and
``per_trial_summary.h5``, directly or in ``source_extraction/``). The trial
table, registered movies and raw folder are found as ``giant view`` finds them.
``--baseline-dir`` names the F0 network baselines the run used; they are not
needed for the target, but give the file its provenance (``baselineFile``,
``f0Network``) and the QC values ``targetOverBaselineSupport`` and
``targetOverBaselineLabeled``. Each worker needs a few times the size of one
trial's movie in memory (14 GB for a two-channel 804 x 382 px trial of 28 s).

Output
------

``OUT/Path<k>/trial_<NNN>.h5`` (trial numbers of the trial table) and
``OUT/export_summary.json`` (every trial's record, NaN as ``null``; a trial
that could not be exported, for example one without an across-trial map, is
listed with ``error`` and not written). Arrays as h5py reads them, on the
trial's registered grid cropped to the box around the valid pixels, MATLAB's
row and column orientation, pixel coordinates zero-based in the crop
(``cropOriginRC`` gives the box):

=============================  ========================  =====================================================
dataset                        shape, type               content
=============================  ========================  =====================================================
``movie``                      (channel, frame, row,     registered movie; NaN at discarded frames and where
                               col) float32              not imaged
``activity``                   same                      SILo's footprints times ``dF_denoised`` at the
                                                         movie's frames; zero outside the footprints
``mean_image``                 (channel, row, col)       mean over the kept frames of each written channel;
                                                         NaN outside the valid pixels
``mask/valid``                 (row, col) uint8          missing in less than ``nanThresh`` of the frames,
                                                         motion discards counted
``mask/labeled``               (row, col) uint8          3 x 3 median-filtered mean image above 3 x its 25th
                                                         percentile
``mask/footprint_support``     (row, col) uint8          pixels any footprint covers
``frame/discard``              (frame,) uint8            SILo's motion discards and frames whose kernel weight
                                                         lies mostly on discarded 200 Hz frames
``frame/motion_row``, ...      (frame,) float32          registration motion, ``rec_neg_err``, online motion
                                                         (``onlineMotion{X,Y,Z}shift``), mean of valid pixels
``varfac``                     (row, col) float32        per-pixel mean of ``slap2/varFacDS`` (every frame
                                                         with ``--var-fac full``)
``sources/peak_{row,col}``     (source,) int32           each kept source's peak pixel (-1: none in the trial)
=============================  ========================  =====================================================

Root attributes: the MATLAB exporter's names (``path``, ``trial``,
``frames``, ``nSources``, ``validPixels``, ``kernelDtLines``,
``kernelHalfWidthLines``, ``linesPerCycle``, ``shiftRC``, ``blurSigma``,
``activityGain`` = 1, the QC values below, ``discardedFrames``,
``channels``, ``activityChannel``, ``alignHz``, ``photonScale``, ``label``,
``giantRef``) and ``exporter``, ``exporterVersion``, ``kernel``,
``kernelR``, ``kernelDt200Lines``, ``movieDtLines``, ``footprintInterp``,
``alignmentMode``, ``siloRun``, ``baselineSource``, ``baselineFile``,
``f0Network`` (SILo's record of the trial's network baseline, JSON) and
``registrationStem``, the stem that the trial's registration files share
(``E1T3DMD2`` of ``E1T3DMD2_REGISTERED_DOWNSAMPLED-80Hz.h5``), by which
slap2-f0 finds the trial's statistics and layout files.
``shiftRC`` is the across-trial map's mean offset over the footprint pixels.

How the activity is rendered
----------------------------

*Space.* Each trial's footprints are moved from SILo's consensus canvas into
the trial's registered frame through SILo's own across-trial map (rigid,
affine or patchwise): the footprint at trial pixel ``q`` is the canvas
footprint at the map's inverse of ``q``. SILo read the trial's data through
the same map. ``--interp linear`` (default, as ``giant view``) interpolates
bilinearly, which blurs a footprint moved by a fraction of a pixel (up to
about 10% off a 1.3 px footprint's peak pixel); ``--interp cubic`` uses a
cubic spline, which keeps the shape (small negative lobes at the edge are
kept, so the flux is unchanged).

*Time.* The 80 Hz movie frame is a weighted mean of the raw samples within
``max(3 dt80, P)`` lines of its line, weights ``exp(-|dline| / dt80)``; SILo's
200 Hz frames are such means with ``dt200``. ``--kernel exact`` (default)
renders ``x80 = r x200(line) + (1 - r) avg80(x200)``, ``r = (dt200 /
dt80)**2``, where ``x200(line)`` is the 200 Hz trace interpolated at the 80
Hz frame's line from kept frames and ``avg80`` the MATLAB exporter's average
(exact for densely sampled pixels; see
:func:`giant_python.viewer.render.exact_weights`). ``--kernel exporter`` is
the MATLAB exporter's average alone, which smooths fast events twice;
``--kernel matched`` narrows it to ``sqrt(dt80**2 - dt200**2)``. Both ``dt``
values come from the data (``DSframes`` and SILo's frame lines).

*Blur and scale.* No blur unless ``--blur`` is given; no scaling (footprints
sum to 1, traces in movie units).

QC attributes
-------------

As the MATLAB exporter computes them, for the activity as written, at the
activity channel, high-passed by an 81-frame running median: ``peakSlope`` and
``peakR`` (movie on activity at each source's peak pixel, medians over
sources), ``diskSlope`` and ``diskR`` (flux in the footprint pixels within 4
px of the peak), ``activitySlope`` (``diskSlope`` at blur 0),
``blurShapeRatio`` (core over 1.5-3.5 px slope; above 1 when the activity is
broader than the movie's events), ``eventResidualFraction`` and ``nEvents``
(event-triggered residual at the peaks over the event-triggered movie, events
on each source's own trace), and the selection-safe ring-event ratios
``eventRatioCore``, ``eventRatio2px``, ``eventRatioSources``,
``eventRatioEvents``, ``eventRatioArtifactSources`` (events picked on the
movie 3-5 px from each source; ``slap2_f0.ringqc`` reproduces them from the
written arrays). New: ``targetOverBaselineSupport`` and
``targetOverBaselineLabeled``, the time-mean of ``movie - activity`` over that
of the network baseline at valid footprint pixels and at valid labeled pixels
outside the footprints.

Activity mask (``--activity-mask``)
-----------------------------------

For fine-tuning on recordings with the loss zeroed during activity (the
network's targets are then the movie itself), ``mask/activity`` (frame, row,
col) uint8 marks the samples to leave out. It comes from SILo's source-level
fit, not from the samples themselves: a cut on the samples (``movie >
baseline + 2 SD``) keeps the samples whose noise happened to be low, which
biases the kept mean by -0.055 SD and the variance to 0.89.

* **When** (``--mask-k``, ``--mask-widen``, ``--mask-share``): 200 Hz frames
  where a source's ``dF_denoised`` exceeds ``k`` times its noise (the robust
  SD of ``dF_ls - dF_denoised`` over the path's kept frames), widened forward
  by ``widen`` decay constants of the activity channel (SILo's ``tau_full``,
  ``tau_s`` in frames: 24 ms for iGluSnFR4f, so 48 ms at the default 2),
  moved to the nearest 80 Hz frame and widened by ``share`` 80 Hz frames on
  both sides (the frames that share samples).
* **Where** (``--mask-margin``): the source's footprint support in the trial,
  as the activity is placed, dilated by a disk of ``margin`` px.
* **Spots without a source** (``--mask-spots seeds``): SILo's seeds that kept
  no source (the plan file's unused seeds and the kinetics-rejected sources),
  a disk of ``margin + 1.5`` px in every frame. Off by default (see below). A
  trial whose seeds cannot be placed (no across-trial map) is then refused, and
  so is a run that kept no plan file (``source_extraction/silo/plan``): its
  unused seeds are unknown.

Attributes: ``activityMaskK``, ``activityMaskMarginPx``,
``activityMaskWidenTau``, ``activityMaskTauSeconds`` (the decay constant the
widening used, in seconds), ``activityMaskShareFrames``,
``activityMaskSpots``, ``activityMaskFraction`` (of the valid samples in kept
frames) and ``activityMaskFractionSupport`` (at the footprint support). Files
without ``activityMaskTauSeconds`` were written before the widening used the
activity channel's decay: they widen by channel 2's ``tau2`` (0.15 s).

The defaults were chosen on GFP 847983 (5 trials x 2 paths, SILo at the dev
defaults with the s6_ft baseline) against its truth: the uninjected recording,
where every source SILo keeps is false, and copies with injected events
(sparse: 60 sources per path at 1 Hz; dim; close pairs; dense: 200 sources per
path at 2.3 Hz), on which the original recording (copy minus the drawn
injected photons) is the event-free truth. On the kept samples: the leftover
injected signal, and the truncation (the mean and mean square of the
original's 81-frame high-passed samples against all samples).

At the defaults (``k`` 3, margin 1 px, widening 2 decay constants of 24 ms,
6 shared frames, no spots), per set of 10 trial-paths:

=============================  ===========  ==========  ====================  ===========
set                            masked (fp   leftover    truncation, SD        mean square
                               / all)       (% of b)    (% of b)              kept / all
=============================  ===========  ==========  ====================  ===========
GFP control (false sources)    19% / 1%     0           -0.0046 (-0.38%)      0.993
sparse copy                    35% / 23%    0.14        -0.0046 (-0.37%)      0.994
dim copy                       35% / 27%    0.27        -0.0046 (-0.43%)      0.993
close pairs                    39% / 33%    0.29        -0.0046 (-0.41%)      0.994
dense copy                     74% / 69%    0.86        -0.0067 (-0.64%)      0.984
=============================  ===========  ==========  ====================  ===========

A per-sample 2 SD cut would bias the kept mean by -0.055 SD and the mean
square to 0.89: the rule is 12 times smaller in the mean and 16 times in the
variance deficit, and its net bias (leftover plus truncation) stays within
0.4% of the baseline (the S6 networks' bias is 2-4%). Alternatives on the
sparse, dim and pair copies: no widening masks 29-33% of the footprint
samples (truncation -0.005 SD), one decay constant 32-36%, three 37-42%, and
the first version's 0.15 s (channel 2's ``tau2``, 6.25 decay constants)
45-50% (truncation -0.0037 SD); the leftover is the same at every widening.
``k`` 2 masks 55-59% (truncation -0.010 to -0.012 SD, mean square
0.982-0.986) for a leftover lower by 0.04-0.10% of the baseline. A larger
margin or the seed spots mask more without lowering the leftover (checked
with the 0.15 s widening). The leftover comes from injected sources SILo kept
no source for and from events below the threshold (sizes 0.25-1 keep 21-27%
of their flux, size 2 9%, size 8 0.6%), not from the mask's edges (it does
not depend on the distance from the nearest masked frame); the truncation sits
within 10 frames of a masked frame. Held-out trials 4-5 and trials 1-3 agree
within 0.001 SD.

Event statistics (``--event-stats``)
------------------------------------

``event_statistics.json`` next to the trial files, per path: for each source
its canvas position, footprint width, SNR, kinetics score and noise (the
robust SD of ``dF_ls - dF_denoised``), the number of events and the rate per
minute of kept 200 Hz frames, the event sizes (the peak of ``dF_denoised`` in
each event) in SILo's raw units and as dF/F, as quantiles, and the rates at 3,
4, 5, 6 and 8 SDs (``ratesPerMin``); the synchrony (the share of events with
another source's onset within 2 frames of the same trial, observed and
expected for independent sources, both over the partners observed at the
event); SILo's ``tau_s``, ``tau2_s`` and frame rate. Each
trial's record adds ``labeledPixels`` (valid labeled pixels), for the source
density.

An event is a run of kept frames where ``dF_denoised`` exceeds 6 noise SDs.
SILo's ``events`` trace also holds the many small events it fits to noise,
and ``dF_denoised`` crosses lower thresholds often without activity: on the
GFP control 847983 (every kept source false) the median false rate is 62 per
minute at 3 SDs (the activity mask's threshold, where masking noise costs
little), 15 at 4, 3 at 5, 0.6 at 6 and 0 at 8; on the sparse copy (1 Hz
injected, sizes 0.25-8) 75, 36, 27, 22 and 16. The rates and sizes therefore
describe events above the detection limit. Sizes stay in raw units: photons
need the session's gain from the registration statistics' photon model.
A source with activity but no noise estimate (no finite ``dF_ls``) is listed
with ``unavailable`` and null counts, not as a quiet source. A path without
``dF_denoised`` is listed with ``unavailable``; without ``F0`` the dF/F
sizes are null and the rest stands. An export without
``--event-stats`` removes an earlier ``event_statistics.json`` from the output
folder (it would describe another run).

GFP kind: injected copies (``giant export-f0-injected``)
--------------------------------------------------------

.. code-block:: text

   giant export-f0-injected COPY OUT [--device cpu|cuda] [--expected]
                            [--paths D ...] [--trials T ...] [--channels C ...]
                            [--var-fac mean|full] [--label TEXT] [--giant-ref REF]

``COPY`` is a copy with injected events made by ``giant_python.simulation.
injection`` and registered (``trial_table.h5``, ``raw/``,
``motion_correction/``, ``injection_truth.h5``; ``injection compare`` run, so
that the truth has the sources' positions on the copy's grid). No SILo run is
involved: the trial's ``activity`` is the copy's raw samples minus the
original's, formed into the copy's registered 80 Hz frames as the movie is,
so ``movie - activity`` is the original recording on the copy's grid, noise
included. The training target is then the recording itself, and the injected
events are in the input only. ``--expected`` adds ``activity_expected``, the
noiseless injected signal, and ``drawnOverExpected`` (summed photons; 1
within Poisson noise). ``mask/footprint_support`` and
``sources/peak_{row,col}`` describe the injected sources (footprints out to
each source's recorded radius, plus sqrt(2) px). Root attributes ``kind`` =
``gfp_injected``, ``injectionTruth``, ``originalTrial``, ``injectedSources``
and ``injectedEvents``, and ``registrationStem`` of the copy's registration;
the SILo QC attributes are NaN (slap2-f0's
``filter_trials`` keeps files without ``peakR``). Trials are the copy's
(``--trials`` counts its columns); ``originalTrial`` names the recording's.
On the dim copy of 847983 (path 1 trial 1) the activity equals the truth that
the activity-mask check rendered on the GPU, and ``drawnOverExpected`` is
1.0006; the CPU takes about 100 s per trial-path.

Raster layout for the simulator (``giant export-f0-layout``)
-----------------------------------------------------------

.. code-block:: bash

   giant export-f0-layout path/to/trial_table.h5 [--out DIR] [--paths 1,2]
       [--trials 1,2,3] [--datadr DIR] [--moco DIR] [--overwrite]

slap2-F0-network's simulator draws raw photon samples and forms frames from
them as the recording's frames were formed, so that simulated noise has each
pixel's own sampling (how often it is sampled in a cycle, and where each
frame's time falls among its samples), the samples that consecutive frames
share, and the raw pixels that neighbouring registered pixels share. A
registered frame is linear in the raw samples; this command writes, for
every registered trial and path of a trial table, what fixes that linear map
and the photon statistics of the samples, in ``<stem>_F0LAYOUT.h5`` (about
1 MB, 10 s per trial on the CPU) next to the registered movie or in
``--out``. It reads the raw recording and the alignment file; the movie is
not needed.

Registrations that undid the online motion correction (``giant register
--compensate-online``) are supported from version 4 of the file
(``layout_version``). There a sample is not placed at its slot's raster
pixel: it is moved by its line's online offset less the frame's own, rows
following y and columns x, and left out if that lies outside the window. The
file then also holds the offsets of every line of its cycles and each
frame's own offset (``lines/x``, ``lines/y_eff``, ``frames/ref_xy``; root
attributes ``compensated`` and ``y_lead``). ``reference_frames`` states the
rule and is checked against registration's movies with and without
compensation. Version 3 files (registrations without compensation) are still
read.

Arrays are in NumPy's orientation. Lines are one-based; cycles, pixel
positions and slot indices are zero-based.

=============================  =====================  ======================================================
dataset                        shape, type            content
=============================  =====================  ======================================================
``frames/lines``               (frame,) int64         line time of each registered frame (``DSframes``)
``frames/motion``              (frame, 2) float64     the frames' row and column motion (NaN: no frame)
``slots/line``                 (slot,) int32          line within the cycle on which the slot is sampled
``slots/pos``                  (slot,) int32          position of the slot among its line's samples
``frames/ref_xy``              (frame, 2) int16       compensated registrations: the online offset [x, y]
                                                      each frame mostly saw
``lines/x``, ``lines/y_eff``   (line,) int16          compensated registrations: the online x offset and
                                                      the y on the DMD of every line of the cycles
                                                      ``cycle0 ... cycle0 + n_cycles - 1`` (index: line -
                                                      1 - ``cycle0`` x ``lines_per_cycle``)
``slots/pixel``                (slot,) int32          the slot's raw pixel, an index into ``pixels`` (-1
                                                      in a compensated file if no sample lands there)
``slots/row``, ``slots/col``   (slot,) int32          the slot's raster pixel in the registration window
``slots/next``                 (slot,) int32          the slot that shares photon pulses with it: the one
                                                      sampled right after it on its line, if that is a
                                                      neighbouring pixel (-1: none)
``slots/line_end``             (slot,) uint8          1 if no sample follows that could share a pulse with
                                                      it (it ends its line, or the scan jumps to another
                                                      part of the raster); a slot without a next that is
                                                      not, is followed by a sample outside the file
``slots/index``                (slot,) int64          the slot's index in the recording's raster
``slots/mean``                 (channel, slot)        mean of the slot's valid samples over the trial
``slots/zero_share``           (channel, slot)        share of its valid samples that are 0
``slots/valid_share``          (channel, slot)        share of its samples that are valid
``pixels/row``                 (pixel,) int32         the row in the registration window of a raw pixel
                                                      that frames report (compensated: every pixel that a
                                                      sample can land on)
``pixels/col``                 (pixel,) int32         its column
``photon/height_single``       (channel, 1024) int64  heights of pulses that fell into one sample
``photon/height_split``        (channel, 1024) int64  heights of pulses split between two samples
``photon/split_fraction``      (channel, 20) int64    share of a split pulse in the earlier sample
``photon/split_joint``         (channel, 64, 20)      split events by height (bins of 16 raw units) and
                               int64                  share in the earlier sample
``photon/burst_counts``        (channel, 5) int64     bursts of 1, 2, 3 and 4 samples, and longer ones
``photon/burst_1`` ...         (channel, 8192,        examples of the bursts of each length: their samples
``photon/burst_4``             length) int16          in scan order
``photon/burst_examples``      (channel, 4) int64     examples kept of each length (further rows are 0)
``photon/burst_cell_1`` ...    (channel, 8192) int16  the type (cell) of each example
``photon/burst_cell_4``
``photon/strata_edges``        (9,)                   edges of the brightness strata of dim chains (mean
                                                      sample, raw units)
``photon/strata_free``         (channel, 8) int64     samples of each stratum in which a burst could have
                                                      started
``photon/strata_mean``         (channel, 8)           mean sample of each stratum
``photon/strata_bursts``       (channel, 8, 162)      bursts of each stratum by cell
                               int64
``photon/strata_longer``       (channel, 8) int64     bursts of more than four samples
``photon/level_edges``         (19,)                  edges of the brightness levels (mean sample, raw
                                                      units)
``photon/level_samples``       (channel, 18) int64    pairs of observations of each level
``photon/level_mean``          (channel, 18)          mean sample of each level
``photon/level_zero``          (channel, 18)          share of zeros
``photon/level_moments``       (channel, 18, 9)       variance of a sample and its covariance with the 1st
                                                      to 8th sample after it on the line (raw units
                                                      squared)
``photon/level_revisits``      uint8                  1 if the moments are measured against the next visit
                                                      of the same pixels within the cycle, 0 if against
                                                      the next cycle
``photon/pairs``               (channel,) int64       dim pairs used
``photon/pair_cycles``         (channel,) int64       their cycles in which the pair was isolated
=============================  =====================  ======================================================

Attributes: ``lines_per_cycle``, ``line_period_s``, ``kernel_dt_lines`` and
``reach_lines`` (the frame kernel ``exp(-|line distance| / dt)`` and its
reach ``max(3 dt, P)``), ``cycle0`` and ``n_cycles`` (the cycles the trial's
frames reach), ``window_row0``, ``window_col0``, ``window_rows``,
``window_cols`` (the registration window on the DMD), ``margin`` (the
registered frame is the window padded by it on every side), ``unlit_masked``
(whether the frames left out the samples behind the DMD curtain),
``first_line``, ``last_line``, ``path``, ``trial``, ``recording``,
``alignment``, ``layout_version``.

Only the slots of the registration window are listed, on the registered
plane. :func:`giant_python.export.f0_layout.reference_frames` forms the
registered frames from the file and the samples of its slots; it states what
the file means. On a recording (780125, one trial and path: 72 463 slots of
37 785 raw pixels, 122 lines per cycle, 2 467 cycles, 2 254 frames) its
frames equal the registered movie's to float32 rounding (largest relative
difference 4e-7, the same missing pixels).

*Pulses.* A raw sample is the summed height of the photon pulses that
arrived in it, and a pulse on the boundary between two consecutive samples
of a line is split between them (:doc:`reg_stats`), where the scan runs on
from a pixel to its neighbour: across a jump to another part of the raster
(from one ROI to the next) consecutive samples share nothing (on the GFP
recording 847983 they correlate by -0.01, against 0.17-0.22 for neighbouring
pixels), so ``slots/next`` links neighbouring pixels only.

The histograms are measured on dim pairs ``(a, b)`` of consecutive slots,
both zero in at least 95% of their cycles (attribute ``dim_zero_share``), so
that unrelated pulses rarely coincide. Brighter pairs are never used: a
recording without dim pairs gets empty histograms, and its pulses have to be
taken from another recording of the same microscope. A cycle in which ``a``
is not zero, while the samples before ``a`` and after ``b`` on the line are
zero, holds one whole event that arrived in ``a``, of height ``x_a + x_b``;
it is split when ``b`` is not zero either, by ``x_a / (x_a + x_b)``. Only
the earlier slot's events are counted, because a split one of the later slot
leaves the pair. The share of split events among the counted ones,
``sum(height_split) / (sum(height_single) + sum(height_split))``, is then
the probability that an event reaches into the next sample, whatever the
rates of the two slots. The sample before ``a`` must be a slot: at the start
of a run the sample before it is not recorded but still passes parts of its
pulses on (a fifth of the "unsplit pulses" measured there are below half a
pulse). The sample after ``b`` must be a slot or not exist; a pair next to a
sample that is not a raster slot is not used.

*What the events are.* The acquisition zeroes events below half a photon
count, so no event inside a run has a total below about 50 raw units; a
count is about 105. Unsplit events peak there (100-120 raw units). Split
events are of two kinds, which ``photon/split_joint`` keeps apart: one pulse
on the boundary between the samples, at any fraction, and two pulses, one in
each sample, with about twice the height. Three in ten split events have a
total above 150 raw units on 847983 and 780125, against one in ten of the
unsplit ones. On 780125 (channel 1): half of the events reach into the next
sample, the unsplit ones 118 and the split ones 147 raw units high on
average. An event of ``a`` that coincides with an unrelated pulse of ``b``
is counted as split too; the share of such coincidences among the counted
events is about the pulse rate per pair cycle, ``(sum(height_single) +
sum(height_split)) / pair_cycles``.

*Bursts.* Some events are longer than two samples: on 847983 about 4% of
them span three, several times what unrelated pulses would give, and they
carry a fifth of the covariance of consecutive samples (measured directly,
that covariance is 23 per unit mean at the dimmest pairs; pulses confined to
two samples give 19). The pair histograms cannot hold them, because a pair
is counted only when the samples around it are zero. The library
``photon/burst_1`` ... ``burst_4`` therefore keeps whole events as they were
recorded: a burst starts in a slot whose sample is not zero while the sample
before it is zero, and runs on along the line until a sample is zero. It is
taken from chains of six consecutive slots whose mean sample is below 2 raw
units (attribute ``burst_level``; about one event in a hundred samples), so
that unrelated events rarely touch, and holds up to 8 192 examples of each
length, spread evenly over those found; ``burst_counts`` gives how often
each length occurs there.

*Photon events and background.* Not every event is a photon of the tissue.
Some occur at a rate that does not depend on brightness: on 847983 and
780125 about 900 to 1 400 per million samples in either channel, most of
them 60-110 raw units in total, against a photon peak at 100-120. They are a
sixth of the events of the dimmest samples and a hundredth at 10 raw units
per sample, so the variance of a sample per unit mean rises from 125 raw
units at the dimmest samples to 133 where photon events dominate, and a
library taken from dim samples is a mixture of the two. ``photon/strata_*``
lets a reader separate them. Chains are grouped into strata by their mean
sample (0 to 8 raw units; brighter ones are not counted), and the isolated
bursts of each stratum are counted by type. A burst's type (cell) is its
length and total, and for two samples also the smaller part's share:

=======  ========================================================  ========
Samples  Bins                                                      Cells
=======  ========================================================  ========
1        total in steps of 10 raw units (41 bins)                  0-40
2        total in steps of 20 (31 bins) x share of the smaller     41-133
         part in thirds of 0 to 0.5 (cell = 41 + 3 x total bin +
         share bin)
3        total in steps of 50 (17 bins)                            134-150
4        total in steps of 100 (11 bins)                           151-161
=======  ========================================================  ========

The last total bin of each length holds every larger total. Over the strata,
the rate of a cell per sample (``strata_bursts / strata_free``) rises in
proportion to ``strata_mean`` for photon events and is constant for the
background; unrelated events that touch add a term in its square. The
simulator fits the three and draws photon events at the rates it is given
and background events at their own. A chain's stratum is its mean over every
second block of eight cycles, and its bursts are counted in the other
blocks, then the other way round: a chain is then not placed among the dim
ones because it happened to have few events where they are counted.

*Brightness.* ``photon/level_*`` gives the variance of a sample and its
covariance with the eight samples after it on the line, for chains grouped
by their mean sample (0.5 to 256 raw units in steps of a factor of 1.41).
With events that add up, both are proportional to the mean. They are so up
to about 10 raw units per sample, once the background is counted. Beyond
that, where more than a tenth of the samples are not zero, the recordings
have more of both: at 70 raw units per sample (0.5 events), 3% more variance
per unit mean than the events give, 17% more covariance with the next
sample, and covariance that reaches five samples on (847983; 780125 is
alike). The simulator does not model this; the table is kept to measure it.
The moments are measured against a second observation of the same tissue,
so that brightness which changes with brain motion is not counted: the next
visit of the same pixels within the cycle, on a later line (6.6 ms later on
847983; samples of one line can share pulses), or, for a raster that samples
each pixel on one line per cycle, the same slots one cycle later
(``level_revisits``). On 847983 the variance measured against the
next cycle (28 ms) is higher by 1% at the brightest level.

Differences from the MATLAB exporter
------------------------------------

* SILo's across-trial map instead of a rigid offset searched per trial for the
  best movie-activity correlation at the source peaks (the search could
  prefer an offset that fits noise; patchwise maps cannot be expressed as one
  offset).
* The exact time kernel instead of the double-smoothing average (fast events
  kept 0.93-0.95 of their 80 Hz peak in the activity, so the targets kept
  5-7% of every fast event).
* No per-trial shape-matching blur; ``blurShapeRatio`` still reports the core
  / ring slope ratio.
* ``mean_image`` holds the written channels (the MATLAB exporter wrote every
  channel of the movie, which the reader indexes like ``movie``). It averages
  the kept frames and is NaN outside the valid pixels, as slap2-f0 computes
  the mean image at inference (``registered.ArrayTrial``); MATLAB's exporter
  averaged the discarded frames too, so the network's input and its scale
  differed between training and inference. The labeled mask is computed from
  the same kept-frame mean.
* A trial whose sources have no ``dF_denoised`` traces, or for which SILo has
  no 200 Hz frames, is reported and not written (its activity would be zero
  and the target would keep every event).
* With ``--kernel exact`` or ``matched``, a trial whose 200 Hz frames are
  wider than the movie's (``dt200 > dt80``, not the case for SLAP2's 200 Hz
  analysis of 80 Hz movies) is reported and not written: no kernel undoes the
  200 Hz frames' own smoothing, and the renderer's ratio, capped at 1, would
  only interpolate them.
* A trial that fails on a rerun loses its earlier file (the reader finds
  files, not summaries). A default export (no ``--trials``) also removes the
  earlier ``trial_<NNN>.h5`` files of the exported paths that it does not
  write, such as a trial SILo no longer analyses, and lists them under
  ``removed`` in ``export_summary.json``; an export with ``--trials`` leaves
  the other trials' files alone. Repeated ``--paths`` or ``--trials`` are
  exported once; numbers the run or the trial table does not have are
  refused. Invalid options (kernel, interpolation, ``var_fac``, a gzip level
  outside 0-9, a negative or non-finite blur, channels the movie does not
  have) are refused before any trial, so a rerun with one leaves the earlier
  files in place.
* The labeled mask's median filter treats unimaged (NaN) pixels as the
  largest values; MATLAB's ``medfilt2`` behaviour with NaN is not documented.
