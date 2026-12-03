Spine size from background brightness
=====================================

``giant spine`` reads out spine size as background brightness (F0) in fixed
windows, trial by trial, from a SILo run. The readout follows Wright,
Hedrick & Komiyama (Science 2025): a spine's resting brightness, measured
with the same window in every trial of a session, tracks changes in its
size within the session. It is not meant for absolute sizes, for sizes of
spines relative to each other, or for changes across sessions.

Inputs
------

- A run folder with ``experiment_summary.h5`` and ``per_trial_summary.h5``,
  written by GIAnT-Python's raster SILo or by GIAnT-MATLAB.
- The session's ``trial_table.h5``: the registered movies' names (which give
  the baseline files) and the raw files' acquisition trial numbers.
- Optionally, the F0 network's baselines: the folder of
  ``<stem>_BASELINE-80Hz.h5`` files written by ``slap2-f0
  predict-registered`` (or by ``giant silo --f0-ckpt``), and the
  motion-correction folder they were predicted from.
- Optionally, the work folder of a run with the 'gain' baseline mode (N1,
  the default with the network's baseline), whose results files hold the
  solver's per-pixel gains.

Per-trial images
----------------

Every image is a stack ``(trials, rows, cols)`` in the run's consensus
frame:

``mean_ch<c>``
    The run's per-trial mean images (``per_trial_mean_im``), ``<c>`` the
    one-based file channel. The run's activity channel
    (``params/activityChannel``, 1 if the run does not record it; for
    example 2 in some external recordings) includes activity.
``f0_silo_ch<c>``
    The run's own per-trial F0 images, where the run has them
    (``per_trial_F0_im``: raster ``giant silo`` runs make them by default,
    ``--f0-im-trim-s``, as GIAnT-MATLAB's spine-size branch does). Each
    selected pixel's final baseline averaged over the trial's kept frames,
    less 1 s at each end; in a run with the network's baseline (N1) that is
    the network's baseline times the solver's gain, the same quantity as
    ``f0_gain`` but averaged at the analysis rate, with no baseline files
    or work folder needed.
``f0_net``
    The network's baseline averaged over each trial's kept frames: frames
    SiLo discards for motion (from the alignment file's ``recNegErr``) and
    the first and last ``--trim-s`` seconds are left out. Each trial's image
    is resampled into the consensus frame through the run's across-trial
    map (``frame_info/trial_alignment_*``), bilinearly. These images take
    minutes (every trial's baseline is read), so they are cached under a key
    of their inputs and settings; ``giant spine images`` builds only them.
``f0_gain``
    ``f0_net`` times the solver's per-pixel gains (with ``--gain-work-dir``),
    at the selected pixels: the network's baseline as SILo rescaled it. A
    pixel in overlapping subproblems takes the mean of its gains.

Windows and readout
-------------------

Windows are the sources' mean footprints (``sources/spatial/profiles``) and
the run's user ROIs. All images are read out in the same windows: pixels
with a value in every trial used, in every image that covers the field of
view (the mean images and ``f0_net``). ``f0_silo_ch<c>`` and ``f0_gain``
have values only at the pixels SILo fitted, which hold the sources'
footprints but often not all of a user ROI; they are read out in the same
windows, with NaN where they do not cover one, and the command reports how
many windows that leaves without them. For a footprint ``h``
normalized to sum 1 over those pixels and a trial's image ``x``, the size is
``(h . x) / (h . h)``. User ROIs are read out as the mean over their
pixels in the windows, and also as GIAnT-MATLAB's ``user_rois/per_trial_F0``:
the mean over their pixels with a value in that trial, with the share of
such pixels as coverage. The normalized size
is ``log`` of the readout, minus each trial's median over the sources
(bleaching), minus each source's own mean. GIAnT-MATLAB's ``spineTrends``
uses the same readout and normalization. The median is over one set of
sources (``ok``: positive readouts in every trial used, in every image that
covers them); an image with values only at the fitted pixels takes it over
the sources of that set it covers, which is the whole set unless a
footprint reaches past the fitted pixels.

Pixels a trial did not image
----------------------------

SLAP2's online motion correction moves the scan with the tissue. When it
steps between trials (for example by 3 px), a strip at the end of an ROI
falls outside the lit part of the scan (behind the DMD curtain) for the
following trials. Movies registered before GIAnT-Python#66 was fixed hold
valid samples with almost no photons there, so every per-trial image has a
band of values near 0 that looks imaged, and a window reaching into it reads
a size that drops from that trial on. Registration now leaves those samples
out, and the pixels are NaN; the rule below still finds bands in
registrations made before the fix, in either codebase.

Before the windows are set, ``giant spine readout`` finds such bands from
the per-trial mean images: in a trial, pixels below ``--unimaged-frac``
(0.5) of their usual level in every mean channel (their 75th percentile over
trials, so that a band present in most trials still stands out; each trial
first divided by its brightness scale, the 75th percentile of its pixels'
ratios to their usual level, so that a change of the whole field's
brightness does not count), connected to that
trial's pixels without a value or to the frame's border (the scan's edge),
and ``--unimaged-dilate`` (1) pixels around them. These pixels are left out
of every image of that trial, and so out of the common windows; the summary
stores them (``unimaged``) and the report counts them per trial. Requiring
every channel and the connection to the edge keeps activity and real
dimming inside an ROI from being taken for a band. A trial whose band would
cover more than ``--unimaged-max-share`` (0.25) of its imaged pixels gets
nothing left out and is named in the report: a band is a narrow strip
(about 1% of the pixels where it was found), and something that large,
above all together with a change of the field's brightness, cannot be told
apart from a change of the scene in the images alone. ``--unimaged-frac 0``
turns this off.

A source whose window keeps less than ``--min-window`` (0.5) of its
footprint's weight on the pixels read out gets NaN sizes, since it would
measure its surroundings; the summary records each source's share
(``readout/sources/weight_kept``) and the report lists the sources dropped.
To compare with GIAnT-MATLAB's ``spineTrends`` (which has neither rule),
use ``--unimaged-frac 0 --min-window 0``.

Trend tests
-----------

Each image's normalized source sizes go through the tests of GIAnT-MATLAB's
``spineTrends.m`` and ``spineTrendsResid.m``
(:mod:`giant_python.spine.trends`), over the trials in which the image has
values, for the sources in ``ok`` that it covers:

``step``
    For each split of the trials into the first ``k`` and the rest, the t
    statistic of the difference of their means (pooled SD); the source's
    statistic is the largest ``|t|`` over splits, with the split and the
    size of the step.
``brief``
    A change of 1 to ``--max-brief`` (3) consecutive trials that comes
    back: each such run, with trials on both sides in the same block of
    consecutive acquisition numbers (a trial without a number is a block of
    its own; when no trial of the path has a number, the trial table's
    order stands in),
    against the up to 2 trials before it
    and the up to 2 after it, with the noise SD from the median
    trial-to-trial difference away from the run. The run's statistic is
    the smaller of the two t's when they agree in sign; the source's is the
    largest over runs.
``resid`` (beyond the shared trend)
    The trend shared by the sources is the first right singular vector of
    their normalized sizes (signed so that it ends positive). Each source's
    part of it is removed and the step test is run on what is left.

The p-values come from ``--n-perm`` (20000) random orders of each source's
trials (seeded per source with ``--seed``, so a source's step and brief p
do not depend on which other sources are tested; its beyond-trend p does,
through the shared trend), counting a permuted statistic within a
relative 1e-9 of the observed one as a tie: the step at the first or last
split depends only on which trial stands alone, so ties are common there.
q-values come from Benjamini-Hochberg across the tested sources of a path;
the report counts the sources with ``q <= --fdr-q`` (0.1) per test and
direction. ``--n-perm 0`` gives the statistics without p.

Calls and quality columns
-------------------------

A source is *called* when its change beyond the shared trend has
``q <= --fdr-q`` and a relative size of at least ``--min-change`` (10%).
The step and brief tests also see the shared trend, so in a session with a
strong trend most sources pass them; they are shown for context. The calls
of each path's default image are listed in the report: ``f0_gain`` when the
readout has the run's gains, else ``f0_net``, else the run's own F0 or the
activity channel's mean (``primary_image`` in the summary). Two columns
help judge a call:

``structural_d``
    The change beyond its own trend that a structural channel (the run's
    first channel other than the activity channel, usually ``mean_ch2``)
    shows at the same split. A change of a spine's volume shows in both
    channels, a change of the indicator's brightness only in the activity
    channel; a change of focus also shows in both.
``align_px``
    How much the source's window moves between trials beyond the trial's
    overall shift: the spread across trials of the trial map's
    displacement averaged over the window, minus its median over the frame
    (pixels). It is 0 for rigid alignment. A change at a source with a
    large value depends more on the alignment.

These choices follow a validation on one SLAP2 session (39 trials) and a
GFP control with injected events. Within a trial, the measurement noise of
a size is about 0.25%; across a few consecutive trials sizes vary by about
2.5%, and across the session by about 5%, partly together with the
structural channel. With the gains applied (``f0_gain``) the readout took
up about 0.1 of the injected activity and did not follow trial-to-trial
changes of it, while ``f0_net`` read strongly active sources 2-4% small.
Trims of 0 to 2 s gave the same trial means. Patchwise alignment gave less
spread than rigid alignment, and the size difference between the two grew
with ``align_px``.

On GIAnT-MATLAB's own normalized sizes, the statistics, splits, brief runs
and the shared trend agree with ``spineTrends.m`` and
``spineTrendsResid.m`` at single precision, and the p-values within Monte
Carlo error, except at splits within 3 trials of an end, where MATLAB's
rounding decided whether a tie counted and its p could be far too small.

Workers
-------

The network's per-trial F0 images (``readout`` and ``images``) and the
trend tests' permutations (``readout``) are done in ``--workers`` worker
processes (default: up to 8, one per CPU; at most 61 on Windows), one
trial or one source per task, started with the BLAS/OpenMP thread
variables at 1 (checked in every worker, with its OpenBLAS thread count
where that can be read). The results do not depend on the number of
workers. The workers are started only when
there is work for them: a readout that reuses its cached images and runs
no permutations (``--n-perm 0``) starts none. The F0 progress line of a
trial is printed when the trial is handed to the workers, so with several
workers it runs a few trials ahead of the images that are done. When a
readout fails or is interrupted, the tasks not yet handed to the workers
are cancelled and the readout does not wait for the workers; they end
once the tasks they hold have ended (the one each is at, and up to one
more than there are workers that were already queued for them), and the
command exits when they have.

The workers are spawned processes. From Python,
:func:`~giant_python.spine.pipeline.make_spine_summary` starts them only
when ``workers`` is given and more than 1 (the commands ask for the
default number); a script that calls it so must do it under ``if __name__
== "__main__":``, as each worker imports the script's module.
``workers=1`` (``--workers 1``) runs everything in the calling process and
starts nothing. So does any number of workers in a daemonic process, such
as a ``multiprocessing.Pool`` worker, which cannot start processes, and,
after a warning, where the workers cannot be started.

The output
----------

``giant spine readout`` writes ``spine_summary_<key>.h5`` into
``--out-dir``. The key covers the inputs' identities and the settings
(including those of the trend tests), so a rerun with unchanged inputs
reuses the file; the network images' cache does not depend on the trend
settings. It holds, per path, the images, the windows (sparse), the
readouts, the normalized sizes, their trend tests, each source's
per-trial activity in the activity channel (mean ``dF_ls`` and event
frames, to check whether activity moves the readout), which file channel
that is (``activity_channel``), and the acquisition trial numbers. See
:mod:`giant_python.spine.product` for the layout.

Example::

    giant spine readout RUN_DIR --table trial_table.h5 \
        --baseline-dir baselines --moco-dir motion_correction \
        --gain-work-dir RUN_DIR/silo --out-dir spine

Viewing and marking
-------------------

``giant spine view SUMMARY [SUMMARY ...] --marks spine_marks.csv`` serves a
page on http://127.0.0.1:8790 (``--port``) for one or more summaries of a
session, given as files or as ``NAME=FILE``. The page shows:

- the field: any per-trial image, bleach-normalized (each trial divided by
  its median), one trial or the mean of trials; its change against the mean
  of trials or the previous trial (trials blurred by 0.7 px, blue dimmer,
  red brighter, at the mean the last block of consecutive acquisitions
  against the earlier ones); or the run's activity image. Sources are
  rings coloured by their mark; a click selects one;
- the selected source's window (footprint weights, with contours at 50%
  and 10% of the peak and the pixels left out hatched) and its crops in
  every trial, as images or as changes;
- its size over the trials in every image, with the 10-90% band of all
  sources, its part of the shared trend and, with several summaries, the
  nearest source of the next one; and its activity per trial;
- a sortable table of the trend tests of the image chosen under "Sizes"
  (the summary's default image at first), with the calls, the structural
  channel's change at the same split and the window motion, sorted by
  calls first.

Keys: left and right move between trials, ``a`` shows the mean, ``n`` and
``p`` step through the sources in the table's order, ``r`` switches to the
next summary at the same path, trial and nearest source, and ``g``, ``s``,
``u``, ``x`` and ``c`` mark the source as Growing, Shrinking, Unsure or Not
a spine, or clear its mark. Marks are written at once to the CSV (columns
Path, Source, Label, Note, Row0, Col0, Updated, as GIAnT-MATLAB's
``spineViewer``). A mark belongs to its position in the consensus frame and
attaches to the nearest source within 2.5 px, so marks made on one run
show on every run of the session. A summary that changes on disk is read
again on the page's next request.

``giant spine export-html SUMMARY --out page.html`` writes the same page
with the data embedded, for reading without the data or the server (under
16 MB for a typical session). It holds the sources' sizes, tests and marks
(``--marks``, read only), the field's mean of trials in every image, and
the crops of the marked sources and of ``--top`` (30) more per path, the
calls first and then the smallest q (or of ``--sources``), in the F0 images
(``--crop-images``).
