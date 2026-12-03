# GIAnT-Python WMF source-seeding port

All 12 supplied cases reproduce MATLAB’s seed count, order, active-trial counts and deblending flags. The largest distance between corresponding final seeds was **1.42 × 10⁻¹⁴ px**. The trial z-images, the full and half combined images, and all pre-fit seed centroids agree exactly. On the 100 × 160 × 47 real crop, both implementations returned 21 seeds with deblending and 20 with the fit disabled.

**Review first** the `real_crop`, `real_crop_no_deblend`, and `fallback_kernel` rows below, then `test_wmf_seeds_without_complete_overlap_and_prunes_by_mean`. The first two isolate the effect of the residual fit on real data. The fallback kernel creates four residual seeds. The plan test exercises a path with no pixel imaged in every trial. On the test’s aligned arrays, the original MATLAB seeder and SILo pixel-selection rules independently reproduced both Python seeds and the one retained centre at zero-based [25, 32].

## Implementation and commits

The branch is `pr/wmf-seeding`, based on GIAnT-Python `98faf75`. The source is GIAnT-MATLAB `e61873b`, `dependencies/extraction/activityImage/findSourcesWMF.m`. Paths below are relative to the Python worktree.

| MATLAB functions | Python counterparts in `src/giant_python/extraction/raster/wmf.py` |
|---|---|
| `findSourcesWMF` | `find_sources_wmf`, with the main stages in `_trial_images`, `_candidates`, `_keep_candidates`, `_centroids`, and `_finish_seeds` |
| `robustZ`, `robustScale`, `filtNan`, `combineTrials` | `_robust_z`, `_robust_scale`, `_filt_nan`, `_combine_trials` |
| `wmfImage`, `sourceKernel`, `finishKernel`, `peakWidths` | `_wmf_image`, `_source_kernel`, `_finish_kernel`, `_peak_widths` |
| `applyFilt`, `halfNorm` | `_apply_filt`, `_half_norm` |
| `deblend`, `fitSeeds`, `residualFixed`, `ridgeLS`, `design` | `_deblend`, `_fit_seeds`, `_residual_fixed`, `_ridge_ls`, `_design` |
| `nanToZero`, `peakNear` | `_nan_to_zero`, `_peak_near` |

| Local commit | Contents |
|---|---|
| `cee9e22` | Public and internal interfaces, MATLAB fixture reader |
| `982bff9` | MATLAB test properties, four-case compact reference and both fixture generators |
| `24bfb7b` | Regression tests for cubic support, the ridge term and diagonal displacement |
| `979fd88` | Plan routing, small-trial fallback, per-seed diagnostics and coverage tests |
| `67ee432` | Parameters, conditional plan hash, evidence and collection settings checks |
| `f5f6af5` | README and SILo documentation |
| `58201f7` | Numerical port, empty-trial and asymmetric-border regression tests |
| `9f22acb` | Reproducible full checkpoint audit and support for MATLAB empty-array shape attributes |

The branch also carries this report at `docs/wmf_port_report.md`. Its commit can be identified with `git log -1 -- docs/wmf_port_report.md`.

## Reproducing the parity tables

Use the supplied full fixture and the designated environment. The audit runs the public function once per case and observes the arrays returned by its actual stages, including the arguments to the final anchor/coverage check. The production function carries only its normal diagnostics.

```bash
cd /home/driessen2/slap2_processing/giant-pr/wmf-seeding
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
/home/driessen2/slap2_processing/venvs/giant-python/bin/python \
  -m tests.raster.data.compare_matlab_wmf \
  /home/driessen2/slap2_processing/wmf_port/fixtures/matlab_wmf_full.h5
```

MATLAB R2024b independently regenerated the 12 cases with the supplied instrumented-copy generator. All **272** input, output and debug datasets had the same values as the original fixture. Its SHA-256 is `b5ff03b71d598f3da4ff05ed19953037bc346ef24eabc1acf67eba6b4a02f30a`.

Each table entry is **maximum absolute error / maximum pointwise relative error**, rounded to three significant figures. Absolute errors include all finite reference values. Relative errors use finite, nonzero MATLAB values as denominators. Shapes, NaN masks, and positive and negative infinity masks must match exactly. Positions use zero-based coordinates on both sides. The seed summary gives Euclidean displacement. The detailed coordinate arrays give per-coordinate errors. Candidate and retained-peak positions and order, anchors, counts and flags are checked exactly. “n/a” marks the three-trial case, where neither implementation constructs halves.

The coordinate limits were 10⁻⁹ px for centroids and 10⁻⁶ px for fitted and final seeds. Array checks used absolute and relative tolerances of 10⁻¹² for the trial and combined z-images, and 10⁻⁹ for filters and scores. All 248 stored stage and final arrays passed. Every named relative target in the brief also holds pointwise. The largest relative error in the neighbourhood activity statistic `zA` was 1.17 × 10⁻¹¹, from an absolute difference of 1.40 × 10⁻¹⁶ at a MATLAB value of 1.19 × 10⁻⁵. All active-trial counts agree.

| Case | Seeds | Added | Maximum displacement (px) | Seed parity |
|---|---:|---:|---:|---|
| close_pair | 25 | 0 | 7.11e-15 | pass |
| close_pair_no_deblend | 25 | 0 | 0 | pass |
| elongated | 26 | 1 | 7.11e-15 | pass |
| elongated_no_deblend | 25 | 0 | 0 | pass |
| exclude_mask | 23 | 0 | 7.32e-15 | pass |
| fallback_kernel | 32 | 4 | 0 | pass |
| islands_nan | 8 | 0 | 5.02e-15 | pass |
| isolated | 24 | 0 | 7.94e-15 | pass |
| one_trial_and_pairs | 28 | 1 | 7.11e-15 | pass |
| real_crop | 21 | 1 | 1.42e-14 | pass |
| real_crop_no_deblend | 20 | 0 | 0 | pass |
| three_trials | 24 | 0 | 0 | pass |

#### Trial standardization and coverage

| Case | zT | zA | Z | Zh1 | Zh2 |
|---|---:|---:|---:|---:|---:|
| close_pair | 0 / 0 | 2.84e-14 / 1.15e-11 | 0 / 0 | 0 / 0 | 0 / 0 |
| close_pair_no_deblend | 0 / 0 | 2.84e-14 / 1.15e-11 | 0 / 0 | 0 / 0 | 0 / 0 |
| elongated | 0 / 0 | 9.77e-15 / 5.1e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| elongated_no_deblend | 0 / 0 | 9.77e-15 / 5.1e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| exclude_mask | 0 / 0 | 8.88e-15 / 5.77e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| fallback_kernel | 0 / 0 | 1.78e-14 / 1.17e-11 | 0 / 0 | 0 / 0 | 0 / 0 |
| islands_nan | 0 / 0 | 8.88e-15 / 1.58e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| isolated | 0 / 0 | 7.11e-15 / 7.57e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| one_trial_and_pairs | 0 / 0 | 4.97e-14 / 4.61e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| real_crop | 0 / 0 | 8.53e-14 / 9.96e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| real_crop_no_deblend | 0 / 0 | 8.53e-14 / 9.96e-12 | 0 / 0 | 0 / 0 | 0 / 0 |
| three_trials | 0 / 0 | 1.6e-14 / 6.36e-12 | 0 / 0 | n/a | n/a |

#### Matched filters

| Case | K | R | F | Fh1 | Fh2 |
|---|---:|---:|---:|---:|---:|
| close_pair | 5.55e-17 / 7.99e-14 | 1.11e-16 / 1.22e-13 | 7.82e-14 / 3.13e-12 | 9.24e-14 / 7.56e-12 | 7.82e-14 / 3.21e-11 |
| close_pair_no_deblend | 5.55e-17 / 7.99e-14 | 1.11e-16 / 1.22e-13 | 7.82e-14 / 3.13e-12 | 9.24e-14 / 7.56e-12 | 7.82e-14 / 3.21e-11 |
| elongated | 2.78e-17 / 2.1e-15 | 2.78e-17 / 3.02e-14 | 9.24e-14 / 1.65e-12 | 5.68e-14 / 2.46e-12 | 1.07e-14 / 5.88e-12 |
| elongated_no_deblend | 2.78e-17 / 2.1e-15 | 2.78e-17 / 3.02e-14 | 9.24e-14 / 1.65e-12 | 5.68e-14 / 2.46e-12 | 1.07e-14 / 5.88e-12 |
| exclude_mask | 8.33e-17 / 2.43e-14 | 5.55e-17 / 2.66e-13 | 3.2e-14 / 7.53e-12 | 1.24e-14 / 2.41e-11 | 8.88e-15 / 9e-12 |
| fallback_kernel | 8.67e-19 / 1.96e-16 | 2.22e-16 / 1.49e-13 | 8.53e-14 / 4.24e-11 | 3.55e-14 / 5.54e-11 | 1.28e-13 / 6.11e-11 |
| islands_nan | 1.73e-18 / 2.33e-16 | 2.22e-16 / 7.42e-15 | 6.04e-14 / 8.43e-12 | 1.07e-14 / 5.06e-13 | 4.97e-14 / 1.29e-12 |
| isolated | 2.22e-16 / 5.65e-15 | 8.33e-17 / 2.03e-14 | 7.11e-15 / 6.86e-11 | 4.62e-14 / 1.97e-12 | 8.88e-15 / 4.71e-12 |
| one_trial_and_pairs | 2.78e-17 / 1.02e-14 | 2.78e-17 / 4.87e-14 | 1.07e-14 / 2.92e-12 | 7.11e-15 / 3.01e-11 | 5.68e-14 / 3.99e-12 |
| real_crop | 1.11e-16 / 6.93e-15 | 1.11e-16 / 3.9e-15 | 1.42e-14 / 5.03e-13 | 4.97e-14 / 1.83e-12 | 2.13e-14 / 1.25e-12 |
| real_crop_no_deblend | 1.11e-16 / 6.93e-15 | 1.11e-16 / 3.9e-15 | 1.42e-14 / 5.03e-13 | 4.97e-14 / 1.83e-12 | 2.13e-14 / 1.25e-12 |
| three_trials | 5.55e-17 / 1.49e-15 | 1.11e-16 / 2.15e-14 | 3.2e-14 / 7.54e-12 | n/a | n/a |

#### Local maxima and dip

| Case | cand | kept | seeds_centroid |
|---|---:|---:|---:|
| close_pair | 7.82e-14 / 1.79e-15 | 7.82e-14 / 1.79e-15 | 0 / 0 |
| close_pair_no_deblend | 7.82e-14 / 1.79e-15 | 7.82e-14 / 1.79e-15 | 0 / 0 |
| elongated | 8.88e-14 / 4.18e-15 | 8.88e-14 / 4.18e-15 | 0 / 0 |
| elongated_no_deblend | 8.88e-14 / 4.18e-15 | 8.88e-14 / 4.18e-15 | 0 / 0 |
| exclude_mask | 3.2e-14 / 1.81e-15 | 3.2e-14 / 1.81e-15 | 0 / 0 |
| fallback_kernel | 8.53e-14 / 2e-15 | 8.53e-14 / 2e-15 | 0 / 0 |
| islands_nan | 6.04e-14 / 2.75e-15 | 6.04e-14 / 2.75e-15 | 0 / 0 |
| isolated | 7.11e-15 / 5.1e-16 | 7.11e-15 / 5.1e-16 | 0 / 0 |
| one_trial_and_pairs | 1.07e-14 / 6.59e-16 | 1.07e-14 / 6.59e-16 | 0 / 0 |
| real_crop | 1.42e-14 / 6.57e-16 | 1.42e-14 / 6.57e-16 | 0 / 0 |
| real_crop_no_deblend | 1.42e-14 / 6.57e-16 | 1.42e-14 / 6.57e-16 | 0 / 0 |
| three_trials | 3.2e-14 / 1.68e-15 | 3.2e-14 / 1.68e-15 | 0 / 0 |

#### Deblending

| Case | seeds_deblend | v_deblend | anchor | dbg/added |
|---|---:|---:|---:|---:|
| close_pair | 7.11e-15 / 1.18e-16 | 7.82e-14 / 1.79e-15 | 0 / 0 | 0 / 0 |
| close_pair_no_deblend | 0 / 0 | 7.82e-14 / 1.79e-15 | 0 / 0 | 0 / 0 |
| elongated | 7.11e-15 / 1.16e-16 | 8.88e-14 / 4.18e-15 | 0 / 0 | 0 / 0 |
| elongated_no_deblend | 0 / 0 | 8.88e-14 / 4.18e-15 | 0 / 0 | 0 / 0 |
| exclude_mask | 7.11e-15 / 1.21e-16 | 3.2e-14 / 1.81e-15 | 0 / 0 | 0 / 0 |
| fallback_kernel | 0 / 0 | 8.53e-14 / 2e-15 | 0 / 0 | 0 / 0 |
| islands_nan | 3.55e-15 / 1.16e-16 | 6.04e-14 / 2.75e-15 | 0 / 0 | 0 / 0 |
| isolated | 7.11e-15 / 1.2e-16 | 7.11e-15 / 5.1e-16 | 0 / 0 | 0 / 0 |
| one_trial_and_pairs | 7.11e-15 / 1.22e-16 | 1.07e-14 / 6.59e-16 | 0 / 0 | 0 / 0 |
| real_crop | 1.42e-14 / 1.68e-16 | 1.42e-14 / 6.57e-16 | 0 / 0 | 0 / 0 |
| real_crop_no_deblend | 0 / 0 | 1.42e-14 / 6.57e-16 | 0 / 0 | 0 / 0 |
| three_trials | 0 / 0 | 3.2e-14 / 1.68e-15 | 0 / 0 | 0 / 0 |

#### Final outputs

| Case | seeds | value | nTrials | added |
|---|---:|---:|---:|---:|
| close_pair | 7.11e-15 / 1.18e-16 | 7.82e-14 / 1.79e-15 | 0 / 0 | 0 / 0 |
| close_pair_no_deblend | 0 / 0 | 7.82e-14 / 1.79e-15 | 0 / 0 | 0 / 0 |
| elongated | 7.11e-15 / 1.16e-16 | 8.88e-14 / 4.18e-15 | 0 / 0 | 0 / 0 |
| elongated_no_deblend | 0 / 0 | 8.88e-14 / 4.18e-15 | 0 / 0 | 0 / 0 |
| exclude_mask | 7.11e-15 / 1.21e-16 | 3.2e-14 / 1.81e-15 | 0 / 0 | 0 / 0 |
| fallback_kernel | 0 / 0 | 8.53e-14 / 2e-15 | 0 / 0 | 0 / 0 |
| islands_nan | 3.55e-15 / 1.16e-16 | 6.04e-14 / 2.75e-15 | 0 / 0 | 0 / 0 |
| isolated | 7.11e-15 / 1.2e-16 | 7.11e-15 / 5.1e-16 | 0 / 0 | 0 / 0 |
| one_trial_and_pairs | 7.11e-15 / 1.22e-16 | 1.07e-14 / 6.59e-16 | 0 / 0 | 0 / 0 |
| real_crop | 1.42e-14 / 1.68e-16 | 1.42e-14 / 6.57e-16 | 0 / 0 | 0 / 0 |
| real_crop_no_deblend | 0 / 0 | 1.42e-14 / 6.57e-16 | 0 / 0 | 0 / 0 |
| three_trials | 0 / 0 | 3.2e-14 / 1.68e-15 | 0 / 0 | 0 / 0 |

## Direct checks of the local functions

Independent checks fed each stage MATLAB’s own inputs. With the stored filter images, the candidate and retained tables including values were exactly equal. With MATLAB’s full and half combined images, kernel and starting centroids, the largest deblended coordinate error was 7.11 × 10⁻¹⁵ px and the largest score error was 6.22 × 10⁻¹⁴. The table above uses Python’s own upstream results throughout.

Additional MATLAB calls exposed the real crop’s cubic samples, derivative design, ridge solution, initial joint fit and fixed-position residual. The sparse pixel indices, column pointers and row indices matched exactly. The maxima below are absolute errors.

| Local calculation | Maximum absolute difference |
|---|---:|
| Cubic samples including the edge and outside-support NaNs | 5.55e-17 |
| Nonzero sparse design coefficients | 3.89e-16 |
| Ridge coefficients | 5.68e-14 |
| Initial joint fit, positions (px) | 1.78e-15 |
| Initial joint fit, amplitudes | 8.53e-14 |
| Full-image residual | 4.97e-14 |
| Fixed-position half residual | 7.11e-15 |
| Full-filter and half-filter normalization constants | 2.78e-17 and 6.66e-16 |
| Full-data filter applied with half normalization | 7.82e-14 |
| Row and column width estimates | 1.11e-16 |
| Robust scores and scale fallback, asymmetric NaN-aware correlation, kernel finishing, dilation neighbourhood, NaN-to-zero and neighbourhood maximum probes | 0 |

MATLAB also confirmed the kernel-gradient and shift-limit regression examples. For a constant 9 × 9 kernel the three-column design has 117 nonzeros, including a signed derivative of magnitude 2 at the support edge. A source started at zero-based [6, 6] can move to [7.5, 7.5]. The local probe inputs and outputs are under `wmf_port/validation` next to the external copy of this report.

## Conventions and MATLAB behaviours preserved

- **Coordinates and numeric representations.** Python takes `(trials, rows, columns)`, returns zero-based subpixel row/column pairs, and uses one-dimensional score, integer-count and Boolean-flag arrays. The fixture reader restores axes and subtracts one only from positions. It reads the original single-precision trial images as double, matching the generator’s call. The Python entry point checks the stack and mask shapes. Omitted and empty masks both mean no exclusion.
- **Trial scales and coverage.** The MAD divisor is MATLAB’s literal `0.6741891400433162`. Zero MAD falls back to the sample standard deviation, then to unit scale. A flat measured trial scores zero. An all-NaN trial counts in the denominator for the full combined image and is left out before assigning alternating imaged trials to the two halves. A missing fraction equal to `nan_thresh` passes the WMF image cut. Zero trials or wholly missing inputs give empty seeds and empty diagnostic images.
- **Activity near gaps.** `zA` tests activity within one pixel using a zero-padded 3 × 3 maximum. Unmeasured pixels near measurements can inherit a neighbour’s score, and an unmeasured frame-border pixel can inherit zero padding. An entirely empty trial bypasses filtering and stays at negative infinity even at the border. Activity uses a strict score greater than 4. The direct seeder requires two active trials with halves and one otherwise.
- **Kernel and noise.** The empirical patch eligibility test has asymmetric margins. With a 9 × 9 patch, the first eligible zero-based row is 5 and the last is H−7. Flipping the fifth qualifying source in a 50-row test replaces the empirical kernel with the Gaussian fallback. MATLAB confirmed that a diagonal kernel entry changed from 0 to 0.02645609. The patch centroid subtracts the local minimum before weighting. The final seed centroid uses positive Z directly. The kernel’s border median counts corners twice, imposes only half-turn symmetry, and cuts at radius 4.5. A weak signed sum relative to absolute mass triggers the Gaussian fallback. The noise mask uses the actual `strel('disk',3)` neighbourhood, a filled 5 × 5 square in R2024b. An empty noise background gives a unit impulse for R. The exclusion mask applies during seeding, after the shape and noise estimates.
- **Order and dips.** Maxima use zero padding and MATLAB’s column-major encounter order. Equal scores retain that order. A failed dip discards the weaker candidate. The full-data comparison uses its height. Each half estimates its own kernel and whitening filter for this test, requires two finite endpoints, and uses the smaller endpoint. MATLAB’s minimum omits interior NaNs. Bilinear samples at an exact grid position or line use only neighbours with nonzero weights. This refines the brief’s general description of NaN propagation and agrees with the existing MATLAB-verified `interp2_linear`.
- **Residual fit.** A finite deblending threshold triggers a positional refit even when it adds zero seeds. Positive infinity skips that fit, which explains positional differences between the with-fit and no-fit outputs. The half-residual checks normalize the *full-data* filter separately on each half and fit amplitudes at fixed positions. The acceptance floor is `max(wmf_deblend_th, wmf_peak_th)`. The search loop counts rejected proposals against its `max(20, initial seed count)` budget. Each rejected 3 × 3 neighbourhood stays excluded through later refits. A newly fitted candidate needs positive amplitude and at least 1 px separation from every fitted seed.
- **Fit arithmetic.** The sparse design samples the cubic kernel with no extrapolation and zeroes each exterior sample before computing each 0.25 px central difference. The ridge term is 10⁻⁶ times the largest diagonal of the Gram matrix. Both the 0.5 px update limit and the 1.5 px displacement limit apply independently to row and column. The fit preserves MATLAB’s two-argument min/max handling of NaN steps. Reported seed values remain the original detection scores, with the residual maximum for an added seed. A fitted position rounding into a gap returns to its anchor before the final activity and mask tests.
- **Numerical implementation.** The port uses SciPy correlation, FFT and sparse linear algebra, plus the repository’s MATLAB-matched median filter, morphology, round and interpolation helpers. For the short centroid sums it accumulates weights in MATLAB’s column-major sequence. Floating-point correlation and FFT accumulation, cubic sampling, and the sparse solve account for the residual numeric errors reported above. The constants, thresholds, iteration rules and acceptance criteria follow the MATLAB source.

## Plan, settings and evidence decisions

| Question | Implemented behaviour |
|---|---|
| When does the plan use WMF? | After alignment, it counts valid trials with any finite activity pixel. With four or more it passes the entire valid stack and the consensus soma mask to WMF. It rechecks soma at each fitted position using MATLAB rounding. With fewer it uses the existing Gaussian seeder and its configured settings. Supplied seeds continue to bypass automatic seeding. The direct WMF function remains callable on 1–3 trials. |
| Fourth seed column | `[value, row, col, NaN]` for WMF. The measured K is a shared, potentially anisotropic source shape. There is no per-seed Gaussian sigma. `sources_from_seeds` consumes columns 0–2, plan I/O carries all four, and the viewer’s pruned-seed reader consumes the coordinates. |
| Post-seeding coverage | WMF runs even when the ordinary combined activity image has zero all-trial overlap. Rounding and stable duplicate removal proceed as before. Both methods then restrict disks to first-channel **mean-image** missing fraction strictly less than `nan_thresh`. The centre must pass and the selected pixel count must exceed `min_source_pixels` (5 by default). |
| Plan diagnostics | `details["seed_info"]` carries `wmf_fallback` when automatic WMF is requested. On the WMF path it carries `Z`, `F`, `K`, `R`, `value`, `n_trials`, and `added`, with per-seed data following the soma check. The fallback records the existing Gaussian threshold diagnostics. |
| Stage hash | The established `stage_settings("plan")` record includes all three WMF values only for `peak_method="wmf"`. Changing any one changes that plan hash. The legacy default hash, measured at `98faf75` with an empty localization record, is `c8097bb03c1ece9987cd0a5904b474785926cde36403f8b886cb65e862939996`. It survives changing each unused WMF parameter. The corresponding default-WMF hash is `7dfbf3ceeed6f6dc11cda6467ef0098e9c6aab1eea878141fcfb89b665bbfb7c`. |
| Post-extraction evidence | The optional Python evidence test judges every source when WMF is selected, including a path using the Gaussian fallback. It uses the same all-source rule as null-based acceptance. Standalone collection checks the saved method and the three active WMF settings so it applies the correct evidence rule and records the plan’s parameters. |

Two integration differences matter when comparing entire plans. The Python gate uses the brief’s finite-pixel rule, whereas the literal MATLAB test checks for a non-NaN pixel. They agree for the supplied acquisition representation of finite values and NaNs and would differ on a trial containing only infinities and NaNs. The fallback invokes GIAnT-Python’s configured Gaussian implementation, including its local-fit, merge and optional null-acceptance settings. MATLAB’s Gaussian configuration is available via the existing fit and merge settings. Per-trial localization continues to use its existing peak fitter. The WMF thresholds govern the plan stage.

## Tests and runtime

The 15 original MATLAB methods instantiate 17 tests because the few-trial method runs at one, two and three trials. All 17 original instances passed in MATLAB R2024b in 1.45 s of test time. The Python version uses NumPy’s seed 0 throughout and the same noise filter, source shapes, amplitude law and assertions. Every property passed with that first seed. MATLAB’s separate `close_pair` reference uses a different noise draw from its unit test. The unit test resolves the pair and the stored reference leaves it together. Python reproduces both respective outcomes.

| MATLAB property in `tests/raster/test_raster_wmf.py` | Assertion |
|---|---|
| Isolated sources | One seed within 1 px of each source, correct image size and strongest-first values |
| Elongated source | Dip merging gives one central seed with deblending disabled |
| Deblending on an elongated source | Refitted seeds stay on the source and the rest of the grid gains no seed |
| Close pair | One initial seed becomes two and both centres and the grid are recovered |
| Fallback kernel widths | The column-to-row second-moment ratio exceeds 1.5 |
| Unimaged pixels | Permanently missing columns and a half-imaged band exclude seeds while distant sources survive |
| One-trial source | A strong single-trial event is dropped |
| One-trial peak near a neighbour | The transient peak cannot suppress a persistent source |
| Excluded peak near a neighbour | The outside neighbour and grid survive with and without the fit, and no rounded seed lies inside the mask |
| Flat and sparse trials | The filter remains finite on measured pixels and prior seeds are recovered |
| No available background | R is white and F is finite in the imaged window |
| Seed over a gap | Every rounded seed is imaged and the source is recovered nearby |
| Negative surround | The fallback K peaks at its centre and at least 22 of 24 sources are recovered |
| Few trials, parameterized | For 1, 2 and 3 trials the entire strong grid and exactly one elongated source are recovered |
| No imaged pixels | All-NaN and zero-trial stacks give an empty two-column position array |

Four additional cases in that file compare ordered final results and kernel/autocorrelation against the committed MATLAB oracle. Further unit tests pin stable ties, interior-NaN dip handling and finite half endpoints, empty-trial padding and exact coverage equality, and the asymmetric empirical-patch border. `test_raster_wmf_deblend.py` pins the support-edge derivatives and ridge system, and the per-axis shift bound.

The plan tests compare WMF with a direct call on the plan’s aligned images, check mean-image pruning, verify three-trial fallback with and without a fourth blank trial, pin prior Gaussian source positions, and exercise the second soma check on a fitted half-pixel tie. Parameter and dispatch tests cover unknown methods and invalid thresholds, the positive-infinity skip-fit option, propagation to the plan, default and WMF hashes, all-source evidence, standalone collection, and the single-image dispatcher’s instructions for WMF.

| Check | Result |
|---|---|
| WMF properties, four CPU parity cases and focused regressions | 27 passed in 2.20 s |
| Plan, seeding, Gaussian peaks, parameters and seed-acceptance files | 105 passed in 4.77 s |
| `tests/raster`, one process, CPU only | **541 passed, 1 skipped** in 127.86 s. The skipped trial-data test requires CUDA. The 963 warnings include the existing NumPy `fix` deprecation and warnings from alignment, extraction and synthetic pipeline tests. |
| Black, all 13 changed Python files | Clean. The check over all `src tests` finds two pre-existing formatting differences in `tests/raster/test_raster_seed_acceptance.py` and `tests/trial_table/test_build_slap2.py`. Both files are identical to `98faf75`. |
| flake8 | Clean across all `src tests`, with one lint worker |
| interrogate | All 303 entries in changed Python files documented. Project-wide `src` coverage is 2134/2138 (99.8%) with the four existing omissions in `score_tiles.cost`, `PixelReader.__init__`, `SparseMovie.__init__`, and `_HalfSums.__init__`. |

The compact `tests/raster/data/matlab_wmf.h5` is **1,428,407 bytes**. It retains all input pixels and trials, every mask, and final seeds, counts, scores, flags, K and R for `fallback_kernel`, `islands_nan`, `three_trials`, and `real_crop`. It also keeps Z and F for the latter real crop and the synthetic NaN strips. The full real crop includes the 66-pixel soma mask. The separate exclusion-disc case is exercised by the full audit and the masked-neighbour unit property. The compact file is a lossless selection of the original datasets. It can be rebuilt with `python tests/raster/data/make_matlab_wmf_h5.py FULL.h5 COMPACT.h5`. The accompanying `make_matlab_wmf.m` is a byte-for-byte copy of the supplied generator.

### Real-crop timings

| Real crop (100 rows × 160 columns × 47 trials) | Python median (range), s | MATLAB generator, s |
|---|---:|---:|
| Finite deblending threshold, 21 seeds | 0.495 (0.483–0.509) | 0.20 |
| Infinite deblending threshold, 20 seeds | 0.463 (0.448–0.485) | 0.14 |

Python timings measure five calls after one warm-up with inputs already in memory, using NumPy 2.5.5, SciPy 1.18.1 and a four-thread limit. MATLAB timings are the generator’s individual original-function calls after its synthetic cases, capped at eight threads. Both measurements use the full supplied crop on CPU. The measurement excludes startup and HDF5 I/O.

## Next review

Check the split between independently estimated half filters for the dip test and full-kernel, half-normalized filters for residuals. If comparing against stored session plans later, inspect rounding, soma masking, and the strict mean-image coverage test before attributing a missing final source to WMF. Whole-session runtime, seed changes on complete acquisitions, and downstream trace quality remain outside this crop-based validation.
