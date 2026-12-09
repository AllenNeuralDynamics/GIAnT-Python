"""Seeds from HDBSCAN clusters of the recorded events
(peak_method='hdbscan')."""

import json

import numpy as np
import pytest

from giant_python.extraction.raster.plan import PlanParams, plan_path
from giant_python.extraction.raster.seed_clusters import (
    NOISE,
    NOT_CLUSTERED,
    cluster_events,
    cluster_seeds,
    core_distances,
    shape_coordinates,
    shape_features,
    shape_noise,
    signal_variance,
    size_response,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
)
from giant_python.models.params import SiloParams

from .test_raster_silo_stages import fake  # noqa: F401

pytest.importorskip("fast_hdbscan")


def _cloud(rng, centre, n, jitter=0.3):
    """``n`` positions around ``centre``."""
    return np.asarray(centre, float) + rng.normal(0, jitter, (n, 2))


def _events(pos, u, size=1.4, ell=0.0, angle=0.0, sharp=0.3):
    """Events for cluster_seeds at ``pos`` with one shape."""
    n = len(pos)
    m_major = np.full(n, size * np.sqrt((1 + ell) / (1 - ell)))
    m_minor = np.full(n, size * np.sqrt((1 - ell) / (1 + ell)))
    axis = np.tile([np.cos(angle), np.sin(angle)], (n, 1))
    return dict(
        rows=np.arange(n),
        pos=np.asarray(pos, float),
        u=np.broadcast_to(np.asarray(u, float), (n,)).copy(),
        sharp=np.full(n, sharp),
        m_major=m_major,
        m_minor=m_minor,
        axis=axis,
    )


def _join(*parts):
    """One set of events from several."""
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["rows"] = np.arange(len(out["u"]))
    return out


def test_two_close_sources_and_noise_give_two_seeds():
    """Two clouds of events 5 px apart on a background of scattered weak
    events: two seeds at the clouds' weighted centroids, most of the
    background left as noise."""
    rng = np.random.default_rng(0)
    a = _events(_cloud(rng, (20, 20), 30), 9.0)
    b = _events(_cloud(rng, (20, 25), 30), 9.0)
    bg = _events(rng.uniform(2, 58, (80, 2)), 6.0)
    ev = _join(a, b, bg)
    seeds, info = cluster_seeds(
        ev, np.zeros((60, 60)), None, PlanParams(peak_method="hdbscan"), 6.0
    )
    assert len(seeds) == 2
    got = sorted(map(tuple, np.round(seeds[:, 1:3]).astype(int)))
    assert got == [(20, 20), (20, 25)]
    assert np.all(np.isnan(seeds[:, 3]))
    assert np.mean(info["label"][60:] == NOISE) > 0.8
    assert np.allclose(info["weight"][:60], (9.0 / 6.0) ** 2)
    np.testing.assert_allclose(
        info["cluster_weight"].sum(),
        (info["weight"][info["label"] >= 0].sum()),
    )


def test_one_dense_cloud_gives_one_seed():
    """The many heavy events of one bright source stay one cluster."""
    rng = np.random.default_rng(5)
    ev = _events(_cloud(rng, (30, 30), 200, 0.5), rng.uniform(8, 30, 200))
    seeds, _ = cluster_seeds(
        ev, np.zeros((60, 60)), None, PlanParams(peak_method="hdbscan"), 6.0
    )
    assert len(seeds) == 1
    assert np.hypot(seeds[0, 1] - 30, seeds[0, 2] - 30) < 0.2


@pytest.mark.parametrize("selection", ["leaf", "eom"])
def test_tight_cloud_of_events_heavier_than_a_cluster_gives_a_seed(
    selection,
):
    """A bright isolated source: tight events each weighing more than
    min_cluster_size (u 20, weight 11 > 8). fast-hdbscan leaves such events
    as noise; capped in the clustering they are one cluster and one seed
    (it was none)."""
    rng = np.random.default_rng(7)
    ev = _join(
        _events(_cloud(rng, (30, 30), 30, 0.05), 20.0),
        _events(rng.uniform(2, 58, (80, 2)), 6.0),
    )
    p = PlanParams(peak_method="hdbscan", hdbscan_selection=selection)
    seeds, info = cluster_seeds(ev, np.zeros((60, 60)), None, p, 6.0)
    near = np.hypot(seeds[:, 1] - 30, seeds[:, 2] - 30) < 0.5
    assert near.sum() == 1
    assert np.all(info["label"][:30] == info["label"][0]) and (
        info["label"][0] >= 0
    )
    np.testing.assert_allclose(info["weight"][:30], (20.0 / 6.0) ** 2)


def test_weights_count_as_multiplicities():
    """Three events alone are too light a cluster at the cut's strength
    (weight 3 < 4) but not at twice it (weight 12)."""
    rng = np.random.default_rng(1)
    pos = np.vstack(
        [_cloud(rng, (10, 10), 3, 0.2), rng.uniform(0, 60, (40, 2))]
    )
    for u, n_seeds in ((6.0, 0), (12.0, 1)):
        ev = _events(pos, np.r_[np.full(3, u), np.full(40, 6.0)])
        seeds, _ = cluster_seeds(
            ev,
            np.zeros((60, 60)),
            None,
            PlanParams(peak_method="hdbscan"),
            6.0,
        )
        near = np.hypot(seeds[:, 1] - 10, seeds[:, 2] - 10) < 1
        assert near.sum() == n_seeds


def test_shape_statistics_separate_co_located_sources():
    """Two populations at one place, round and elongated: one cluster by
    position, two with the shape statistics (both without the rule against
    seeds closer than seed_merge_px, which would merge their seeds)."""
    rng = np.random.default_rng(2)
    a = _events(_cloud(rng, (30, 30), 40, 0.5), 9.0, size=1.2, ell=0.0)
    b = _events(_cloud(rng, (30, 30), 40, 0.5), 9.0, size=2.0, ell=0.5)
    ev = _join(a, b)
    one, info1 = cluster_seeds(
        ev,
        np.zeros((60, 60)),
        None,
        PlanParams(
            peak_method="hdbscan",
            hdbscan_features="position",
            seed_merge_px=0.0,
        ),
        6.0,
    )
    assert info1["cluster_weight"].size == 1
    two, info = cluster_seeds(
        ev,
        np.zeros((60, 60)),
        None,
        PlanParams(
            peak_method="hdbscan",
            hdbscan_features="shape",
            seed_merge_px=0.0,
        ),
        6.0,
    )
    assert len(one) == 1 and len(two) == 2
    assert info["cluster_weight"].size == 2
    la, lb = info["label"][:40], info["label"][40:]
    assert (
        np.bincount(la[la >= 0]).argmax() != np.bincount(lb[lb >= 0]).argmax()
    )


def test_shape_features_log_size_and_axis_ratio_vector():
    """Shape features: log size and the log axis ratio at twice the axis
    angle, so opposite axes agree; unmeasured shapes are NaN and sit at
    the reference in the coordinates."""
    f = shape_features(
        [2.0, 2.0, np.nan, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
    )
    np.testing.assert_allclose(f[0], [0.5 * np.log(2), np.log(2), 0])
    assert np.allclose(f[0], f[1])
    assert np.isnan(f[2]).all()
    np.testing.assert_allclose(f[3], 0, atol=1e-12)
    x, info = shape_coordinates(f, np.full(4, 9.0))
    assert x.shape == (4, 3) and np.all(np.isfinite(x))
    assert np.allclose(x[2], 0)


def test_ellipticity_scale_does_not_depend_on_the_axes_direction():
    """Turning every axis by one angle leaves the shape distances alone
    (axis ratios 1, 1.2 and 1.5, turned by 22.5 degrees)."""
    ratio = np.r_[1.0, 1.2, 1.5]
    m_major = 1.4 * np.sqrt(ratio)
    m_minor = 1.4 / np.sqrt(ratio)
    dists = []
    for a in (0.0, np.pi / 8):
        axis = np.tile([np.cos(a), np.sin(a)], (3, 1))
        f = shape_features(m_major, m_minor, axis)
        x, _ = shape_coordinates(f, np.full(3, 30.0))
        dists.append(np.linalg.norm(x[:, None] - x[None], axis=-1))
    np.testing.assert_allclose(dists[0], dists[1], atol=1e-12)
    assert dists[0][0, 2] > 0


def test_size_response_is_monotone_and_flattens_for_wide_footprints():
    """The moments of pixel-integrated Gaussians rise with their SD, about
    as fast as it for narrow ones and much slower in the 3.5 px window for
    wide ones."""
    sig, meas, slope = size_response()
    assert np.all(np.diff(meas) >= 0)
    assert np.interp(0.8, sig, slope) > 0.8
    assert np.interp(1.4, sig, slope) == pytest.approx(0.6, abs=0.1)
    assert np.interp(2.0, sig, slope) < 0.4


def test_shape_distance_is_the_overlap_equivalent_offset():
    """Without noise, a difference in log size of two shapes at the
    reference counts as sqrt(2) s / slope px (s the reference size's SD),
    the offset that costs two equal Gaussians the overlap a size ratio
    costs at one place; the axis ratio vector as s / (sqrt(2) slope)."""
    rng = np.random.default_rng(0)
    n = 200
    size = 1.3 * np.exp(rng.normal(0, 0.15, n))
    ratio = np.exp(np.abs(rng.normal(0, 0.3, n)))
    f = shape_features(
        size * np.sqrt(ratio),
        size / np.sqrt(ratio),
        np.tile([1.0, 0.0], (n, 1)),
    )
    # so strong that only the noise's floor shrinks them
    u = np.full(n, 1e6)
    x, info = shape_coordinates(f, u)
    s, slope = info["shape_reference_px"], info["shape_response"]
    k_g, k_v = [
        sd**2 / (sd**2 + shape_noise(u[:1], w)[0])
        for sd, w in zip(info["shape_signal_sd"], ("size", "axes"))
    ]
    g0 = np.median(f[:, 0])
    np.testing.assert_allclose(
        x[:, 0], k_g * np.sqrt(2) * s / slope * (f[:, 0] - g0), rtol=1e-6
    )
    np.testing.assert_allclose(
        x[:, 1],
        k_v * s / (np.sqrt(2) * slope) * (f[:, 1] - f[:, 1].mean()),
        rtol=1e-6,
    )
    sig, meas, _ = size_response()
    assert s == pytest.approx(np.interp(np.exp(g0), meas, sig))
    # a scale of 2 doubles the distances
    x2, _ = shape_coordinates(f, np.full(n, 1e6), 2.0)
    np.testing.assert_allclose(x2, 2 * x)


def test_signal_variance_is_not_biased_by_unequal_noise():
    """Sources' spread under noise that differs between events: about
    right for 1-D and 2-D values, 0 for noise alone."""
    rng = np.random.default_rng(4)
    n = 20000
    nv = rng.uniform(0.2, 3.0, n) ** 2
    for s2 in (0.0, 0.25, 1.0):
        x = rng.normal(0, 1, n) * np.sqrt(s2 + nv)
        assert signal_variance(x, nv) == pytest.approx(s2, abs=0.05)
        v = rng.normal(0, 1, (n, 2)) * np.sqrt(s2 + nv)[:, None]
        assert signal_variance(v, nv, vector=True) == pytest.approx(
            s2, abs=0.05
        )


def test_noisy_shapes_of_one_footprint_collapse_to_the_reference():
    """Events of one footprint whose shapes scatter as SHAPE_NOISE says
    (as on GFP recordings) have no spread of sources: every event sits at
    the reference; a real spread keeps the strong events' shapes and
    shrinks the weak ones' more."""
    rng = np.random.default_rng(1)
    n = 2000
    u = rng.uniform(6, 60, n)
    g = 0.25 + rng.normal(0, 1, n) * np.sqrt(shape_noise(u, "size"))
    v = rng.normal(0, 1, (n, 2)) * np.sqrt(shape_noise(u, "axes"))[:, None]
    x, info = shape_coordinates(np.column_stack([g, v]), u)
    assert np.all(info["shape_signal_sd"] < 0.02)
    assert np.abs(x).max() < 0.1
    # two kinds of sources, log sizes 0.25 apart
    g2 = g + np.where(rng.random(n) < 0.5, -0.125, 0.125)
    x2, info2 = shape_coordinates(np.column_stack([g2, v]), u)
    assert info2["shape_signal_sd"][0] > 0.08
    d = g2 - np.median(g2[u >= 15])
    far = np.abs(d) > 0.05
    k = x2[far, 0] / d[far] / (
        np.sqrt(2) * info2["shape_reference_px"] / info2["shape_response"]
    )
    uf = u[far]
    assert 1 > np.median(k[uf > 40]) > np.median(k[uf < 8]) + 0.05 > 0.5


def test_merged_duplicates_keep_their_labels_and_weights():
    """A cluster whose seed falls within seed_merge_px of a heavier one's
    gives no seed; its events keep its label, the diagnostics agree with
    the labels, and it records the cluster it merged into."""
    rng = np.random.default_rng(2)
    ev = _join(
        _events(_cloud(rng, (30, 30), 40, 0.5), 9.0, size=1.2, ell=0.0),
        _events(_cloud(rng, (30, 30), 30, 0.5), 9.0, size=2.0, ell=0.5),
    )
    p = PlanParams(
        peak_method="hdbscan",
        hdbscan_features="shape",
    )
    seeds, info = cluster_seeds(ev, np.zeros((60, 60)), None, p, 6.0)
    lab = info["label"]
    assert len(seeds) == 1 and info["cluster_seeded"].tolist()[:2] == [
        True,
        False,
    ]
    assert info["cluster_merged_into"].tolist()[:2] == [-1, 0]
    for k in range(info["cluster_weight"].size):
        np.testing.assert_allclose(
            info["cluster_weight"][k], info["weight"][lab == k].sum()
        )
        assert info["cluster_events"][k] == np.count_nonzero(lab == k)
    assert np.count_nonzero(lab == 1) > 0


def test_too_few_events_are_noise():
    """Fewer than two events: no clustering, all noise."""
    lab = cluster_events(np.zeros((1, 2)), np.ones(1), 4, 4)
    assert lab.tolist() == [NOISE]


def test_seeds_skip_soma_and_unimaged_pixels():
    """A cluster in the soma mask or on a pixel without a combined value
    gives no seed."""
    rng = np.random.default_rng(3)
    ev = _join(
        _events(_cloud(rng, (10, 10), 30), 9.0),
        _events(_cloud(rng, (40, 40), 30), 9.0),
        _events(_cloud(rng, (10, 45), 30), 9.0),
    )
    act = np.zeros((60, 60))
    act[38:43, 38:43] = np.nan
    soma = np.zeros((60, 60), bool)
    soma[8:13, 43:48] = True
    seeds, info = cluster_seeds(
        ev, act, soma, PlanParams(peak_method="hdbscan"), 6.0
    )
    assert np.round(seeds[:, 1:3]).astype(int).tolist() == [[10, 10]]
    assert info["cluster_seeded"].sum() == 1
    assert info["cluster_weight"].size >= 3


@pytest.mark.parametrize(
    "name, value",
    [
        ("hdbscan_features", "centroid"),
        ("hdbscan_selection", "best"),
        ("hdbscan_min_cluster_size", 0),
        ("hdbscan_min_samples", 2.5),
        ("hdbscan_min_samples", True),
        # what giant silo-plan --set gives for null, [8], abc, NaN, 1e400
        ("hdbscan_min_cluster_size", None),
        ("hdbscan_min_cluster_size", [8]),
        ("hdbscan_min_cluster_size", "abc"),
        ("hdbscan_min_cluster_size", float("nan")),
        ("hdbscan_min_cluster_size", float("inf")),
        ("hdbscan_min_samples", None),
        # too large to use in the clustering
        ("hdbscan_min_cluster_size", 1e30),
        ("hdbscan_min_samples", 2**60),
        ("hdbscan_shape_scale", -1.0),
        ("hdbscan_shape_scale", float("nan")),
        ("hdbscan_max_core_px", -0.5),
        ("hdbscan_epsilon_px", float("inf")),
    ],
)
def test_bad_cluster_settings_are_refused(name, value):
    """Each clustering setting is checked by the plan and silo settings,
    with a ValueError that names it (wrong types and sizes too large to use
    included)."""
    with pytest.raises(ValueError, match=name):
        PlanParams(peak_method="hdbscan", **{name: value})
    with pytest.raises(ValueError, match=name):
        SiloParams(
            peak_method="hdbscan",
            localization_censor="both",
            localization_censor_scope="recording",
            **{name: value},
        )


def test_hdbscan_needs_the_recording_scope():
    """Clustering needs the recording-scope records of a censor that
    censors; with them the plan stage's settings carry its settings (and
    only then)."""
    with pytest.raises(ValueError, match="recording"):
        SiloParams(peak_method="hdbscan")
    with pytest.raises(ValueError, match="recording"):
        SiloParams(peak_method="hdbscan", localization_censor="both")
    # 'record' censors nothing, so the plan stage does not read the records
    with pytest.raises(ValueError, match="recording"):
        SiloParams(
            peak_method="hdbscan",
            localization_censor="record",
            localization_censor_scope="recording",
        )
    p = SiloParams(
        peak_method="hdbscan",
        localization_censor="both",
        localization_censor_scope="recording",
        hdbscan_features="shape",
    )
    assert p.plan_params().hdbscan_features == "shape"
    assert p.evidence_judge_below is None
    assert p.stage_settings("plan")["hdbscan_features"] == "shape"
    assert "hdbscan_features" not in SiloParams().stage_settings("plan")
    from .test_raster_plan import _synthetic_trials

    with pytest.raises(ValueError, match="recording-scope"):
        plan_path(
            _synthetic_trials(), params=PlanParams(peak_method="hdbscan")
        )


def test_plan_seeds_at_clusters_of_the_recorded_events():
    """Through plan_path: events recorded at the scene's sources in each
    trial's frame give seeds at the default seeding's sources, the close
    pair included, and the censor table carries each event's cluster."""
    from giant_python.extraction.raster.censor_recording import (
        pooled_thresholds,
    )

    from .test_censor_recording import _events as rec_events
    from .test_raster_plan import SHIFTS, SOURCES, _synthetic_trials

    trials = _synthetic_trials()
    shape = trials[0].act_im.shape
    rng = np.random.default_rng(4)
    records = []
    for t in range(5):
        pos = np.vstack(
            [_cloud(rng, s + SHIFTS[t], 8, 0.25) for s in SOURCES]
            + [rng.uniform([8, 8], [56, 76], (30, 2))]
        )
        u = np.r_[rng.uniform(8, 10, 8 * len(SOURCES)), np.full(30, 6.0)]
        m = np.full(len(u), 1.4)
        rec = rec_events(pos[:, 0], pos[:, 1], u, m, m - 0.02)
        rec["weight"] = np.full(shape, 0.01, np.float32)
        records.append(rec)
    lp = RasterLocalizationParams(censor="both", censor_scope="recording")
    censor = dict(
        records=records, pooled=pooled_thresholds(records, lp), params=lp
    )
    ref = plan_path(trials, params=PlanParams(peak_th=12.0))
    details = {}
    plan = plan_path(
        trials,
        params=PlanParams(peak_method="hdbscan"),
        censor=censor,
        details=details,
    )
    got = np.column_stack([plan.source_rows, plan.source_cols])
    want = np.column_stack([ref.source_rows, ref.source_cols])
    assert len(got) == len(SOURCES) == len(want)
    d = np.hypot(*(got[:, None, :] - want[None, :, :]).transpose(2, 0, 1))
    assert d.min(1).max() <= 1.0
    table = details["censor"]
    lab = table["cluster"]
    assert lab.shape == table["u"].shape
    n_clusters = details["seed_info"]["hdbscan_clusters"]
    assert set(np.unique(lab)) <= set(range(n_clusters)) | {
        NOISE,
        NOT_CLUSTERED,
    }
    assert details["seed_info"]["hdbscan_seeded"] == len(SOURCES)


def _records_at_the_sources(s, rng):
    """Replace each kept trial-path's (empty) record of the stage tests'
    fake localization with clouds of point-like events at its sources (the
    trial's shift applied) and a few scattered ones, bound to its
    localization file."""
    import h5py

    from giant_python.pipeline.silo import maxima_record_path

    from .test_censor_recording import _events as rec_events
    from .test_raster_silo_stages import H, SHIFTS, SOURCES, W

    for d in range(s.n_paths):
        for t in np.flatnonzero(s.keep[d]):
            f = s.localize_file(d, int(t))
            with h5py.File(f, "r") as h:
                made = h.attrs["settings_hash"]
            pos = np.vstack(
                [
                    _cloud(rng, src + np.asarray(SHIFTS[int(t)]), 10, 0.3)
                    for src in SOURCES
                ]
                + [rng.uniform([2, 2], [H - 2, W - 2], (6, 2))]
            )
            n = len(pos)
            m = rng.normal(1.40, 0.03, n)
            rec = rec_events(
                pos[:, 0], pos[:, 1], rng.uniform(8, 14, n), m, m - 0.02
            )
            rec.update(
                frame=rng.integers(0, 200, n).astype(np.int32),
                weight=np.full((H, W), 0.01, np.float32),
                scope=np.asarray("recording"),
                cut=np.asarray(6.0),
                sd_u=np.asarray(1.0),
                settings_hash=np.asarray(made),
            )
            np.savez(maxima_record_path(f), **rec)


def test_stages_run_with_cluster_seeding(tmp_path, fake):  # noqa: F811
    """localize -> plan -> prepare -> solve -> collect with
    peak_method='hdbscan' on the stage tests' session, with records of
    events at its sources: the plans store the clustering's settings, their
    censor tables the clusters and seeds at the sources, and the HDBSCAN
    sources come out of collect."""
    import h5py
    from dataclasses import replace

    from giant_python.pipeline import silo, silo_collect, silo_solve
    from giant_python.pipeline.silo_session import SiloSession

    from scipy.spatial import cKDTree

    from .test_raster_silo_stages import EX, PARAMS, SOURCES, make_session

    s = SiloSession.open(make_session(tmp_path))
    p = replace(
        PARAMS,
        localization_censor="both",
        localization_censor_scope="recording",
        peak_method="hdbscan",
    )
    silo.localize(s, p, EX)
    _records_at_the_sources(s, np.random.default_rng(5))
    silo.plan(s, p, EX)
    n_plan = []
    for d in range(s.n_paths):
        with h5py.File(s.plan_file(d), "r") as h:
            stored = json.loads(h.attrs["params"])
            assert stored["peak_method"] == "hdbscan"
            assert stored["hdbscan_features"] == "shape"
            cluster = h["censor/cluster"][()]
            assert np.unique(cluster[cluster >= 0]).size >= 4
            got = np.column_stack(
                [h["sources/rows"][()], h["sources/cols"][()]]
            )
            n_plan.append(len(got))
        # one source at each of the session's (the consensus frame is
        # trial 1's, without a shift)
        assert len(got) == len(SOURCES)
        d_px, _ = cKDTree(got).query(SOURCES)
        assert d_px.max() <= 1.0
    assert n_plan == [len(SOURCES)] * s.n_paths
    silo.prepare(s, p, EX)
    for job in silo_solve.dispatch(s, p, 1, EX):
        silo_solve.solve_job(job, execution=EX)
    silo_collect.collect(s, p, EX)
    with h5py.File(s.out_dir / "experiment_summary.h5", "r") as h:
        for d in range(s.n_paths):
            g = h[f"Path{d + 1}/sources"]
            # the plan's four sources, with traces
            assert g["temporal/dF_ls"].shape[-1] == len(SOURCES)
            assert np.isfinite(g["temporal/dF_ls"][()]).any()


def test_whole_number_sizes_are_accepted():
    """Sizes given as whole floats (JSON's 8.0) or numpy integers are
    stored as ints."""
    p = PlanParams(
        peak_method="hdbscan",
        hdbscan_min_cluster_size=8.0,
        hdbscan_min_samples=np.int64(4),
    )
    assert p.hdbscan_min_cluster_size == 8 and p.hdbscan_min_samples == 4
    assert type(p.hdbscan_min_cluster_size) is int
    assert type(p.hdbscan_min_samples) is int


def test_plans_with_the_first_shape_statistics_are_refused():
    """A plan file whose HDBSCAN seeding used the first version's shape
    statistics (``hdbscan_shape_px``) is refused when read, so its seeds
    are not taken for those of ``hdbscan_shape_scale`` with the same
    ``hdbscan_features``; today's plans read back."""
    from dataclasses import asdict

    from giant_python.extraction.raster.plan import _saved_params

    p = PlanParams(peak_method="hdbscan")
    saved = asdict(p)
    assert PlanParams(**_saved_params(json.dumps(saved))) == p
    old = {k: v for k, v in saved.items() if k != "hdbscan_shape_scale"}
    old["hdbscan_shape_px"] = 0.5
    with pytest.raises(ValueError, match="hdbscan_shape_px"):
        _saved_params(json.dumps(old))


def test_core_distances_reach_the_needed_weight():
    """Each event's distance to the nearest events (itself first) whose
    weights add up to the need; infinite for all events when the path's
    whole weight is short of it (returned without querying every pair)."""
    pos = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 3.0], [0.0, 7.0]])
    w = np.array([1.0, 2.0, 1.0, 1.0])
    np.testing.assert_allclose(
        core_distances(pos, w, 3.0), [1.0, 1.0, 2.0, 6.0]
    )
    assert np.all(np.isinf(core_distances(pos, w, 5.5)))
    many = core_distances(np.zeros((1000, 2)), np.ones(1000), 2e5)
    assert np.all(np.isinf(many))
    assert core_distances(np.zeros((0, 2)), np.zeros(0), 3.0).size == 0
