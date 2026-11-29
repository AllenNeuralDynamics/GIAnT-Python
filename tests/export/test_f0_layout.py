"""The raster layout files of the F0 network's simulator."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from giant_python.export.f0_layout import (
    HEIGHT_BINS,
    SPLIT_BINS,
    export_layouts,
    layout_path,
    pulse_statistics,
    read_layout,
    reference_frames,
    slot_statistics,
)
from giant_python.io.hdf5 import save_struct_h5
from giant_python.io.slap2_raster import INVALID_SAMPLE, read_raster_samples
from giant_python.registration import multiroi
from giant_python.registration.stats.gain import next_slots

from ..registration.synthetic import make_layout, online_offsets
from ..registration.synthetic import write_recording

MOVIE = "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"


def _table(tmp_path: Path, dat: Path, last: float = 3000.0) -> Path:
    """A one-trial trial table of the recording ``dat``."""
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[1.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0]]),
                "last_line": np.array([[last]]),
            },
        },
    )
    return table


@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    """A registered synthetic trial (moving scene, some invalid samples):
    the layout, its trial table and its output folder."""
    from giant_python.pipeline.register import register_multiroi

    root = tmp_path_factory.mktemp("layout")
    layout = make_layout(root / "synthetic_DMD1-TRIAL000001.dat", 1400)
    write_recording(layout, invalid=0.02)
    table = _table(root, Path(layout.files[0]))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(multiroi, "raster_layout", lambda path: layout)
        register_multiroi(
            table,
            {"maxshift": 5},
            execution={"device": "cpu", "max_workers": 1},
            stats=False,
        )
    return layout, table, root


@pytest.fixture
def patched(registered, monkeypatch):
    """The recording's layout, read by the exporter."""
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: registered[0])
    return registered


def _movie(path: Path, n_channels: int) -> np.ndarray:
    """A registered movie as ``(channels, frames, rows, cols)``."""
    with h5py.File(path, "r") as f:
        pages = f[next(iter(f.keys()))][()]
    pages = pages.reshape(-1, n_channels, *pages.shape[1:])
    return np.swapaxes(pages, -1, -2).transpose(1, 0, 2, 3)


def test_file_reproduces_the_registered_movie(patched, tmp_path):
    """Frames formed from the file and the raw samples of its slots are
    registration's, missing pixels included."""
    layout, table, root = patched
    out = tmp_path / "layouts"
    res = export_layouts(table, out)
    assert [r["error"] for r in res] == [None]
    lay = read_layout(out / "E1T1DMD1_F0LAYOUT.h5")
    at = lay["attrs"]
    assert at["path"] == 1 and at["trial"] == 1 and not at["compensated"]
    assert at["lines_per_cycle"] == layout.lines_per_cycle
    assert at["margin"] == 5
    c0, n = at["cycle0"], at["n_cycles"]
    raw = read_raster_samples(
        layout, (c0, c0 + n), mask_unlit=at["unlit_masked"]
    )
    samples = raw[:, lay["slots/index"]]
    movie = _movie(root / "motion_correction" / MOVIE, at["num_channels"])
    assert movie.shape[1] == lay["frames/lines"].size
    frames = np.r_[0, 1, 7, 40, movie.shape[1] - 1]
    got = reference_frames(lay, samples, frames)
    want = movie[:, frames]
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.isfinite(want).mean() > 0.2
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-4, equal_nan=True)


def test_slots_and_their_statistics(patched, tmp_path):
    """The file's slots are the window's, with their means and zeros."""
    layout, table, _ = patched
    export_layouts(table, tmp_path)
    lay = read_layout(tmp_path / "E1T1DMD1_F0LAYOUT.h5")
    at = lay["attrs"]
    idx = lay["slots/index"]
    # every slot of the raster block is in the window (one plane)
    assert idx.size == layout.slot_line.size
    assert np.array_equal(lay["slots/line"], layout.slot_line[idx])
    rows = (layout.slot_pixel[idx] - 1) // layout.n_cols - at["window_row0"]
    cols = (layout.slot_pixel[idx] - 1) % layout.n_cols - at["window_col0"]
    assert np.array_equal(lay["pixels/row"][lay["slots/pixel"]], rows)
    assert np.array_equal(lay["pixels/col"][lay["slots/pixel"]], cols)
    nxt = lay["slots/next"]
    has = nxt >= 0
    # the synthetic lines visit their pixels in random order: only some
    # consecutive samples are neighbouring pixels and share pulses
    assert 0 < has.sum() < 0.5 * has.size
    step_r = np.abs(rows[nxt[has]] - rows[has])
    step_c = np.abs(cols[nxt[has]] - cols[has])
    assert step_r.max() <= 1 and step_c.max() <= 1
    assert np.array_equal(lay["slots/line"][nxt[has]], lay["slots/line"][has])
    assert np.array_equal(
        lay["slots/pos"][nxt[has]], lay["slots/pos"][has] + 1
    )
    c0, n = at["cycle0"], at["n_cycles"]
    raw = read_raster_samples(layout, (c0, c0 + n))[:, idx].astype(float)
    ok = raw != INVALID_SAMPLE
    mean = np.where(ok, raw, 0).sum(2) / ok.sum(2)
    np.testing.assert_allclose(lay["slots/mean"], mean, rtol=1e-6)
    zero = (ok & (raw == 0)).sum(2) / ok.sum(2)
    np.testing.assert_allclose(lay["slots/zero_share"], zero, atol=1e-6)
    np.testing.assert_allclose(lay["slots/valid_share"], ok.mean(2), atol=1e-6)
    assert 0.97 < lay["slots/valid_share"].mean() < 0.99


def test_existing_files_are_kept_and_selection(patched, tmp_path):
    """A second run keeps the file; ``--overwrite`` and the selection."""
    from giant_python.cli import main

    _, table, _ = patched
    args = ["export-f0-layout", str(table), "--out", str(tmp_path)]
    assert main(args) == 0
    out = tmp_path / "E1T1DMD1_F0LAYOUT.h5"
    stamp = out.stat().st_mtime_ns
    assert main(args) == 0
    assert out.stat().st_mtime_ns == stamp
    assert main(args + ["--overwrite"]) == 0
    assert out.stat().st_mtime_ns != stamp
    assert export_layouts(table, tmp_path / "none", trials=[2]) == []
    assert layout_path("a/E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif") == Path(
        "a/E1T1DMD1_F0LAYOUT.h5"
    )
    assert layout_path("a/movie.h5") == Path("a/movie_F0LAYOUT.h5")


def test_missing_alignment_and_old_versions(patched, tmp_path):
    """A trial without its alignment file fails; other versions are
    refused."""
    from giant_python.cli import main

    _, table, _ = patched
    moved = ["--out", str(tmp_path), "--moco", str(tmp_path / "moved")]
    assert main(["export-f0-layout", str(table)] + moved) == 1
    assert not (tmp_path / "E1T1DMD1_F0LAYOUT.h5").exists()
    export_layouts(table, tmp_path)
    out = tmp_path / "E1T1DMD1_F0LAYOUT.h5"
    with h5py.File(out, "r+") as f:
        f.attrs["layout_version"] = 0
    with pytest.raises(ValueError, match="layout version"):
        read_layout(out)


def test_compensated_registrations_are_refused(tmp_path, monkeypatch):
    """A registration that undid the online correction gets no layout."""
    from giant_python.pipeline.register import register_multiroi

    layout = make_layout(tmp_path / "comp_DMD1-TRIAL000001.dat", 500)
    write_recording(layout, seed=6, online=online_offsets(layout.total_lines))
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    table = _table(tmp_path, Path(layout.files[0]), last=2000.0)
    register_multiroi(
        table,
        {"maxshift": 5, "compensate_online": True},
        execution={"device": "cpu", "max_workers": 1},
        stats=False,
    )
    res = export_layouts(table, tmp_path / "out")
    assert len(res) == 1 and "compensateOnline" in res[0]["error"]


def _shared_pulses(rate, nxt, rng, p_split=0.35, k=5.0, theta=22.0):
    """Compound-Poisson samples ``(slots, cycles)`` whose pulses (gamma
    heights) are split with the next slot on the line with probability
    ``p_split``, by a uniform fraction."""
    n_slots, n_cycles = rate.shape
    out = np.zeros((n_slots, n_cycles))
    counts = rng.poisson(rate)
    s, c = np.nonzero(counts)
    s, c = np.repeat(s, counts[s, c]), np.repeat(c, counts[s, c])
    height = rng.gamma(k, theta, s.size)
    split = (rng.random(s.size) < p_split) & (nxt[s] >= 0)
    frac = np.where(split, rng.random(s.size), 1.0)
    np.add.at(out, (s, c), height * frac)
    np.add.at(
        out, (nxt[s[split]], c[split]), height[split] * (1 - frac[split])
    )
    return np.round(out)


def test_pulse_statistics_recover_the_pulses():
    """Heights, split probability and split fractions of simulated shared
    pulses, measured on the dim pairs only."""
    rng = np.random.default_rng(0)
    n_lines, per_line, n_cycles = 40, 30, 4000
    slot_line = np.repeat(np.arange(1, n_lines + 1), per_line)
    slot_pos = np.tile(np.arange(per_line), n_lines)
    nxt = next_slots(slot_line, slot_pos)
    # dim lines and bright lines; only the dim ones should be used
    level = np.where(slot_line <= 30, 0.01, 1.5)
    rate = np.repeat(level[:, None], n_cycles, 1)
    x = _shared_pulses(rate, nxt, rng)
    x[5, :50] = INVALID_SAMPLE
    samples = torch.from_numpy(x.astype(np.int16))[None]
    out = pulse_statistics(samples, nxt)
    single, split = out["height_single"][0], out["height_split"][0]
    assert out["pairs"][0] == 30 * (per_line - 1)
    n1, n2 = single.sum(), split.sum()
    assert n1 + n2 > 6_000
    # only the pulses of each pair's first slot are counted, and 0.35 of
    # them are split into the pair
    assert abs(n2 / (n1 + n2) - 0.35) < 0.02
    heights = np.arange(1, HEIGHT_BINS + 1)
    mean_height = ((single + split) * heights).sum() / (n1 + n2)
    assert abs(mean_height - 5.0 * 22.0) < 3.0
    frac = out["split_fraction"][0]
    assert frac.sum() == n2
    assert np.abs(frac / n2 - 1 / SPLIT_BINS).max() < 0.02
    # isolated pair-cycles: both slots valid, their neighbours zero
    assert 0.9 < out["pair_cycles"][0] / (out["pairs"][0] * n_cycles) < 1.0
    stats = slot_statistics(samples)
    assert abs(stats["valid_share"][0, 5] - (1 - 50 / n_cycles)) < 1e-6
    assert abs(np.nanmean(stats["mean"][0, slot_line <= 30]) - 1.1) < 0.1


def test_pairs_next_to_unseen_samples_are_left_out():
    """A line with a sample that is not a raster slot: a pulse split with
    it would be counted truncated, so the pairs beside the gap are not
    used."""
    rng = np.random.default_rng(2)
    # one line of six samples; the one at position 3 is not a raster slot
    slot_line = np.ones(5, dtype=np.int64)
    slot_pos = np.array([0, 1, 2, 4, 5])
    nxt = next_slots(slot_line, slot_pos)
    assert list(nxt) == [1, 2, -1, 4, -1]
    x = (rng.random((5, 2000)) < 0.02) * 100
    samples = torch.from_numpy(x.astype(np.int16))[None]
    naive = pulse_statistics(samples, nxt)
    assert naive["pairs"][0] == 3
    out = pulse_statistics(samples, nxt, slot_pos == 0, slot_pos == 5)
    # (0, 1) only: the sample after 2 and the one before 4 are unseen
    assert out["pairs"][0] == 1
    alone = x[2] == 0
    assert out["pair_cycles"][0] == alone.sum()
    one = (x[0] > 0) & (x[1] == 0)
    assert out["height_single"][0].sum() == (one & alone).sum()
    both = (x[0] > 0) & (x[1] > 0)
    assert out["height_split"][0].sum() == (both & alone).sum()


def test_layout_file_marks_line_ends(patched, tmp_path):
    """``slots/next`` links consecutive samples of neighbouring pixels, and
    ``slots/line_end`` marks the slots that nothing follows which could
    share a pulse: a line's last sample, or one before a jump."""
    from giant_python.export.f0_layout import sharing_slots

    layout, table, _ = patched
    export_layouts(table, tmp_path)
    lay = read_layout(tmp_path / "E1T1DMD1_F0LAYOUT.h5")
    assert lay["attrs"]["layout_version"] == 2
    idx = lay["slots/index"]
    consecutive = next_slots(layout.slot_line, layout.slot_pos)
    nxt, start, end = sharing_slots(layout)
    row = (layout.slot_pixel - 1) // layout.n_cols
    col = (layout.slot_pixel - 1) % layout.n_cols
    to = np.maximum(consecutive, 0)
    near = (np.abs(row[to] - row) <= 1) & (np.abs(col[to] - col) <= 1)
    assert np.array_equal(nxt >= 0, (consecutive >= 0) & near)
    assert np.array_equal(nxt[nxt >= 0], consecutive[nxt >= 0])
    last = layout.slot_pos == layout.n_per_channel[layout.slot_line - 1] - 1
    assert np.array_equal(end, last | ((consecutive >= 0) & ~near))
    # a slot starts a run when it starts its line or follows a jump
    follows_jump = np.zeros(nxt.size, bool)
    follows_jump[consecutive[(consecutive >= 0) & ~near]] = True
    assert np.array_equal(start, (layout.slot_pos == 0) | follows_jump)
    # the synthetic lines hold raster slots only: every slot is in the file
    assert np.array_equal(lay["slots/line_end"].astype(bool), end[idx])
    assert np.array_equal(lay["slots/next"] < 0, end[idx])


def test_pulses_are_not_measured_across_jumps():
    """A pair whose samples are not neighbouring pixels shares no pulse and
    is not a pair; the slots on either side of the jump are measured as
    the ends of their runs."""
    rng = np.random.default_rng(4)
    n_cycles = 4000
    # one line of 8 samples: pixels 0-3 of a row, then a jump to 20-23
    slot_line = np.ones(8, dtype=np.int64)
    slot_pos = np.arange(8)
    cols = np.array([0, 1, 2, 3, 20, 21, 22, 23])

    class Layout:
        n_cols = 50
        slot_pixel = 5 * 50 + cols + 1
        n_per_channel = np.array([8])

    Layout.slot_line, Layout.slot_pos = slot_line, slot_pos
    from giant_python.export.f0_layout import sharing_slots

    nxt, start, end = sharing_slots(Layout)
    assert list(nxt) == [1, 2, 3, -1, 5, 6, 7, -1]
    assert list(start) == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert list(end) == [False, False, False, True, False, False, False, True]
    # pulses split with probability 0.4 inside each run, none across the jump
    x = _shared_pulses(np.full((8, n_cycles), 0.01), nxt, rng, p_split=0.4)
    samples = torch.from_numpy(x.astype(np.int16))[None]
    out = pulse_statistics(samples, nxt, start, end)
    assert out["pairs"][0] == 6
    n1, n2 = out["height_single"][0].sum(), out["height_split"][0].sum()
    assert abs(n2 / (n1 + n2) - 0.4) < 0.07
    # counting the jump as a pair adds a slot whose pulses are never split
    naive = pulse_statistics(samples, next_slots(slot_line, slot_pos))
    assert naive["pairs"][0] == 7
    m1, m2 = naive["height_single"][0].sum(), naive["height_split"][0].sum()
    assert m2 / (m1 + m2) < n2 / (n1 + n2)


def test_pulse_statistics_without_dim_pairs():
    """Bright pairs, in which pulses coincide, are never used: a recording
    without dim pairs gets empty histograms."""
    rng = np.random.default_rng(1)
    slot_line = np.repeat(np.arange(1, 21), 20)
    slot_pos = np.tile(np.arange(20), 20)
    nxt = next_slots(slot_line, slot_pos)
    # no sharing at all: any split pulse would be a coincidence
    x = _shared_pulses(np.full((400, 500), 0.8), nxt, rng, p_split=0.0)
    out = pulse_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt)
    assert out["pairs"][0] == 0 and out["pair_cycles"][0] == 0
    for key in ("height_single", "height_split", "split_fraction"):
        assert out[key].sum() == 0
    # dim pairs without sharing: almost no pulse is counted as split
    x = _shared_pulses(np.full((400, 4000), 0.005), nxt, rng, p_split=0.0)
    out = pulse_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt)
    n1, n2 = out["height_single"][0].sum(), out["height_split"][0].sum()
    assert out["pairs"][0] == 380 and n1 > 5000 and n2 / (n1 + n2) < 0.01
    rate = (n1 + n2) / out["pair_cycles"][0]
    assert abs(n2 / (n1 + n2) - rate) < 0.004  # the coincidences
    none = pulse_statistics(
        torch.zeros((1, 3, 10), dtype=torch.int16), np.full(3, -1)
    )
    assert none["pairs"][0] == 0 and none["height_single"].sum() == 0
