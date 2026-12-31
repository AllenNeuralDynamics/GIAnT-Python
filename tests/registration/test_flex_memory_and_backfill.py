"""Memory release, adaptive chunking, and automatic REGSTATS backfill tests."""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import h5py
import numpy as np
import pytest
import torch

from giant_python.io.hdf5 import save_struct_h5
from giant_python.io.slap2_raster import RasterLayout, read_raster_samples
from giant_python.pipeline import reg_stats, register
from giant_python.registration import multiroi
from giant_python.registration.depth import ReferenceStack
from giant_python.registration.frames import FrameFormer, PixelFormer
from giant_python.registration.growth import FrameCache
from giant_python.registration.sources import make_source
from giant_python.registration.stats import new_accumulator, read_stats, stats_path
from giant_python.registration.stats.accumulate import GEO_CHUNK, _device_geo_chunk
from giant_python.registration.stats.worker import FAILED, THREADED, StatsWorker

from .synthetic import make_layout, write_recording

MOVIE = "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
ADATA = "E1T1DMD1_ALIGNMENTDATA.h5"
REGSTATS = "E1T1DMD1_REGSTATS-80Hz.h5"


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> RasterLayout:
    """Create a synthetic raster recording for memory and backfill tests.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory scoped to the module.

    Returns
    -------
    RasterLayout
        Layout of the written synthetic recording.
    """
    path = tmp_path_factory.mktemp("flex") / "synthetic_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=1400, seed=11)
    write_recording(layout, seed=12, invalid=0.0)
    return layout


def _sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of ``path``.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_trial_table(layout: RasterLayout, savedr: Path) -> Path:
    """Write a single-trial MATLAB-layout trial table.

    Parameters
    ----------
    layout : RasterLayout
        Recording layout whose file is referenced by the table.
    savedr : Path
        Output root directory written into ``savedr``.

    Returns
    -------
    Path
        Path to the created ``trial_table.h5`` file.
    """
    dat = Path(layout.files[0])
    table = savedr / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(savedr),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[1.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0]]),
                "last_line": np.array([[3000.0]]),
            },
        },
    )
    return table


def test_release_samples_clears_buffer_with_identical_outputs(
    recording: RasterLayout,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``release_samples`` frees raw samples with bit-identical outputs."""
    monkeypatch.setattr(multiroi, "raster_layout", lambda _path: recording)
    params = multiroi.MultiRoiRegistrationParams(
        maxshift=6,
        schedule="grow",
        save_tif=False,
    )

    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    with monkeypatch.context() as m:
        m.setattr(FrameFormer, "release_samples", lambda _self: None)
        multiroi.register_trial(
            recording.files[0],
            1,
            3000,
            keep_dir / MOVIE,
            keep_dir / ADATA,
            params,
            stats=True,
        )

    captured: list[FrameFormer] = []
    orig_open = multiroi.open_trial

    def tracking_open(
        dat_path: str | Path,
        first_line: float,
        last_line: float,
        reg_params: multiroi.MultiRoiRegistrationParams,
        device: str | torch.device,
        mask_unlit: bool = True,
        layout: RasterLayout | None = None,
    ) -> tuple[RasterLayout, FrameFormer, np.ndarray, np.ndarray, int]:
        """Record each created ``FrameFormer`` from ``open_trial``.

        Returns
        -------
        tuple
            Same 5-tuple returned by :func:`giant_python.registration.multiroi.open_trial`.
        """
        out = orig_open(
            dat_path,
            first_line,
            last_line,
            reg_params,
            device,
            mask_unlit,
            layout=layout,
        )
        captured.append(out[1])
        return out

    monkeypatch.setattr(multiroi, "open_trial", tracking_open)
    rel_dir = tmp_path / "released"
    rel_dir.mkdir()
    multiroi.register_trial(
        recording.files[0],
        1,
        3000,
        rel_dir / MOVIE,
        rel_dir / ADATA,
        params,
        stats=True,
    )

    assert len(captured) == 1
    assert captured[0]._samples is None
    with pytest.raises(RuntimeError, match="raw samples have been released"):
        captured[0].frames([100], 20)

    samples = read_raster_samples(recording, (0, 60))
    pf = PixelFormer(recording, samples, 0)
    pf.release_samples()
    assert pf._samples is None
    with pytest.raises(RuntimeError, match="raw samples have been released"):
        list(pf.pixel_sums([40], 10))

    with h5py.File(keep_dir / MOVIE) as fk, h5py.File(rel_dir / MOVIE) as fr:
        np.testing.assert_array_equal(fr["data"][()], fk["data"][()])

    with h5py.File(keep_dir / ADATA) as fk, h5py.File(rel_dir / ADATA) as fr:
        for key in ("DSframes", "motionDSr", "motionDSc", "meanIM", "recNegErr"):
            np.testing.assert_array_equal(fr[key][()], fk[key][()], err_msg=key)
        np.testing.assert_array_equal(
            fr["slap2/varFacDS"][()],
            fk["slap2/varFacDS"][()],
        )

    stats_keep = read_stats(stats_path(keep_dir / MOVIE))
    stats_rel = read_stats(stats_path(rel_dir / MOVIE))
    for grp in ("maps", "svd", "gain"):
        assert stats_rel[grp].keys() == stats_keep[grp].keys()
        for key in stats_keep[grp]:
            np.testing.assert_array_equal(
                stats_rel[grp][key],
                stats_keep[grp][key],
                err_msg=f"{grp}/{key}",
            )

    captured.clear()
    standalone_out = tmp_path / "standalone_regstats.h5"
    reg_stats.trial_stats(
        recording.files[0],
        1,
        3000,
        rel_dir / MOVIE,
        rel_dir / ADATA,
        standalone_out,
        device="cpu",
    )
    assert len(captured) == 1
    assert captured[0]._samples is None


def test_stats_worker_wait_setup_never_deadlocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``StatsWorker.wait_setup`` unblocks on threaded setup, failure, and cancel."""
    monkeypatch.setitem(THREADED, "cpu", True)
    gate = threading.Event()
    order: list[str] = []

    def gated_setup() -> None:
        """Wait for ``gate`` on the worker thread before finishing setup."""
        gate.wait(timeout=5.0)
        order.append("setup_done")

    threaded = StatsWorker(gated_setup, device="cpu")  # type: ignore[arg-type]
    gate.set()
    threaded.wait_setup()
    order.append("after_wait")
    assert order == ["setup_done", "after_wait"]
    threaded.cancel()

    def broken_setup() -> NoReturn:
        """Raise during setup to exercise failure handling.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("setup failure")

    worker = StatsWorker(broken_setup, device="cpu")
    worker.wait_setup()
    assert worker.failed
    assert worker.finish().result() is FAILED

    cancelled = StatsWorker(broken_setup, device="cpu")
    cancelled.cancel()
    cancelled.wait_setup()


def test_device_geo_chunk_and_frame_cache_limits(
    recording: RasterLayout,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``_device_geo_chunk`` and ``FrameCache`` adapt to GPU VRAM."""
    assert _device_geo_chunk(torch.device("cpu")) == 32

    gib = 2**30
    props: dict[str, int] = {"bytes": int(14.57 * gib)}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(total_memory=props["bytes"]),
    )

    assert _device_geo_chunk(torch.device("cuda:0")) == 32
    props["bytes"] = 20 * gib - 1
    assert _device_geo_chunk(torch.device("cuda:0")) == 32
    props["bytes"] = 20 * gib
    assert _device_geo_chunk(torch.device("cuda:0")) == GEO_CHUNK["cuda"] == 64
    props["bytes"] = 24 * gib
    assert _device_geo_chunk(torch.device("cuda:0")) == 64

    samples = read_raster_samples(recording, (0, 200))
    former = FrameFormer(recording, samples, 0)
    dt = (1.0 / recording.line_period_s) / 80.0
    dtk = int(np.ceil(dt))
    init, ds = multiroi.frame_times(1.0, 800.0, dt, 10)
    source = make_source(recording, former, 1.0, 800.0, init, ds, dtk, False)

    acc_default = new_accumulator(source, ds, 4, recording.num_channels)
    assert acc_default.geo_chunk == 32
    acc_custom = type(acc_default)(
        acc_default.geo,
        acc_default.gains,
        recording.num_channels,
        geo_chunk=16,
    )
    assert acc_custom.geo_chunk == 16

    cache_default = FrameCache(source, ds)
    assert cache_default.values.device.type == "cpu"
    cache_tiny = FrameCache(source, ds, max_device_bytes=1.0)
    assert cache_tiny.values.device.type == "cpu"
    torch.testing.assert_close(cache_default.values, cache_tiny.values, equal_nan=True)


def test_register_multiroi_backfills_dropped_and_reused_regstats(
    recording: RasterLayout,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backfill ``REGSTATS`` on worker drop or reused trial without re-registering."""
    monkeypatch.setattr(multiroi, "raster_layout", lambda _path: recording)
    table = _write_trial_table(recording, tmp_path)

    reg_calls = 0
    orig_register_trial = multiroi.register_trial

    def counting_register_trial(
        dat_path: str | Path,
        first_line: float,
        last_line: float,
        movie_path: str | Path,
        adata_path: str | Path,
        params: multiroi.MultiRoiRegistrationParams | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        stats: bool = True,
        layout: RasterLayout | None = None,
        reference: ReferenceStack | None = None,
    ) -> multiroi.TrialRegistration:
        """Count ``register_trial`` invocations while delegating to it.

        Returns
        -------
        TrialRegistration
            Result of :func:`giant_python.registration.multiroi.register_trial`.
        """
        nonlocal reg_calls
        reg_calls += 1
        return orig_register_trial(
            dat_path,
            first_line,
            last_line,
            movie_path,
            adata_path,
            params,
            device=device,
            dtype=dtype,
            stats=stats,
            layout=layout,
            reference=reference,
        )

    backfill_calls: list[str] = []
    orig_trial_stats = reg_stats.trial_stats

    def counting_trial_stats(
        dat: str | Path,
        first: float,
        last: float,
        movie: str | Path,
        adata: str | Path,
        out: str | Path,
        device: str | torch.device = "cpu",
        table_settings: dict | None = None,
    ) -> dict:
        """Count ``reg_stats.trial_stats`` calls while delegating to it.

        Returns
        -------
        dict
            Computed statistics dictionary from :func:`reg_stats.trial_stats`.
        """
        backfill_calls.append(str(device))
        return orig_trial_stats(
            dat,
            first,
            last,
            movie,
            adata,
            out,
            device=device,
            table_settings=table_settings,
        )

    monkeypatch.setattr(multiroi, "register_trial", counting_register_trial)
    monkeypatch.setattr(reg_stats, "trial_stats", counting_trial_stats)

    dropped_once = False
    orig_write_stats = multiroi.OutputSink._write_stats

    def drop_first_stats(self: multiroi.OutputSink, fields: dict) -> Path | None:
        """Simulate ``StatsWorker`` failing once during registration.

        Returns
        -------
        Path or None
            ``None`` on the first call, else the written temporary stats path.
        """
        nonlocal dropped_once
        if not dropped_once:
            dropped_once = True
            return None
        return orig_write_stats(self, fields)

    monkeypatch.setattr(multiroi.OutputSink, "_write_stats", drop_first_stats)

    run_opts = {
        "params": {"maxshift": 5, "save_tif": False, "schedule": "grow"},
        "execution": {"device": "cpu", "max_workers": 1},
        "stats": True,
    }
    fields = register.register_multiroi(table, **run_opts)
    assert not fields["registration_failed"][0, 0]
    assert reg_calls == 1
    assert backfill_calls == ["cpu"]

    moco = tmp_path / "motion_correction"
    movie_file = moco / MOVIE
    adata_file = moco / ADATA
    stats_file = moco / REGSTATS
    assert stats_file.is_file()
    first_stats = read_stats(stats_file)

    movie_digest = _sha256(movie_file)
    adata_digest = _sha256(adata_file)
    stats_file.unlink()
    assert not stats_file.exists()

    fields_reused = register.register_multiroi(table, **run_opts)
    assert not fields_reused["registration_failed"][0, 0]
    assert reg_calls == 1
    assert backfill_calls == ["cpu", "cpu"]
    assert _sha256(movie_file) == movie_digest
    assert _sha256(adata_file) == adata_digest
    assert stats_file.is_file()

    second_stats = read_stats(stats_file)
    for key in first_stats["maps"]:
        np.testing.assert_array_equal(
            second_stats["maps"][key],
            first_stats["maps"][key],
            err_msg=key,
        )

    # Corrupt existing REGSTATS on disk -> reused run repairs it via backfill
    stats_file.write_bytes(b"corrupt-not-hdf5")
    fields_repaired = register.register_multiroi(table, **run_opts)
    assert not fields_repaired["registration_failed"][0, 0]
    assert reg_calls == 1
    assert backfill_calls == ["cpu", "cpu", "cpu"]
    repaired_stats = read_stats(stats_file)
    np.testing.assert_array_equal(
        repaired_stats["maps"]["mean"],
        first_stats["maps"]["mean"],
    )

    # _cleanup_partial_stats swallows OSError from locked .partial files
    def broken_unlink(_self: Path, missing_ok: bool = False) -> None:
        """Simulate a locked partial file raising PermissionError.

        Raises
        ------
        PermissionError
            Always.
        """
        _ = missing_ok
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", broken_unlink)
    register._cleanup_partial_stats(stats_file)


def test_backfill_missing_stats_cuda_oom_falls_back_to_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Retry on ``device='cpu'`` when CUDA runs out of memory during backfill."""
    movie = tmp_path / MOVIE
    adata = tmp_path / ADATA
    movie.touch()
    adata.touch()
    job = {
        "dat": tmp_path / "raw.dat",
        "first": 1.0,
        "last": 1000.0,
        "movie": movie,
        "adata": adata,
        "device": "cuda:0",
        "stats": True,
    }
    devices_seen: list[str] = []

    def oom_on_cuda(
        _dat: str | Path,
        _first: float,
        _last: float,
        _movie: str | Path,
        _adata: str | Path,
        out: str | Path,
        device: str | torch.device = "cpu",
        _table_settings: dict | None = None,
    ) -> dict:
        """Raise CUDA OOM first, then write the target file on CPU retry.

        Returns
        -------
        dict
            Empty dict on CPU success.

        Raises
        ------
        RuntimeError
            When ``device`` is CUDA.
        """
        devices_seen.append(str(device))
        if str(device).startswith("cuda"):
            raise RuntimeError("CUDA out of memory")
        Path(out).write_bytes(b"ok")
        return {}

    monkeypatch.setattr(reg_stats, "trial_stats", oom_on_cuda)
    register._backfill_missing_stats([job], [{"failed": False, "error": None}])
    assert devices_seen == ["cuda:0", "cpu"]
    assert stats_path(movie).is_file()

    stats_path(movie).unlink()

    def always_oom(*_args: object, **_kwargs: object) -> NoReturn:
        """Fail on both CUDA and CPU to verify warning logging.

        Raises
        ------
        MemoryError
            Always.
        """
        raise MemoryError("out of memory")

    monkeypatch.setattr(reg_stats, "trial_stats", always_oom)
    with caplog.at_level(logging.WARNING):
        register._backfill_missing_stats([job], [{"failed": False, "error": None}])
    assert "CPU fallback failed to backfill summary statistics" in caplog.text
