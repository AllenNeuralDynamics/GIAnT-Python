"""Device memory of registration's statistics: bounded matrices, release on failure, retries."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest
import torch

from giant_python.io.slap2_raster import RasterLayout
from giant_python.models.params import ExecutionOptions
from giant_python.pipeline import register
from giant_python.registration import multiroi
from giant_python.registration.stats import geometry, read_stats, stats_path
from giant_python.registration.stats.geometry import MatrixCache
from giant_python.registration.stats.worker import FAILED, THREADED, StatsWorker

from .synthetic import make_layout, write_recording

MOVIE = "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
ADATA = "E1T1DMD1_ALIGNMENTDATA.h5"


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> RasterLayout:
    """Layout and data file of a 6-second recording (moving scene).

    Returns
    -------
    RasterLayout
        The layout of the written recording.
    """
    path = tmp_path_factory.mktemp("mem") / "synthetic_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=1400)
    write_recording(layout, invalid=0.0)
    return layout


@pytest.fixture
def patched(recording: RasterLayout, monkeypatch: pytest.MonkeyPatch) -> RasterLayout:
    """Patch registration to read the recording's layout.

    Returns
    -------
    RasterLayout
        The recording's layout.
    """
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: recording)
    return recording


def test_matrix_cache_keeps_the_most_recent_within_its_bound() -> None:
    """Least recently used tensors go first; the newest always stays."""
    made: list[str] = []

    def maker(key: str) -> torch.Tensor:
        """Tensor of 100 float32 (400 bytes), noted as made.

        Returns
        -------
        torch.Tensor
            Zeros.
        """
        made.append(key)
        return torch.zeros(100)

    cache = MatrixCache(800)
    a = cache.get(("a",), lambda: maker("a"))
    cache.get(("b",), lambda: maker("b"))
    assert cache.get(("a",), lambda: maker("a")) is a  # a is now the most recent
    cache.get(("c",), lambda: maker("c"))  # over the bound: b goes
    assert len(cache) == 2 and cache.bytes == 800
    cache.get(("a",), lambda: maker("a"))
    cache.get(("b",), lambda: maker("b"))
    assert made == ["a", "b", "c", "b"]

    tiny = MatrixCache(0)
    tiny.get(("a",), lambda: maker("a"))
    kept = tiny.get(("b",), lambda: maker("b"))
    assert len(tiny) == 1 and tiny.bytes == 400
    assert tiny.get(("b",), lambda: maker("b")) is kept


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
        ),
    ],
)
def test_bounded_line_matrices_give_the_same_statistics(
    patched: RasterLayout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Line matrices formed again on every use give the same statistics, bit for bit."""
    layout = patched
    params = multiroi.MultiRoiRegistrationParams(maxshift=6)
    out = {}
    largest = []
    get = MatrixCache.get

    def watched(self: MatrixCache, key: tuple, make: object) -> torch.Tensor:
        """MatrixCache.get, noting how many tensors stay kept.

        Returns
        -------
        torch.Tensor
            As MatrixCache.get.
        """
        m = get(self, key, make)  # type: ignore[arg-type]
        largest.append(len(self))
        return m

    monkeypatch.setattr(MatrixCache, "get", watched)
    default = geometry.CACHE_BYTES
    assert default > 0
    for bound in (default, 0):
        monkeypatch.setattr(geometry, "CACHE_BYTES", bound)
        d = tmp_path / str(bound)
        d.mkdir()
        largest.clear()
        multiroi.register_trial(
            layout.files[0], 1, 3000, d / MOVIE, d / ADATA, params, device=device
        )
        assert largest  # the statistics used the line matrices
        if bound == 0:
            assert max(largest) == 1
        else:
            assert max(largest) > 1
        out[bound] = read_stats(stats_path(d / MOVIE))
    a, b = out[default], out[0]  # the two stored runs (CACHE_BYTES is 0 by now)
    assert a is not b
    for grp in ("maps", "svd", "gain"):
        assert a[grp].keys() == b[grp].keys()
        for k in a[grp]:
            np.testing.assert_array_equal(a[grp][k], b[grp][k], err_msg=f"{grp}/{k}")


class _Breaks:
    """Accumulator whose add fails."""

    def add(self, *args: object) -> NoReturn:
        """Fail as a step short of memory.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("CUDA out of memory (simulated)")


@pytest.mark.parametrize("threaded", [False, True])
def test_failed_statistics_drop_their_accumulator(
    monkeypatch: pytest.MonkeyPatch, threaded: bool
) -> None:
    """A failed step drops the accumulator, in line or on the worker's thread."""
    monkeypatch.setitem(THREADED, "cpu", threaded)
    worker = StatsWorker(_Breaks, device="cpu")  # type: ignore[arg-type]
    worker.wait_setup()
    assert worker._acc is not None
    worker.add(0, [torch.zeros(4)], torch.zeros(4), (0.0, 0.0))
    assert worker.finish().result() is FAILED
    if worker._pool is not None:
        # finish() resolves as soon as failed is set; wait for the failed step's release
        worker._pool.shutdown(wait=True)
    assert worker.failed and worker._acc is None


class _Gated:
    """Accumulator whose add runs until the worker is cancelled."""

    def __init__(self, started: threading.Event, done: list, cancelled: Callable[[], bool]) -> None:
        """Note when add starts and ends; cancelled() tells when to end."""
        self.started, self.done, self.cancelled = started, done, cancelled

    def add(self, *args: object) -> None:
        """Run until the worker is cancelled (at most 5 s), then note the end."""
        self.started.set()
        t0 = time.perf_counter()
        while not self.cancelled() and time.perf_counter() - t0 < 5.0:
            time.sleep(0.005)
        self.done.append("add")


def test_cancel_waits_for_the_running_step_and_drops_the_accumulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After cancel the running step has ended, the queued one never ran, the accumulator is gone.

    The running step ends only once cancel has marked the worker failed, so
    the queued step either is dropped or finds the worker failed: no timing
    decides the outcome.
    """
    monkeypatch.setitem(THREADED, "cpu", True)
    started, done, box = threading.Event(), [], {}
    worker = StatsWorker(
        lambda: _Gated(started, done, lambda: box["worker"].failed),  # type: ignore[arg-type]
        device="cpu",
    )
    box["worker"] = worker
    worker.wait_setup()
    worker.add(0, [torch.zeros(4)], torch.zeros(4), (0.0, 0.0))
    worker.add(1, [torch.zeros(4)], torch.zeros(4), (0.0, 0.0))  # queued: dropped
    assert started.wait(5.0)
    worker.cancel()
    assert done == ["add"]
    assert worker.failed and worker._acc is None


def test_release_empties_the_device_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a stream of their own the statistics give their cached memory back."""
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    worker = StatsWorker(_Breaks, device="cpu")  # type: ignore[arg-type]
    worker._release()
    assert calls == [] and worker._acc is None  # no stream: nothing cached elsewhere
    worker._stream = object()  # type: ignore[assignment]
    worker._release()
    assert calls == [1]


def _outcomes() -> tuple[list[dict], list[dict]]:
    """Jobs and outcomes: OOM with and without statistics, another error, a success.

    Returns
    -------
    jobs, results : list of dict
        As _register_jobs takes and gives them.
    """
    oom = "OutOfMemoryError('CUDA out of memory. Tried to allocate 46.00 MiB')"
    jobs = [
        {
            "dat": Path(f"{n}.dat"),
            "movie": Path(f"{n}.h5"),
            "stats": s,
            "threads": 2,
            "gpu_fraction": 0.4,
        }
        for n, s in (("oom", True), ("oom_nostats", False), ("other", True), ("ok", True))
    ]
    results = [
        {"failed": True, "error": oom},
        {"failed": True, "error": oom},
        {"failed": True, "error": "RuntimeError('broken file')"},
        {"failed": False, "error": None},
    ]
    return jobs, results


def test_out_of_memory_trials_are_registered_again_without_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only trials short of memory with statistics are registered again, without them, alone."""
    again = []
    monkeypatch.setattr(
        register, "_register_job", lambda job: again.append(job) or {"failed": False, "error": None}
    )
    jobs, results = _outcomes()
    out = register._retry_without_stats(jobs, results)
    assert [j["dat"].name for j in again] == ["oom.dat"]
    assert (
        again[0]["stats"] is False
        and again[0]["threads"] is None
        and again[0]["gpu_fraction"] is None
    )
    assert out[0] == {"failed": False, "error": None}
    assert out[1:] == results[1:]
    assert jobs[0]["stats"] is True  # the job itself still asks for statistics (backfilled)


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_one_worker_retries_out_of_memory_on_cuda(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """One process on a GPU also registers trials short of memory again; the CPU does not."""
    jobs, results = _outcomes()
    monkeypatch.setattr(register, "map_trials", lambda func, jobs, n_workers, desc: list(results))
    again = []
    monkeypatch.setattr(
        register, "_register_job", lambda job: again.append(job) or {"failed": False, "error": None}
    )
    out = register._register_jobs(jobs, 1, torch.device(device), ExecutionOptions())
    if device == "cuda":
        assert [j["dat"].name for j in again] == ["oom.dat"]
        assert out[0] == {"failed": False, "error": None}
    else:
        assert again == [] and out == results
