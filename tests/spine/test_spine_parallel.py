"""Tests of the spine readout's workers (:mod:`giant_python.spine.parallel`).

The tests marked ``processes`` start a few worker processes."""

import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from giant_python.spine import parallel
from giant_python.spine.parallel import (
    LazyPool,
    make_pool,
    n_workers,
    ordered_map,
    stop_pool,
)


def _square(x):
    """A task."""
    if x < 0:
        raise ValueError("negative")
    return x * x


def _made(n, record):
    """``range(n)`` as tasks, recording each task as it is made."""
    for i in range(n):
        record.append(i)
        yield i


@pytest.mark.default_workers
def test_n_workers_defaults_to_up_to_eight_one_per_cpu(monkeypatch):
    """None gives up to 8 workers, one per CPU (the real default, not the
    one the other spine tests use)."""
    assert parallel.DEFAULT_WORKERS == 8
    real = max(1, min(8, os.cpu_count() or 1))
    assert n_workers(None) == real and LazyPool().max_workers == real
    for cpus, want in ((64, 8), (3, 3), (1, 1), (None, 1)):
        monkeypatch.setattr(parallel.os, "cpu_count", lambda c=cpus: c)
        assert n_workers(None) == want


def test_n_workers_takes_numbers_and_checks_them(monkeypatch):
    """A number is taken as by ``int`` (at least 1, as the readout's
    threads did); anything else is refused with a clear error; Windows
    takes at most 61."""
    assert n_workers(3) == 3 and n_workers(0) == 1 and n_workers(-2) == 1
    assert n_workers(2.7) == 2 and n_workers(64) == 64
    for bad in (float("nan"), float("inf"), "x", [2]):
        with pytest.raises(ValueError, match="workers must be"):
            n_workers(bad)
    monkeypatch.setattr(sys, "platform", "win32")
    assert n_workers(64) == 61 and n_workers(8) == 8
    monkeypatch.setattr(parallel, "DEFAULT_WORKERS", 100)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 128)
    assert n_workers(None) == 61


def test_lazy_pool_checks_workers_only_when_used():
    """A readout that has no work for its workers accepts any value (as
    when they were threads); the value is checked when work comes."""
    pool = LazyPool(float("nan"))
    assert list(ordered_map(pool, _square, [])) == []
    with pytest.raises(ValueError, match="workers must be"):
        list(ordered_map(pool, _square, [1]))
    pool.shutdown()


@pytest.mark.parametrize("ahead", [1, 3, None])
def test_ordered_map_keeps_the_order_and_bounds_the_tasks(ahead):
    """Results come in the tasks' order, and when the i-th result is taken
    exactly min(n, i + ahead) tasks have been made (default ahead: twice
    the workers)."""
    made: list = []
    with ThreadPoolExecutor(3) as pool:
        out = []
        for i, r in enumerate(
            ordered_map(pool, _square, _made(20, made), ahead=ahead)
        ):
            assert len(made) == min(20, i + (ahead or 6))
            out.append(r)
    assert out == [i * i for i in range(20)]


def test_ordered_map_default_bound_is_twice_the_workers():
    """The default bound follows the pool's workers (here 4: 8 ahead)."""
    made: list = []
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(ordered_map(pool, _square, _made(30, made))):
            assert len(made) == min(30, i + 8)


def test_ordered_map_checks_ahead():
    """``ahead`` must be a positive integer, checked at the call."""
    with ThreadPoolExecutor(2) as pool:
        for bad in (0, -1, 1.5, True, "2"):
            with pytest.raises(ValueError, match="ahead"):
                ordered_map(pool, _square, range(3), ahead=bad)


@pytest.mark.parametrize("kind", ["none", "lazy", "threads"])
def test_ordered_map_with_one_worker_makes_nothing_ahead(kind):
    """Without a pool or with one worker each task is made and run here
    when its result is asked for, so a failing task stops before the next
    is made."""
    pool = {
        "none": None,
        "lazy": LazyPool(1),
        "threads": ThreadPoolExecutor(1),
    }[kind]
    made: list = []
    here = threading.get_ident()
    seen = []

    def task(x):
        """Record where the task runs."""
        seen.append(threading.get_ident())
        return _square(x)

    for i, _ in enumerate(ordered_map(pool, task, _made(5, made))):
        assert len(made) == i + 1
    assert seen == [here] * 5
    made.clear()
    with pytest.raises(ValueError, match="negative"):
        list(
            ordered_map(pool, _square, (made.append(x) or x for x in [-1, 2]))
        )
    assert made == [-1]
    if kind == "threads":
        pool.shutdown()


class _Recorder(ThreadPoolExecutor):
    """A thread pool that keeps the futures it returns."""

    def __init__(self, workers):
        """A pool of ``workers`` threads."""
        super().__init__(workers)
        self.futures = []

    def submit(self, *args, **kwargs):
        """Submit and keep the future."""
        fut = super().submit(*args, **kwargs)
        self.futures.append(fut)
        return fut


def test_ordered_map_cancels_waiting_tasks_when_a_task_fails():
    """A task's error surfaces at once: the tasks not yet started are
    cancelled and no more tasks are made."""
    gate = threading.Event()

    def task(x):
        """Fail for -1; otherwise wait for the gate."""
        if x < 0:
            raise ValueError("negative")
        gate.wait(10)
        return x

    pool = _Recorder(2)
    made: list = []

    def tasks():
        """-1, then 0, 1, ..., recording each."""
        for x in [-1] + list(range(10)):
            made.append(x)
            yield x

    t0 = time.monotonic()
    with pytest.raises(ValueError, match="negative"):
        list(ordered_map(pool, task, tasks(), ahead=4))
    assert time.monotonic() - t0 < 5
    assert made == [-1, 0, 1, 2]
    # 0 runs in one thread, 1 in the other or waits; 2 waits
    assert pool.futures[3].cancelled()
    assert pool.futures[2].cancelled() or pool.futures[2].running()
    gate.set()
    pool.shutdown()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_ordered_map_cancels_waiting_tasks_when_the_caller_stops(error):
    """When the caller raises (an interrupt too) and closes the iterator,
    the tasks not yet started are cancelled and no more are made."""
    gate = threading.Event()

    def task(x):
        """Return 0 at once; wait for the gate otherwise."""
        if x:
            gate.wait(10)
        return x

    pool = _Recorder(2)
    made: list = []
    with pytest.raises(error):
        with closing(
            ordered_map(pool, task, _made(10, made), ahead=4)
        ) as results:
            for r in results:
                assert r == 0
                raise error("stop")
    # 1 and 2 run in the two threads; 3 waits
    assert made == [0, 1, 2, 3]
    assert pool.futures[3].cancelled()
    gate.set()
    pool.shutdown()


def test_lazy_pool_with_one_worker_runs_here():
    """With one worker nothing is started; tasks run at submission and
    their errors reach the caller."""
    pool = LazyPool(1)
    assert pool.submit(_square, 4).result() == 16
    with pytest.raises(ValueError, match="negative"):
        pool.submit(_square, -1).result()
    assert pool._pool is None
    pool.shutdown()


def test_check_started_refuses_missing_or_threaded_workers():
    """The start-up check wants every worker, each with one thread."""
    one = {k: "1" for k in parallel._THREAD_VARS}
    ok = [{"pid": p, "env": one, "blas": [1]} for p in (1, 2)]
    parallel._check_started(ok, 2)
    with pytest.raises(RuntimeError, match="1 of the 2"):
        parallel._check_started([ok[0], ok[0]], 2)
    env = dict(one, OPENBLAS_NUM_THREADS="3")
    with pytest.raises(RuntimeError, match="one BLAS"):
        parallel._check_started([ok[0], dict(ok[1], env=env)], 2)
    with pytest.raises(RuntimeError, match="one BLAS"):
        parallel._check_started([ok[0], dict(ok[1], blas=[64])], 2)


# ------------------------------------------------ with worker processes


def _every_worker(pool, n):
    """The start-up report (:func:`parallel._started`) of each of the
    pool's ``n`` workers: the start barrier is passed only when ``n``
    distinct workers wait at it."""
    reports = [
        f.result(120)
        for f in [pool.submit(parallel._started, i) for i in range(n)]
    ]
    assert len({r["pid"] for r in reports}) == n
    return reports


def _assert_one_thread(reports):
    """Every worker has the thread variables at 1 and, where they can be
    read, one BLAS thread."""
    for r in reports:
        assert set(r["env"].values()) == {"1"}, r
        assert all(c == 1 for c in r["blas"]), r
    if sys.platform.startswith("linux"):
        assert any(r["blas"] for r in reports)  # numpy's OpenBLAS was read


def _thread_env():
    """The parent's thread variables."""
    return {k: os.environ.get(k) for k in parallel._THREAD_VARS}


@pytest.mark.processes
def test_every_worker_starts_with_one_thread(monkeypatch):
    """Every worker of a pool has one thread per numerical library, also
    when the submissions are slow (the first worker would otherwise be
    idle and reused, and later workers start with the parent's
    variables); the parent's variables are as before, an unset one
    unset."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    before = _thread_env()

    class Slow(parallel.ProcessPoolExecutor):
        """A process pool that submits slowly."""

        def submit(self, *args, **kwargs):
            """Wait, then submit."""
            time.sleep(0.3)
            return super().submit(*args, **kwargs)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", Slow)
    pool = make_pool(3)
    try:
        assert _thread_env() == before
        assert "OMP_NUM_THREADS" not in os.environ
        assert len(pool._processes) == 3
        _assert_one_thread(_every_worker(pool, 3))
    finally:
        stop_pool(pool)


@pytest.mark.processes
def test_pools_started_from_two_threads_restore_the_environment(
    monkeypatch,
):
    """Two pools started at once from two threads leave the parent's
    variables as they were, and both have one thread per worker."""
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "12")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    before = _thread_env()
    go = threading.Barrier(2)
    pools = [None, None]

    def start(i):
        """Start pool ``i`` when the other thread does."""
        go.wait()
        pools[i] = make_pool(2)

    threads = [threading.Thread(target=start, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    try:
        assert _thread_env() == before
        for pool in pools:
            _assert_one_thread(_every_worker(pool, 2))
    finally:
        for pool in pools:
            if pool is not None:
                stop_pool(pool)


@pytest.mark.processes
@pytest.mark.parametrize("how", ["timeout", "check", "interrupt"])
def test_a_failed_start_leaves_no_worker(monkeypatch, how):
    """A start that fails (workers that do not all start in time, a failed
    check) or is interrupted terminates the started workers and restores
    the parent's variables."""
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "5")
    before = _thread_env()
    children = set(multiprocessing.active_children())
    if how == "timeout":
        monkeypatch.setattr(parallel, "START_TIMEOUT_S", 0.001)
        error = RuntimeError
    else:
        error = RuntimeError if how == "check" else KeyboardInterrupt

        def fail(reports, n):
            """Fail after the workers started."""
            assert len(reports) == n
            raise error("stop")

        monkeypatch.setattr(parallel, "_check_started", fail)
    with pytest.raises(error):
        make_pool(3)
    assert set(multiprocessing.active_children()) == children
    assert _thread_env() == before


@pytest.mark.processes
def test_lazy_pool_stops_its_workers_at_once_when_cancelled():
    """``shutdown(cancel=True)`` does not wait for running tasks."""
    pool = LazyPool(2)
    children = set(multiprocessing.active_children())
    slow = pool.submit(time.sleep, 60)
    t0 = time.monotonic()
    pool.shutdown(cancel=True)
    assert time.monotonic() - t0 < 30
    assert slow.done()
    assert not set(multiprocessing.active_children()) - children
