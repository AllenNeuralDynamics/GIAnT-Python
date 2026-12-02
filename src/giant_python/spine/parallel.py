"""Worker processes of the spine readout.

Two parts of a readout take most of its time on a long session: averaging
every trial's network baseline file (reading and decompressing it; h5py
serializes its calls, so threads cannot share that work) and the trend
tests' random trial orders (many small numpy operations, which hold the
interpreter lock between them). Both are done per trial or per source with
nothing shared, so they are given to worker processes; every result is
computed by the same code on the same inputs as in one process, and so does
not depend on the number of workers.

The workers are spawned, so a script that starts a readout with more than
one worker must do so under ``if __name__ == "__main__":`` (each worker
imports the script's module). With one worker everything runs in the
calling process and nothing is started; that is also what to use inside a
daemonic process (such as a ``multiprocessing.Pool`` worker), which cannot
start processes of its own.
"""

from __future__ import annotations

import itertools
import multiprocessing
import numbers
import os
import sys
import threading
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor

DEFAULT_WORKERS = 8
"""Workers when none are asked for (fewer on a machine with fewer CPUs)."""

WINDOWS_MAX_WORKERS = 61
"""The most workers a process pool takes on Windows."""

START_TIMEOUT_S = 60.0
"""Seconds that the workers of a new pool are given to start together."""

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

_ENV_LOCK = threading.Lock()
"""Held while the thread variables are changed and a pool starts, so that
pools started from two threads at once restore the variables correctly."""

_BLAS_GETTERS = (
    "openblas_get_num_threads",
    "openblas_get_num_threads64_",
    "scipy_openblas_get_num_threads",
    "scipy_openblas_get_num_threads64_",
)

_start_barrier = None
_start_timeout = START_TIMEOUT_S


def n_workers(workers) -> int:
    """The number of workers to use.

    Parameters
    ----------
    workers : int or None
        None: up to :data:`DEFAULT_WORKERS`, one per CPU. A number is
        taken as by ``int`` (at least 1); on Windows at most
        :data:`WINDOWS_MAX_WORKERS`.

    Raises
    ------
    ValueError
        If ``workers`` is not None and not a number ``int`` takes.
    """
    if workers is None:
        n = min(DEFAULT_WORKERS, os.cpu_count() or 1)
    else:
        try:
            n = int(workers)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(
                f"workers must be a whole number or None, not {workers!r}"
            ) from e
    n = max(1, n)
    if sys.platform == "win32":
        n = min(n, WINDOWS_MAX_WORKERS)
    return n


def _worker_init(barrier, timeout: float) -> None:
    """Keep a new worker's start barrier (the pool's initializer)."""
    global _start_barrier, _start_timeout
    _start_barrier, _start_timeout = barrier, timeout


def _blas_threads() -> list:
    """The thread counts of the OpenBLAS libraries loaded in this process
    once numpy is (read where the loaded libraries are listed, on Linux;
    empty elsewhere or without OpenBLAS)."""
    import ctypes

    import numpy  # noqa: F401 (loads numpy's BLAS)

    try:
        with open("/proc/self/maps") as f:
            maps = f.read().splitlines()
    except OSError:
        return []
    paths = set()
    for line in maps:
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and "openblas" in os.path.basename(parts[5]):
            paths.add(parts[5])
    counts = []
    for path in sorted(paths):
        lib = ctypes.CDLL(path)
        for name in _BLAS_GETTERS:
            get = getattr(lib, name, None)
            if get is not None:
                counts.append(int(get()))
                break
    return counts


def _started(_) -> dict:
    """A worker's first task: wait until all workers of the pool have
    started (so that every one was spawned while the thread variables were
    set), then report its process, thread variables and BLAS threads."""
    try:
        _start_barrier.wait(_start_timeout)
    except threading.BrokenBarrierError:
        raise RuntimeError(
            "the spine readout's worker processes did not all start within "
            f"{_start_timeout:g} s"
        ) from None
    return {
        "pid": os.getpid(),
        "env": {k: os.environ.get(k) for k in _THREAD_VARS},
        "blas": _blas_threads(),
    }


def _check_started(reports: list, n: int) -> None:
    """Raise unless ``reports`` (of :func:`_started`) come from ``n``
    distinct workers, each with one thread per numerical library."""
    pids = {r["pid"] for r in reports}
    if len(pids) != n:
        raise RuntimeError(
            f"{len(pids)} of the {n} worker processes started together"
        )
    bad = [
        r
        for r in reports
        if any(v != "1" for v in r["env"].values())
        or any(c != 1 for c in r["blas"])
    ]
    if bad:
        raise RuntimeError(
            "worker processes started without one BLAS/OpenMP thread "
            f"each: {bad}"
        )


def stop_pool(pool: ProcessPoolExecutor) -> None:
    """Stop a process pool now: cancel its waiting tasks and terminate its
    workers (they only read files and compute; nothing of theirs is
    written)."""
    procs = list((getattr(pool, "_processes", None) or {}).values())
    for p in procs:
        if p.is_alive():
            p.terminate()
    # the pool's own thread notices the ended workers and reaps them
    pool.shutdown(wait=True, cancel_futures=True)


def make_pool(workers) -> ProcessPoolExecutor | None:
    """Worker processes for the readout, or None for one worker.

    The workers are spawned (not forked: a forked worker would inherit the
    numerical libraries' thread pools) with one thread each for those
    libraries: each worker does one trial or one source at a time, and the
    workers together use the cores. The thread variables are set in this
    process while every worker starts (the libraries read them when they
    load) and then restored; all workers have started, and have been
    checked, before the pool is returned. If starting fails or is
    interrupted, the started workers are terminated.

    Parameters
    ----------
    workers : int or None
        See :func:`n_workers`.

    Raises
    ------
    RuntimeError
        If the workers do not all start in :data:`START_TIMEOUT_S`, or one
        has more than one thread for a numerical library.
    """
    n = n_workers(workers)
    if n <= 1:
        return None
    ctx = multiprocessing.get_context("spawn")
    with _ENV_LOCK:
        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        pool = None
        try:
            for k in _THREAD_VARS:
                os.environ[k] = "1"
            pool = ProcessPoolExecutor(
                max_workers=n,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(ctx.Barrier(n), START_TIMEOUT_S),
            )
            # a waiting worker is not idle, so each task starts a worker
            first = [pool.submit(_started, i) for i in range(n)]
            _check_started([f.result() for f in first], n)
        except BaseException:
            if pool is not None:
                stop_pool(pool)
            raise
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return pool


def _pool_workers(pool) -> int:
    """The number of workers of an executor (or of a :class:`LazyPool`)."""
    if isinstance(pool, LazyPool):
        return pool.max_workers
    return max(1, int(getattr(pool, "_max_workers", 1)))


_NO_TASK = object()


def ordered_map(pool, func, tasks, ahead: int | None = None):
    """``func`` of each task, in the order of the tasks.

    Without a pool, or with a pool of one worker, each task is made and run
    here, one after the other, and nothing is made ahead. With a pool of
    more workers, at most ``ahead`` tasks are submitted and not yet taken
    (default: twice the pool's workers), so that the tasks' inputs are made
    only shortly before they run. When the iteration stops early (a task
    or the caller raises, the caller closes the iterator, or an interrupt)
    the tasks not yet started are cancelled and no more are made; close the
    iterator (``contextlib.closing``) to stop at once when the caller
    raises.

    Parameters
    ----------
    pool : concurrent.futures.Executor or LazyPool or None
    func : callable
        Called with one task (picklable, for worker processes).
    tasks : iterable
    ahead : int, optional
        A positive integer.

    Raises
    ------
    ValueError
        If ``ahead`` is not a positive integer.
    """
    if ahead is not None and (
        isinstance(ahead, bool)
        or not isinstance(ahead, numbers.Integral)
        or ahead < 1
    ):
        raise ValueError(f"ahead must be a positive integer, not {ahead!r}")
    return _ordered(pool, func, tasks, ahead)


def _ordered(pool, func, tasks, ahead):
    """The generator of :func:`ordered_map`."""
    tasks = iter(tasks)
    first = next(tasks, _NO_TASK)
    if first is _NO_TASK:
        return
    tasks = itertools.chain((first,), tasks)
    if pool is None or _pool_workers(pool) <= 1:
        for task in tasks:
            yield func(task)
        return
    if ahead is None:
        ahead = 2 * _pool_workers(pool)
    pending: deque = deque()
    try:
        for task in tasks:
            pending.append(pool.submit(func, task))
            if len(pending) >= ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for fut in pending:
            fut.cancel()


class LazyPool:
    """Worker processes started when the first task is submitted (a readout
    that reuses its cached images and runs no permutations starts none);
    with one worker, tasks run here.

    Parameters
    ----------
    workers : int, optional
        See :func:`n_workers`; checked when the number is first needed, so
        a readout that has no work for the workers accepts any value, as
        before the workers were processes.
    """

    def __init__(self, workers: int | None = None) -> None:
        """Remember the number of workers; nothing is started yet."""
        self._workers = workers
        self._pool = None

    @property
    def max_workers(self) -> int:
        """The number of workers (:func:`n_workers`)."""
        return n_workers(self._workers)

    def submit(self, func, *args) -> Future:
        """Submit ``func(*args)``; returns a future (already done with one
        worker)."""
        if self.max_workers <= 1:
            fut: Future = Future()
            try:
                fut.set_result(func(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)
            return fut
        if self._pool is None:
            self._pool = make_pool(self._workers)
        return self._pool.submit(func, *args)

    def shutdown(self, cancel: bool = False) -> None:
        """Stop the workers (if any were started): after their tasks, or
        with ``cancel`` at once (:func:`stop_pool`)."""
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if cancel:
            stop_pool(pool)
        else:
            pool.shutdown()
