"""Worker processes of the spine readout.

Two parts of a readout take most of its time on a long session: averaging
every trial's network baseline file (reading and decompressing it; h5py
serializes its calls, so threads cannot share that work) and the trend
tests' random trial orders (many small numpy operations, which hold the
interpreter lock between them). Both are done per trial or per source with
nothing shared, so they are given to worker processes; every result is
computed by the same code on the same inputs as in one process, and so does
not depend on the number of workers.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

DEFAULT_WORKERS = 8
"""Workers when none are asked for (fewer on a machine with fewer CPUs)."""

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def n_workers(workers: int | None) -> int:
    """The number of workers to use: ``workers``, or by default up to
    :data:`DEFAULT_WORKERS`, one per CPU."""
    if workers is None:
        return max(1, min(DEFAULT_WORKERS, os.cpu_count() or 1))
    return max(1, int(workers))


def _started(_) -> int:
    """A first task, so that every worker starts while the thread variables
    are set."""
    time.sleep(0.2)
    return os.getpid()


def make_pool(workers: int | None) -> ProcessPoolExecutor | None:
    """Worker processes for the readout, or None for one worker.

    The workers are spawned (not forked: a forked worker would inherit the
    numerical libraries' thread pools) with one thread each for those
    libraries, set while they start: each worker does one trial or one
    source at a time, and the workers together use the cores.
    """
    n = n_workers(workers)
    if n <= 1:
        return None
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    for k in _THREAD_VARS:
        os.environ[k] = "1"
    try:
        pool = ProcessPoolExecutor(
            max_workers=n, mp_context=multiprocessing.get_context("spawn")
        )
        list(pool.map(_started, range(n)))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return pool


def ordered_map(pool, func, tasks, ahead: int | None = None):
    """``func`` of each task, in the order of the tasks: in ``pool`` with at
    most ``ahead`` tasks submitted and not yet taken (default: twice the
    pool's workers), so that the tasks' inputs are made only shortly before
    they run; without a pool, one after the other here."""
    if pool is None:
        for task in tasks:
            yield func(task)
        return
    if ahead is None:
        ahead = 2 * getattr(pool, "_max_workers", 1)
    pending: deque = deque()
    for task in tasks:
        pending.append(pool.submit(func, task))
        if len(pending) >= ahead:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


class LazyPool:
    """Worker processes started when the first task is submitted (a readout
    that reuses its cached images and runs no permutations starts none);
    with one worker, tasks run here.

    Parameters
    ----------
    workers : int, optional
        See :func:`n_workers`.
    """

    def __init__(self, workers: int | None = None) -> None:
        """Remember the number of workers; nothing is started yet."""
        self._max_workers = n_workers(workers)
        self._pool = None

    def submit(self, func, *args):
        """Submit ``func(*args)``; returns a future."""
        if self._max_workers <= 1:
            from concurrent.futures import Future

            fut = Future()
            try:
                fut.set_result(func(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)
            return fut
        if self._pool is None:
            self._pool = make_pool(self._max_workers)
        return self._pool.submit(func, *args)

    def shutdown(self) -> None:
        """Stop the workers (if any were started)."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
