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
calling process and nothing is started. That is also what happens, whatever
the number of workers, in a daemonic process (such as a
``multiprocessing.Pool`` worker), which cannot start processes of its own,
and, with a warning, when the workers cannot be started (for example from
a script read from standard input, which they cannot import).
"""

from __future__ import annotations

import itertools
import multiprocessing
import numbers
import os
import sys
import warnings
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor

from ..parallel import THREAD_VARS, spawn_pool, stop_pool

DEFAULT_WORKERS = 8
"""Workers when none are asked for (fewer on a machine with fewer CPUs)."""

WINDOWS_MAX_WORKERS = 61
"""The most workers a process pool takes on Windows."""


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


def _check_started(reports: list, n: int) -> None:
    """Raise unless ``reports`` (the workers' start reports of
    :func:`~giant_python.parallel.spawn_pool`) come from ``n`` distinct
    workers, each with the thread variables at 1 and, where its BLAS
    thread counts could be read, one BLAS thread."""
    pids = {r["pid"] for r in reports}
    if len(pids) != n:
        raise RuntimeError(
            f"{len(pids)} of the {n} worker processes started together"
        )
    bad = [
        r
        for r in reports
        if any(v != "1" for v in r["env"].values())
        or any(c != 1 for c in (r["blas"] or {}).values())
    ]
    if bad:
        raise RuntimeError(
            "worker processes started without one BLAS/OpenMP thread "
            f"each: {bad}"
        )


def _worker_init() -> None:
    """A worker's initializer. It ignores the keyboard interrupt, which a
    terminal sends to the workers as well: the calling process handles it
    and stops them, and a worker interrupted while it hands over a result
    could leave the pool, and with it the command, waiting for the rest.
    And it loads numpy, and with it its BLAS, so that the worker's start
    report can read the BLAS thread count."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import numpy  # noqa: F401


def make_pool(workers) -> ProcessPoolExecutor | None:
    """Worker processes for the readout, or None for one worker.

    The workers are spawned (not forked: a forked worker would inherit the
    numerical libraries' thread pools) with the thread variables of those
    libraries at 1: each worker does one trial or one source at a time, and
    the workers together use the cores. They are started by the package's
    one pool start (:func:`~giant_python.parallel.spawn_pool`: the
    variables are set in this process while every worker starts, under the
    lock every pool of the package starts under, and then restored; a
    start that fails, is interrupted or is late leaves no worker). Each
    worker's variables are then checked, and its OpenBLAS thread count
    where that can be read (Linux; other libraries' counts are not read).

    Parameters
    ----------
    workers : int or None
        See :func:`n_workers`.

    Raises
    ------
    RuntimeError
        If the workers do not all start in time, or one did not start
        with the thread variables at 1 and one OpenBLAS thread.
    """
    n = n_workers(workers)
    if n <= 1:
        return None
    env = dict.fromkeys(THREAD_VARS, "1")
    pool, started = spawn_pool(n, env, _worker_init)
    try:
        _check_started(started, n)
    except BaseException:
        stop_pool(pool, end_workers=True)  # idle: nothing is handed over
        raise
    return pool


def _pool_workers(pool) -> int:
    """The number of workers of an executor (or of a :class:`LazyPool`):
    its ``_max_workers``, as the standard library's executors have it; an
    executor without one counts as one worker."""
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
    raises. Results are taken in the order of the tasks, so a task's error
    is raised when its turn comes, after the results before it (as when
    the tasks run one after the other); so is an error of the iterable
    while it makes a task (an interrupt there is raised at once).
    Cancelling reaches the tasks the executor has not handed on yet: the
    ones the workers are at, and up to one more than there are workers
    that the executor has already queued for them, still run.

    Parameters
    ----------
    pool : concurrent.futures.Executor or LazyPool or None
        A standard-library executor (its number of workers is read from
        its ``_max_workers``; an executor without that attribute is taken
        to have one worker, and the tasks then run here), a
        :class:`LazyPool`, or None.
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
    if isinstance(pool, LazyPool):
        pool.start()  # there is work: now it is known where it runs
    if pool is None or _pool_workers(pool) <= 1:
        for task in tasks:
            yield func(task)
        return
    if ahead is None:
        ahead = 2 * _pool_workers(pool)
    yield from _ordered_ahead(pool, func, tasks, ahead)


def _ordered_ahead(pool, func, tasks, ahead: int):
    """:func:`ordered_map` with worker processes: the results in order,
    at most ``ahead`` tasks submitted and not yet taken."""
    pending: deque = deque()
    failed = None
    try:
        while True:
            try:
                task = next(tasks)
            except StopIteration:
                break
            except Exception as exc:  # noqa: BLE001
                # making a task failed: raised when its turn comes, after
                # the results (or the error) of the tasks before it
                failed = exc
                break
            pending.append(pool.submit(func, task))
            if len(pending) >= ahead:
                # still in pending while it is waited for, so that an
                # interrupt of the wait cancels it too
                result = pending[0].result()
                pending.popleft()
                yield result
        while pending:
            result = pending[0].result()
            pending.popleft()
            yield result
        if failed is not None:
            raise failed
    finally:
        for fut in pending:
            fut.cancel()


class LazyPool:
    """Worker processes started when the first task is submitted (a readout
    that reuses its cached images and runs no permutations starts none);
    with one worker, tasks run here. They also run here when this process
    is daemonic (it may not have children) and, after a warning, when the
    workers cannot be started (:func:`make_pool` fails with an OSError or
    a RuntimeError); in a spawned process that is still importing its main
    module (the worker of a script that starts a readout outside ``if
    __name__ == "__main__":``) that error is raised as it is, so that such
    a worker ends instead of running the caller's script again.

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
        self._here = False  # the workers could not be started

    @property
    def max_workers(self) -> int:
        """The number of workers (:func:`n_workers`; 1 once the workers
        could not be started)."""
        return 1 if self._here else n_workers(self._workers)

    def _start(self):
        """The workers' pool, or None when the tasks are to run here."""
        proc = multiprocessing.current_process()
        if proc.daemon:
            return None
        try:
            return make_pool(self._workers)
        except (OSError, RuntimeError) as exc:
            if getattr(proc, "_inheriting", False):
                raise
            warnings.warn(
                "the spine readout's worker processes could not be started "
                f"({type(exc).__name__}: {exc}); their work is done in "
                "this process",
                RuntimeWarning,
                stacklevel=3,
            )
            return None

    def start(self) -> bool:
        """Start the workers now, if there are to be any and they are not
        started yet (as the first :meth:`submit` does); whether tasks go
        to workers."""
        if self.max_workers > 1 and self._pool is None:
            self._pool = self._start()
            self._here = self._pool is None
        return self._pool is not None

    def submit(self, func, *args) -> Future:
        """Submit ``func(*args)``; returns a future (already done when the
        task ran here)."""
        if not self.start():
            fut: Future = Future()
            try:
                fut.set_result(func(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)
            return fut
        return self._pool.submit(func, *args)

    def shutdown(self, cancel: bool = False) -> None:
        """Stop the workers (if any were started): after their tasks, or
        with ``cancel`` without waiting for them
        (:func:`~giant_python.parallel.stop_pool`: the workers end once
        the tasks they hold have, those they are at and the few the
        executor has already queued for them; they are not killed, since
        a worker killed while it hands over an image can leave the pool
        waiting for the rest of it; the Python process itself ends only
        once they have). Tasks still waiting are cancelled by whoever
        submitted them, as :func:`ordered_map` does when it is closed."""
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if cancel:
            stop_pool(pool)
        else:
            pool.shutdown()
