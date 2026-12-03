"""Per-trial parallelism helper (replacement for MATLAB parfor/parfeval).

Centralizes the choice of parallel backend (e.g. joblib /
``concurrent.futures``) so stages can map a pure per-trial function over
trials without each stage reimplementing the plumbing. Also starts process
pools whose workers load their numerical libraries under given environment
variables (:func:`spawn_pool`), and reads the thread counts of the BLAS
libraries loaded into a process (:func:`blas_threads`).
"""

import os
import sys
import threading
from typing import Callable, Iterable, List, Optional, TypeVar, cast

T = TypeVar("T")
R = TypeVar("R")


def _maybe_bar(trials: list, desc: Optional[str]):
    """Wrap ``trials`` in a tqdm bar when ``desc`` is set, else as-is."""
    if desc is None:
        return trials
    from tqdm import tqdm

    return tqdm(trials, desc=desc)


def map_trials(
    func: Callable[[T], R],
    trials: Iterable[T],
    n_workers: int = 1,
    desc: Optional[str] = None,
) -> List[R]:
    """Apply *func* to each trial, optionally in parallel.

    Runs serially when ``n_workers <= 1`` (or a single trial), otherwise fans
    the trials out over a joblib process pool. Results are returned in input
    order regardless of backend.

    Parameters
    ----------
    func : callable
        A pure, picklable function applied to a single trial.
    trials : iterable
        The trials to process.
    n_workers : int
        Number of parallel workers. ``1`` runs serially.
    desc : str, optional
        When set, display a tqdm progress bar with this label as the trials are
        dispatched (used by the verbose band pipeline). ``None`` shows nothing.

    Returns
    -------
    list
        Results in input order.
    """
    trials = list(trials)
    if n_workers <= 1 or len(trials) <= 1:
        return [func(t) for t in _maybe_bar(trials, desc)]

    from joblib import Parallel, delayed

    # ``return_as="generator"`` yields results (in submission order) as each
    # trial *completes*, so wrapping this generator in tqdm tracks real
    # progress. Wrapping the dispatch generator instead would fill the bar as
    # soon as tasks are submitted, long before the workers finish.
    results = cast(
        Iterable[R],
        Parallel(n_jobs=n_workers, return_as="generator")(
            delayed(func)(t) for t in trials
        ),
    )
    if desc is not None:
        from tqdm import tqdm

        results = tqdm(results, desc=desc, total=len(trials))
    return list(results)


# ---------------------------------------------------------------- pools

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
"""The variables that set the thread counts of the numerical libraries
(read when a library loads)."""

BLAS_IDLE = ("OPENBLAS_THREAD_TIMEOUT", "4")
"""OpenBLAS's threads go to sleep after 2**4 cycles without work instead of
its default 2**28 (about 0.1 s of spinning on every core it uses, after
every call). The plan's workers make many small BLAS calls with 64 threads
each: on set M the plan took 536 s of CPU time with the default and 34 s
with this, in the same wall time; the calls' results do not depend on
it."""

WINDOWS_MAX_WORKERS = 61
"""Most processes a ProcessPoolExecutor takes on Windows."""

START_TIMEOUT = 120.0
"""Seconds a pool's workers wait for each other to start; the process that
starts the pool gives the whole start twice as long."""

_START_LOCK = threading.Lock()
# held while the environment is changed for a pool's start, so that pools
# started from two threads at once do not restore each other's values


def _new_start_lock() -> None:
    """A new start lock, for a forked child: the one it inherits may be
    held by a thread that does not exist in the child."""
    global _START_LOCK
    _START_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_start_lock)

_START_BARRIER = None
# a pool worker's start barrier and how long it waits there (spawn_pool)

_OPENBLAS_GETTERS = tuple(
    f"{prefix}openblas_get_num_threads{suffix}"
    for prefix in ("", "scipy_")
    for suffix in ("", "64_", "_64")
)
# names OpenBLAS builds give their thread-count getter (plain, and the
# prefixed and 64-bit-integer builds of numpy's and scipy's wheels)

_OTHER_BLAS = ("libmkl", "libblis", "libflexiblas", "libblas.", "libcblas")
# file names of BLAS libraries whose thread count is not read here


def check_workers(workers) -> int:
    """``workers`` if it is a positive integer, else ValueError."""
    import numbers

    if (
        isinstance(workers, bool)
        or not isinstance(workers, numbers.Integral)
        or workers < 1
    ):
        raise ValueError(
            f"workers must be a positive integer, not {workers!r}"
        )
    return int(workers)


def blas_threads() -> Optional[dict]:
    """The thread count of each BLAS library loaded into this process.

    The counts the libraries use now (set by the thread variables when they
    loaded, or changed since), read with ``threadpoolctl`` when it is
    installed, else from the OpenBLAS libraries listed in
    ``/proc/self/maps`` (Linux) through their own getter.

    Returns
    -------
    dict or None
        ``{library path: threads}``; None when they cannot be told (no
        BLAS found, a BLAS whose count cannot be read, or neither
        ``threadpoolctl`` nor ``/proc/self/maps``).
    """
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        pass
    else:
        return _threadpoolctl_blas(threadpool_info())
    found = {}
    for path in _mapped_paths():
        name = os.path.basename(path).lower()
        if name.startswith(_OTHER_BLAS):
            return None
        if "openblas" in name:
            found[path] = _openblas_threads(path)
            if found[path] is None:
                return None
    return found or None


def _mapped_paths() -> list[str]:
    """Absolute file paths mapped into this process, on Linux."""
    paths = set()
    try:
        with open("/proc/self/maps", encoding="utf-8") as f:
            for line in f:
                fields = line.rstrip("\n").split(maxsplit=5)
                if len(fields) == 6 and fields[5].startswith("/"):
                    paths.add(fields[5])
    except OSError:
        return []
    return sorted(paths)


def _threadpoolctl_blas(info) -> Optional[dict]:
    """The BLAS thread counts in ``threadpoolctl``'s report ``info``
    (None: no BLAS in it, or a count it could not read)."""
    try:
        found = {
            i["filepath"]: int(i["num_threads"])
            for i in info
            if i.get("user_api") == "blas"
        }
    except (KeyError, TypeError, ValueError):
        return None
    return found or None


def _openblas_threads(path: str) -> Optional[int]:
    """The thread count of the loaded OpenBLAS ``path`` (None: unread)."""
    import ctypes

    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    for name in _OPENBLAS_GETTERS:
        getter = getattr(lib, name, None)
        if getter is not None:
            getter.restype = ctypes.c_int
            return int(getter())
    return None


def _pool_init(barrier, timeout, initializer, initargs) -> None:
    """A pool worker's start: keep the barrier and how long to wait at it,
    run the initializer."""
    global _START_BARRIER
    _START_BARRIER = (barrier, timeout)
    if initializer is not None:
        initializer(*initargs)


def _pool_started(names) -> dict:
    """A pool worker's first task: wait until every worker has started,
    then report its process id, the variables ``names`` and its BLAS
    thread counts (:func:`blas_threads`)."""
    barrier, timeout = _START_BARRIER
    try:
        barrier.wait(timeout)
    except threading.BrokenBarrierError:
        raise RuntimeError(
            "the pool's worker processes did not all start within "
            f"{timeout:g} s"
        ) from None
    try:
        blas = blas_threads()
    except Exception:  # noqa: BLE001  (a pool starts without this report)
        blas = None
    return {
        "pid": os.getpid(),
        "env": {k: os.environ.get(k) for k in names},
        "blas": blas,
    }


def pool_workers(workers: int) -> int:
    """``workers``, at most the platform's limit for a process pool."""
    if sys.platform == "win32":
        return min(workers, WINDOWS_MAX_WORKERS)
    return workers


def stop_pool(pool, end_workers: bool = False) -> None:
    """Stop a process pool without waiting for it.

    Its workers end by themselves once the tasks they hold have ended
    (those they are running and the few already handed to them, at most
    one more than there are workers). They are not killed: a worker killed
    while it hands over a large result can leave the pool waiting for the
    rest of it. The pool is asked to cancel its waiting tasks, which it
    does only while the caller keeps the pool object; a caller that drops
    it should cancel the futures it holds (closing the iterator of
    ``pool.map`` does).

    With ``end_workers`` the worker processes are killed as well. That is
    for a pool whose start failed (:func:`spawn_pool`), whose workers hand
    over nothing but their short start reports: a worker still in its
    initializer or at the start barrier, or one of a pool that could not
    start its own bookkeeping, would otherwise stay. (The barrier itself
    is left alone: breaking it waits for an answer from every worker at
    it, which one the pool has already ended never gives.) They are
    killed before the pool is shut down: a pool that has found a worker
    dead waits for its other workers to end, and the shutdown waits for
    that.
    """
    procs = getattr(pool, "_processes", None) if end_workers else None
    for proc in list(procs.values()) if procs else []:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001  (already ended or closed)
            pass
    pool.shutdown(wait=False, cancel_futures=True)


def spawn_pool(
    workers: int,
    env: dict,
    initializer: Optional[Callable] = None,
    initargs: tuple = (),
):
    """A process pool whose every worker starts under ``env``.

    The workers are spawned (a forked worker inherits this process's
    numerical libraries, already loaded), with the variables ``env`` set in
    this process's environment while they start, so that their libraries
    see them when they load; the environment is then restored. A pool
    starts its workers one per task while none is idle, so each worker's
    first task waits until all ``workers`` have started (a barrier): all
    of them exist before the environment is restored. The environment is
    changed under a lock shared by every pool started here. If the start
    fails or is interrupted, or if a worker has not reported twice
    :data:`START_TIMEOUT` after the start began (counted from before the
    first worker is launched, and checked once they are all launched; a
    start whose workers have all reported by then is complete), the pool
    is stopped and its workers are killed (:func:`stop_pool`) and the
    error is raised. The launch of a worker itself (the standard
    library's, which sends it ``initargs``) is not interrupted. On
    Windows the pool has at most
    :data:`WINDOWS_MAX_WORKERS` workers.

    Parameters
    ----------
    workers : int
        Worker processes (a positive integer, else ValueError).
    env : dict
        Variables (names and string values) the workers start with.
    initializer, initargs
        Run in each worker once it has started (as the pool's own).

    Returns
    -------
    pool : concurrent.futures.ProcessPoolExecutor
    started : list of dict
        Per worker, its ``pid``, the values of the variables of ``env``
        and its BLAS thread counts (:func:`blas_threads`).
    """
    import concurrent.futures as cf
    import multiprocessing
    import time

    workers = pool_workers(check_workers(workers))
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers)
    with _START_LOCK:
        saved = {k: os.environ.get(k) for k in env}
        pool = None
        deadline = time.monotonic() + 2 * START_TIMEOUT
        try:
            os.environ.update({k: str(v) for k, v in env.items()})
            pool = cf.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_pool_init,
                initargs=(barrier, START_TIMEOUT, initializer, initargs),
            )
            # a worker waiting at the barrier is not idle, so each of
            # these tasks starts a worker
            first = [
                pool.submit(_pool_started, tuple(env)) for _ in range(workers)
            ]
            # the workers' own wait starts when they reach the barrier;
            # this one also covers their launch (which sends them the
            # initializer's arguments) and their initializer
            left = max(0.0, deadline - time.monotonic())
            late = cf.wait(first, timeout=left).not_done
            if late:
                raise RuntimeError(
                    f"{len(late)} of the pool's {workers} worker processes "
                    f"had not started after {2 * START_TIMEOUT:g} s"
                )
            started = [f.result() for f in first]
        except BaseException:
            if pool is not None:
                try:
                    stop_pool(pool, end_workers=True)
                except Exception:  # noqa: BLE001  (keep the first error)
                    pass
            raise
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return pool, started
