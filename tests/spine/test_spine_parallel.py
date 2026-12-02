"""Tests of the spine readout's workers (:mod:`giant_python.spine.parallel`),
without starting processes (those are checked on real runs)."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from giant_python.spine.parallel import LazyPool, n_workers, ordered_map


def _square(x):
    """A task."""
    if x < 0:
        raise ValueError("negative")
    return x * x


def test_n_workers_defaults_to_at_most_eight():
    """None gives up to 8 workers; a number is taken as it is (at least
    1)."""
    assert 1 <= n_workers(None) <= 8
    assert n_workers(3) == 3 and n_workers(0) == 1


def test_ordered_map_keeps_the_order_and_bounds_the_tasks():
    """Results come in the tasks' order, with a pool or without, and no
    more than ``ahead`` tasks are made before their results are taken."""
    made = []

    def tasks():
        """Tasks, recording when each is made."""
        for i in range(20):
            made.append(i)
            yield i

    with ThreadPoolExecutor(4) as pool:
        out = []
        for r in ordered_map(pool, _square, tasks(), ahead=3):
            out.append(r)
            assert len(made) <= len(out) + 3
    assert out == [i * i for i in range(20)]
    assert list(ordered_map(None, _square, range(5))) == [0, 1, 4, 9, 16]


def test_lazy_pool_with_one_worker_runs_here():
    """With one worker nothing is started; tasks run at submission and
    their errors reach the caller."""
    pool = LazyPool(1)
    assert pool.submit(_square, 4).result() == 16
    with pytest.raises(ValueError, match="negative"):
        pool.submit(_square, -1).result()
    assert pool._pool is None
    pool.shutdown()
