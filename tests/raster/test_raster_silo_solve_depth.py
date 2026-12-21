"""Several trials in the solver at once in the streamed run.

The options are SiloExecution.trials_in_solver and solve_memory_gb.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from giant_python.models.params import SiloExecution
from giant_python.pipeline import silo
from giant_python.pipeline.silo_session import SiloSession

from .test_raster_silo_stages import (  # noqa: F401
    EX,
    PARAMS,
    _all_results,
    _equal,
    _summary,
    fake,
    make_session,
)


def _trial(held: int = 0, solved: bool = False) -> SimpleNamespace:
    """Build a trial in the solver holding held bytes.

    Returns
    -------
    SimpleNamespace
        Its held bytes and a solved() that answers solved.
    """
    return SimpleNamespace(held=held, solved=lambda: solved)


def test_the_earliest_trial_is_finished_at_the_depth_or_once_solved() -> None:
    """Wait at depth trials in the solver, and write solved trials at once, in order."""
    keep = silo._keep_waiting
    assert not keep([], 2)
    assert keep([_trial(), _trial()], 2)  # two in the solver: the next makes three
    assert not keep([_trial()], 2)
    assert not keep([_trial(), _trial()], 4)
    assert keep([_trial(solved=True)], 4)  # solved: written at once
    assert not keep([_trial(), _trial(solved=True)], 4)  # in order: the earliest first


def test_a_third_trial_waits_before_it_would_take_the_data_above_the_limit() -> None:
    """The incoming trial counts; two trials always go in, whatever they hold."""
    over = silo._over_limit
    assert over([_trial(3), _trial(1)], 2, 5.0)  # 3 + 1 + 2 > 5: wait before submitting
    assert not over([_trial(2), _trial(1)], 2, 5.0)
    assert not over([_trial(60)], 60, 10.0)  # the second trial: always
    assert not over([_trial(6), _trial(6)], 6, None)
    assert not over([], 100, 1.0)


def test_the_memory_limit_is_the_option_or_a_share_of_the_usable_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """solve_memory_gb if given; otherwise a quarter of the usable memory (None if unknown)."""
    assert silo._solve_memory_limit(SiloExecution(solve_memory_gb=3.0)) == 3e9
    monkeypatch.setattr(silo, "_usable_memory_bytes", lambda: 64e9)
    assert silo._solve_memory_limit(SiloExecution()) == 16e9
    monkeypatch.setattr(silo, "_usable_memory_bytes", lambda: None)
    assert silo._solve_memory_limit(SiloExecution()) is None


def test_usable_memory_is_the_smallest_cgroup_limit_of_this_process_or_the_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The process's own cgroup and its ancestors count (v2 and v1); 'max' or huge values do not.

    A fake /sys/fs/cgroup and /proc/self/cgroup: an unlimited root must not hide a job's limit.
    """
    root, proc = tmp_path / "cgroup", tmp_path / "proc_cgroup"
    monkeypatch.setattr(silo, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(silo, "_PROC_CGROUP", str(tmp_path / "none"))
    machine = silo._usable_memory_bytes()  # without this machine's own cgroups

    def limit(rel: str, value: str) -> None:
        """Write a limit file under the fake root."""
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(value + "\n")

    monkeypatch.setattr(silo, "_PROC_CGROUP", str(proc))
    # v2: unlimited root and parent, a job limit of 8 GB
    limit("memory.max", "max")
    limit("jobs/memory.max", "max")
    limit("jobs/trial-run/memory.max", "8000000000")
    proc.write_text("0::/jobs/trial-run\n")
    assert silo._usable_memory_bytes() == min(8e9, machine or np.inf)
    # an ancestor's limit below the job's own applies
    limit("jobs/memory.max", "6000000000")
    assert silo._usable_memory_bytes() == min(6e9, machine or np.inf)
    # v1: the memory controller's hierarchy; a huge value is no limit, an ancestor's counts
    proc.write_text("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n0::/\n")
    limit("memory.max", "max")
    limit("memory/docker/abc/memory.limit_in_bytes", str(2**63 - 4096))
    limit("memory/docker/memory.limit_in_bytes", "5000000000")
    assert silo._usable_memory_bytes() == min(5e9, machine or np.inf)
    # in a cgroup namespace the process is at the root: the root's limit
    proc.write_text("0::/\n")
    limit("memory/docker/memory.limit_in_bytes", "max")
    limit("memory.max", "7000000000")
    assert silo._usable_memory_bytes() == min(7e9, machine or np.inf)


def test_trials_in_solver_and_the_memory_limit_are_checked() -> None:
    """trials_in_solver is a positive integer, solve_memory_gb positive."""
    with pytest.raises(ValueError):
        SiloExecution(trials_in_solver=0)
    with pytest.raises(ValueError):
        SiloExecution(trials_in_solver=2.5)
    with pytest.raises(ValueError):
        SiloExecution(solve_memory_gb=0.0)
    assert SiloExecution().trials_in_solver == 2


def _same_outputs(one: Path, other: Path) -> None:
    """Check that two sessions' results files and summaries are equal."""
    a, b = SiloSession.open(one), SiloSession.open(other)
    ra, rb = _all_results(a), _all_results(b)
    assert ra.keys() == rb.keys() and ra
    for key in ra:
        for name, value in ra[key].items():
            np.testing.assert_array_equal(value, rb[key][name])
    _equal(
        _summary(a.out_dir / "experiment_summary.h5"),
        _summary(b.out_dir / "experiment_summary.h5"),
    )


def _counting(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the trials in the solver wherever the run decides whether to wait.

    Returns
    -------
    list[int]
        Filled with the counts as the run goes.
    """
    seen = []
    real = silo._keep_waiting

    def keep(pending: list, depth: int) -> bool:
        """Note how many trials are in the solver, then decide as the run does.

        Returns
        -------
        bool
            The run's own decision.
        """
        seen.append(len(pending))
        return real(pending, depth)

    monkeypatch.setattr(silo, "_keep_waiting", keep)
    return seen


@pytest.mark.parametrize(
    "depth, memory, most",
    [(1, None, 1), (4, None, 4), (4, 1e-12, 2)],
)
def test_streamed_run_reaches_its_depth_and_gives_the_same_results(
    tmp_path: Path,
    fake: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    depth: int,
    memory: float | None,
    most: int,
) -> None:
    """With slow subproblems, the run keeps as many trials in the solver as allowed, no more.

    The solver is two threads of this process whose subproblems take at least 0.2 s each (the
    loads are immediate), so that trials pile up; the memory limit keeps it at two. The results
    files and summaries are those of the default run.
    """
    import concurrent.futures as cf

    from giant_python.pipeline import silo_solve

    ex = replace(EX, solver_workers=2, load_workers=3)
    real_solve = silo_solve._solve_timed

    def slow(*args: object) -> tuple:
        """Solve a subproblem after a pause, both timed.

        Returns
        -------
        tuple
            The real task's result and the seconds of the pause and the solve.
        """
        import time

        t0 = time.perf_counter()
        time.sleep(0.2)
        result, _ = real_solve(*args)
        return result, time.perf_counter() - t0

    monkeypatch.setattr(silo_solve, "_pool", lambda ex, options: cf.ThreadPoolExecutor(2))
    monkeypatch.setattr(silo_solve, "_solve_timed", slow)
    two = make_session(tmp_path / "two")
    silo.run_silo(two, PARAMS, ex)
    seen = _counting(monkeypatch)
    other = make_session(tmp_path / "other")
    deeper = replace(ex, trials_in_solver=depth, solve_memory_gb=memory)
    report = silo.run_silo(other, PARAMS, deeper)
    assert max(seen) == most
    loaded = [e for e in report["trials"] if "load" in e]
    solved = [e for e in loaded if "busy" in e]  # trials too short to extract have no subproblems
    assert len(solved) == 4 and all(e["busy"] >= e["largest"] >= 0.2 for e in solved)
    _same_outputs(two, other)


def test_streamed_run_in_solver_processes_is_the_same_with_four_trials(
    tmp_path: Path,
    fake: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two solver processes (the timed task is sent to them): the results of the default run."""
    ex = replace(EX, solver_workers=2, load_workers=3)
    two = make_session(tmp_path / "two")
    silo.run_silo(two, PARAMS, ex)
    seen = _counting(monkeypatch)
    other = make_session(tmp_path / "other")
    report = silo.run_silo(other, PARAMS, replace(ex, trials_in_solver=4))
    assert max(seen) <= 4  # these trials are solved quickly: fewer may be in the solver
    solved = [e for e in report["trials"] if "busy" in e]
    assert len(solved) == 4 and all(e["busy"] >= e["largest"] > 0 for e in solved)
    _same_outputs(two, other)


def test_a_trial_failing_at_the_end_leaves_the_later_trials_written(
    tmp_path: Path,
    fake: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A solve that fails while the run writes its last trials: the later trials are still written.

    Every trial is still in the solver when the loop ends (depth 8); path 2's first trial fails a
    second after it was submitted, so the error comes up while the remaining trials are drained.
    """
    import concurrent.futures as cf
    import threading

    from giant_python.pipeline import silo_solve

    monkeypatch.setattr(silo_solve, "_pool", lambda ex, options: cf.ThreadPoolExecutor(2))
    real_submit = silo._submit
    calls = []

    def submit(
        subs: list, sp: object, options: object, pool: object, done: silo._Done | None = None
    ) -> tuple[list, list]:
        """Submit as the run does; path 2's first trial gets a subproblem that fails later.

        Returns
        -------
        tuple of (list, list)
            The futures (one replaced by the failing one) and the results solved here.
        """
        futures, results = real_submit(subs, sp, options, pool, done)
        calls.append(len(subs))
        if len(calls) == 4 and futures:  # units: (0, 0), (0, 1), (0, 2), then (1, 0)
            bad = cf.Future()
            bad.add_done_callback(done.add)
            threading.Timer(1.0, bad.set_exception, (RuntimeError("solver failed"),)).start()
            futures = [bad, *futures[1:]]
        return futures, results

    monkeypatch.setattr(silo, "_submit", submit)
    root = make_session(tmp_path / "s")
    ex = replace(EX, solver_workers=2, load_workers=3, trials_in_solver=8)
    with pytest.raises(RuntimeError, match="solver failed"):
        silo.run_silo(root, PARAMS, ex)
    session = SiloSession.open(root)
    assert calls[3] > 0 and not session.results_file(1, 0).exists()
    assert session.results_file(0, 0).exists() and session.results_file(1, 1).exists()
