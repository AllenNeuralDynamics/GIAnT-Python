"""SILo's solve stage: containers' subproblems solved into results files.

A solver instance needs a job file and the containers it names, nothing
else (no raw data, no SLAP2 reader, no trial table). :func:`dispatch`
writes the job files: shards of about equal estimated work, as contiguous
ranges of each container's subproblems. :func:`solve_job` runs one;
:func:`solve_containers` runs whole containers on this machine.

Each subproblem is solved on its own (MATLAB's algorithm, converged fits),
so the results do not depend on how the subproblems were split into jobs
or ranges, or on how many processes solved them (given the same threads
per process, precision and device).

Job file (JSON)::

    {"format": "giant-silo-job", "format_version": 1,
     "job": 0, "n_jobs": 4,
     "params": {... SiloParams ...},
     "solver": {"device": "cpu", "dtype": "float64", "batch_bytes": null},
     "items": [{"container": "path1_trial0001.h5",
                "container_hash": "...", "span": [0, 46],
                "results": "path1_trial0001_s0000-0045.h5",
                "work": 1.2e9}, ...],
     "work": 5.0e9, "estimated_seconds": 4000.0}

span is [first, stop) in the container's subproblem order; names
are relative to the containers' and results' folders given at run time.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import numpy.typing as npt

from ..models.params import SiloExecution, SiloParams
from .silo_session import (
    SiloSession,
    attr,
    make_pool,
    skip_hash,
    stage_hash,
)

if TYPE_CHECKING:
    from ..extraction.raster.container import Container
    from ..extraction.raster.solver import SolverOptions, SubproblemResult
    from ..extraction.raster.solver_setup import SolverParams, Subproblem
    from .silo import _ContainerView

JOB_FORMAT = "giant-silo-job"
JOB_VERSION = 1

SECONDS_PER_WORK = 8e-7
"""Estimated solve time per unit of :func:`subproblem_work` for one solver
process of 4 threads on the CPU (780125 on a 16-core Threadripper: about
120 s per trial-path of 5.9e8 work with 4 such processes, the trial loader
running beside them). A job's estimated_seconds is for one such
process; P processes take about 1/P of it. A guide for shard sizes only."""


def subproblem_work(n_pixels: npt.ArrayLike, n_sources: npt.ArrayLike, n_frames: int) -> np.ndarray:
    """Estimated cost of subproblems: pixels x frames x (sources + 1).

    The fits' arrays are pixels x frames, and the footprint and activity
    fits grow with the sources.

    Returns
    -------
    np.ndarray
        Estimated work per subproblem (broadcast of n_pixels and n_sources), as float64.
    """
    return (
        np.asarray(n_pixels, np.float64)
        * float(n_frames)
        * (np.asarray(n_sources, np.float64) + 1.0)
    )


def effective_batch(options: SolverOptions) -> Optional[float]:
    """Return the batch size the solver uses.

    That is batch_bytes, or on a GPU its default of 2e8
    (solve_subproblems); None (one subproblem at a time) on the CPU.
    Subproblems are batched exactly when this is not None, whatever the number
    of processes.

    Returns
    -------
    float or None
        The batch size in bytes, or None when subproblems are solved one at a time.
    """
    if options.batch_bytes is not None:
        return float(options.batch_bytes)
    return None if str(options.device).split(":")[0] == "cpu" else 2e8


def _solve_record(params: SiloParams, options: SolverOptions) -> dict:
    """Collect what a results file depends on besides its container and range.

    Returns
    -------
    dict
        The stage, the solve-stage settings and the solver options (device,
        dtype, effective batch bytes, iteration limits and tolerances).
    """
    return {
        "stage": "solve",
        "settings": params.stage_settings("solve"),
        "solver": {
            "device": str(options.device).split(":")[0],
            "dtype": options.dtype,
            "batch_bytes": effective_batch(options),
            "max_iter": options.max_iter,
            "fit_max_iter": options.fit_max_iter,
            "ftol": options.ftol,
            "cg_iter": options.cg_iter,
        },
    }


def solve_settings(params: SiloParams, options: SolverOptions) -> str:
    """Hash of how subproblems are solved.

    The same for every results file of one run; recorded as
    solve_settings.

    Returns
    -------
    str
        The settings hash.
    """
    return stage_hash(_solve_record(params, options))


def solve_hash(
    params: SiloParams, options: SolverOptions, container_hash: str, span: Sequence[int]
) -> str:
    """Hash the settings of a results file.

    How, which container, which subproblems.

    Returns
    -------
    str
        The hash over the solve record, container_hash and span.
    """
    return stage_hash({
        **_solve_record(params, options),
        "container": container_hash,
        "span": [int(span[0]), int(span[1])],
    })


def with_f0_frames(subs: list, discard: npt.ArrayLike, params: SiloParams) -> list:
    """Give a trial's subproblems the frames their F0 images average.

    See :func:`~giant_python.extraction.raster.solver_setup.f0_image_frames`;
    only when the run makes F0 images (params.f0_im_trim_s).

    Returns
    -------
    list
        subs, with f0_frames set on each subproblem when F0 images are made.
    """
    from ..extraction.raster.solver_setup import f0_image_frames

    if params.f0_im_trim_s is None or not subs:
        return subs
    frames = f0_image_frames(discard, params.f0_im_trim_s, params.analyze_hz)
    for sub in subs:
        sub.f0_frames = frames
    return subs


def _solve_one(sub: Subproblem, params: SolverParams, options: SolverOptions) -> SubproblemResult:
    """Solve one subproblem (a pool task).

    Returns
    -------
    SubproblemResult
        The solved subproblem.
    """
    from ..extraction.raster.solver import solve_subproblem

    return solve_subproblem(sub, params, options)


def solve_subproblem_list(
    subs: Sequence[Subproblem],
    params: SolverParams,
    options: SolverOptions,
    pool: cf.Executor | None = None,
) -> list:
    """Solve subproblems, in a pool if given; results in input order.

    When the solver batches (:func:`effective_batch`: always on a GPU)
    they are solved together here, with or without a pool, so the results
    do not depend on the number of processes. Larger subproblems are
    submitted first.

    Returns
    -------
    list
        One result per subproblem, in input order (empty when there are none).
    """
    from ..extraction.raster.solver import solve_subproblems

    if not subs:
        return []
    if effective_batch(options) is not None or pool is None:
        return solve_subproblems(list(subs), params, options)
    order = np.argsort(
        [-s.n_pixels * s.n_frames * (s.n_sources + 1) for s in subs],
        kind="stable",
    )
    futures = {int(i): pool.submit(_solve_one, subs[i], params, options) for i in order}
    return [futures[i].result() for i in range(len(subs))]


def solve_science(params: SiloParams) -> str:
    """Hash of the scientific solve settings alone.

    Recorded as solve_science; the collect stage checks it against its own.

    Returns
    -------
    str
        The settings hash.
    """
    return stage_hash({"solve": params.stage_settings("solve")})


def results_attrs(
    container: Container | _ContainerView,
    name: str,
    container_hash: str,
    span: Sequence[int],
    n_sub: int,
    extracted: bool,
    h: str,
    params: SiloParams,
    options: SolverOptions,
) -> dict:
    """Attributes of a results file.

    Besides the settings hash and the container's identity it records
    solve_settings (:func:`solve_settings`), solve_science
    (:func:`solve_science`) and plan_hash (the plan the container was
    made from), which the collect stage checks, and, when the solver used
    the container's network baseline (a baseline_mode other than
    'fit'), network_baseline (JSON: its identity).

    Returns
    -------
    dict
        The attributes: settings hash, solve hashes, plan hash, container name and hash,
        source path and trial, subproblem/pixel/source counts, photon scale, extracted
        flag and span, plus network_baseline when it applies.
    """
    src = getattr(container, "source", {}) or {}
    cparams = getattr(container, "params", {}) or {}
    plan_hash = cparams.get("plan", "")
    extra = {}
    if cparams.get("baseline") and params.baseline_mode != "fit":
        # only a baseline the solver used ('fit' ignores the container's)
        extra["network_baseline"] = json.dumps(cparams["baseline"], sort_keys=True)
    return {
        "settings_hash": h,
        "solve_settings": solve_settings(params, options),
        "solve_science": solve_science(params),
        "plan_hash": str(plan_hash or ""),
        "container": name,
        "container_hash": container_hash,
        "path": int(src.get("path", 0)),
        "trial": int(src.get("trial", 0)),
        "n_subproblems": int(n_sub),
        "n_pixels": int(container.pixel_rc.shape[0]),
        "n_sources": int(container.sources_rc.shape[0]),
        "photon_scale": float(container.photon_scale),
        "extracted": int(extracted),
        "span": np.asarray(span, np.int64),
        **extra,
    }


def check_container(container: Container, params: SiloParams, name: str) -> None:
    """Refuse to solve a container with other settings than it was prepared for.

    That is, other baseline settings or another footprint support, or without
    the baseline the solver's mode needs.

    Raises
    ------
    ValueError
        If the container was prepared with another baseline_source or valid_kernel
        than params, lacks the network baseline that the solver's mode needs, or has
        one that mode 'fit' does not use.
    """
    used = (container.params or {}).get("baseline_source", "median")
    if used != params.baseline_source:
        raise ValueError(
            f"{name} was prepared with baseline_source={used!r}, these "
            f"settings have {params.baseline_source!r}: give every stage "
            f"the same settings (e.g. --baseline {used})"
        )
    support = int((container.params or {}).get("valid_kernel", 3))
    if support != params.valid_kernel:
        # its subproblems are the plan's groups, made for that support
        raise ValueError(
            f"{name} was prepared with valid_kernel={support}, these "
            f"settings have {params.valid_kernel}: give every stage the "
            f"same settings (e.g. --valid-kernel {support})"
        )
    if params.baseline_mode != "fit" and not container.baseline_filled:
        raise ValueError(
            f"{name} has no network baseline; baseline_mode "
            f"{params.baseline_mode!r} needs one (prepare it with the "
            "network's baselines)"
        )
    if params.baseline_mode == "fit" and container.baseline_filled:
        # its settings hash covers the baseline, which 'fit' does not use:
        # collect would take the results for stale
        raise ValueError(
            f"{name} was prepared with the network's baseline for a mode "
            "that uses it; these settings have baseline_mode 'fit': give "
            "every stage the same settings (or prepare it again)"
        )


def solve_container(
    container_path: str | Path,
    out_path: str | Path,
    params: SiloParams,
    options: SolverOptions,
    span: Sequence[int] | None = None,
    pool: cf.Executor | None = None,
    overwrite: bool = False,
) -> Optional[dict]:
    """Solve subproblems of one container into a results file.

    Parameters
    ----------
    container_path : str or Path
        The container (read once, whole).
    out_path : str or Path
        The results file.
    params : SiloParams
        Scientific settings (the solver's are derived from them).
    options : SolverOptions
        How the fits run.
    span : (int, int), optional
        Subproblems first to stop - 1 (default: all).
    pool : Executor, optional
        Workers to solve subproblems in.
    overwrite : bool
        Redo a results file made with the same settings.

    Returns
    -------
    dict or None
        seconds and the number solved; None if skipped (up to date).

    Raises
    ------
    ValueError
        If span is not within the container's subproblems.
    """
    from ..extraction.raster.container import read_container
    from ..extraction.raster.results import (
        TrialRecord,
        subproblem_results,
        write_results,
    )

    container_path, out_path = Path(container_path), Path(out_path)
    chash = attr(container_path, "settings_hash")
    t0 = time.perf_counter()
    c = read_container(container_path, data=False)
    check_container(c, params, container_path.name)
    n_sub = c.n_subproblems
    span = (0, n_sub) if span is None else (int(span[0]), int(span[1]))
    if not 0 <= span[0] <= span[1] <= n_sub:
        raise ValueError(f"span {span} is outside 0..{n_sub}")
    h = solve_hash(params, options, chash, span)
    if not overwrite and attr(out_path, "settings_hash") == h:
        return None
    extracted = c.frame_lines.size >= params.min_frames
    sp = params.solver_params()
    subs, idx = [], []
    if extracted and span[1] > span[0]:
        c = read_container(container_path, data=True)
        idx = list(range(*span))
        subs = with_f0_frames([c.subproblem(k, sp) for k in idx], c.discard, params)
    results = solve_subproblem_list(subs, sp, options, pool)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_results(
        out_path,
        TrialRecord.from_trial(c),
        subproblem_results(subs, results, idx),
        results_attrs(
            c,
            container_path.name,
            chash,
            span,
            n_sub,
            extracted,
            h,
            params,
            options,
        ),
    )
    return {"seconds": time.perf_counter() - t0, "solved": len(subs)}


def _containers(session: SiloSession) -> list:
    """Containers of the session's planned, valid trial-paths.

    Returns
    -------
    list
        ((path, trial), container_file) pairs for the containers to solve.

    Raises
    ------
    FileNotFoundError
        If a trial-path's container does not exist (it was not prepared).
    """
    from .silo import _valid_units

    out = []
    for d, t in _valid_units(session):
        f = session.container_file(d, t)
        plan_hash = attr(session.plan_file(d), "settings_hash")
        if skip_hash(session.skip_file(d, t), "plan_hash") == plan_hash:
            continue  # marked as without data for this plan
        if f.exists():
            out.append(((d, t), f))
        else:
            raise FileNotFoundError(f"not prepared: {f}")
    return out


def _partition(costs: np.ndarray, n: int) -> list:
    """Cut a sequence into at most n contiguous parts of about equal total cost.

    Returns the parts' [start, stop).

    Returns
    -------
    list
        (start, stop) index pairs of the parts (empty when costs is empty).
    """
    total = float(costs.sum())
    if costs.size == 0:
        return []
    n = max(1, min(n, costs.size))
    edges = [0]
    csum = np.cumsum(costs)
    for j in range(1, n):
        target = total * j / n
        cut = int(np.searchsorted(csum, target))
        # the nearer of the two cuts around the target
        if cut < costs.size and cut > edges[-1]:
            below = csum[cut - 1] if cut > 0 else 0.0
            if target - below > csum[cut] - target:
                cut += 1
        cut = max(cut, edges[-1] + 1)
        if cut >= costs.size:
            break
        edges.append(cut)
    edges.append(costs.size)
    return list(zip(edges[:-1], edges[1:]))


def dispatch(
    session: SiloSession,
    params: SiloParams,
    machines: int,
    execution: Optional[SiloExecution] = None,
) -> list:
    """Write job files: shards of about equal estimated work.

    The session's subproblems (containers in path and trial order, each
    container's in its order) are cut into machines contiguous parts
    of about equal :func:`subproblem_work`; each part is a job, holding a
    range of subproblems of each container it touches. Earlier job files
    in the folder are removed.

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    machines : int
        Number of jobs (solver instances).
    execution : SiloExecution, optional
        Device, precision and batch size recorded for the solvers.

    Returns
    -------
    list of Path
        The job files.

    Raises
    ------
    ValueError
        If machines is less than 1.
    """
    from ..extraction.raster.container import read_container

    if machines < 1:
        raise ValueError("machines must be at least 1")
    ex = execution or SiloExecution()
    options = ex.solver_options()
    entries = []  # (container file, container hash, k, work)
    for _, f in _containers(session):
        c = read_container(f, data=False)
        check_container(c, params, f.name)
        h = attr(f, "settings_hash")
        n_px = [p.size for p in c.subproblem_pixels]
        n_src = [s.size for s in c.subproblem_sources]
        work = subproblem_work(n_px, n_src, c.frame_lines.size)
        if c.frame_lines.size < params.min_frames or not len(work):
            # nothing to solve: one empty item writes the trial's record
            entries.append((f, h, c.n_subproblems, None, 0.0))
            continue
        for k, w in enumerate(work):
            entries.append((f, h, c.n_subproblems, k, float(w)))
    costs = np.array([e[4] for e in entries]) + 1.0
    parts = _partition(costs, machines)
    jobs_dir = session.jobs_dir
    jobs_dir.mkdir(parents=True, exist_ok=True)
    for old in jobs_dir.glob("job_*.json"):
        old.unlink()
    files = []
    for j, (a, b) in enumerate(parts):
        items: list = []
        for f, h, n_sub, k, w in entries[a:b]:
            if items and items[-1]["container"] == f.name and k is not None:
                items[-1]["span"][1] = k + 1
                items[-1]["work"] += w
                continue
            span = [0, n_sub] if k is None else [k, k + 1]
            items.append({
                "container": f.name,
                "container_hash": h,
                "span": span,
                "work": w,
            })
        for it in items:
            whole = it["span"] == [0, _n_sub(entries, it["container"])]
            it["results"] = (
                Path(it["container"]).stem
                + ("" if whole else "_s%04d-%04d" % (it["span"][0], it["span"][1] - 1))
                + ".h5"
            )
        work = sum(it["work"] for it in items)
        job = {
            "format": JOB_FORMAT,
            "format_version": JOB_VERSION,
            "job": j,
            "n_jobs": len(parts),
            "params": asdict(params),
            "solver": {
                "device": options.device,
                "dtype": options.dtype,
                "batch_bytes": options.batch_bytes,
            },
            "items": items,
            "work": work,
            "estimated_seconds": work * SECONDS_PER_WORK,
        }
        path = jobs_dir / f"job_{j:04d}.json"
        path.write_text(json.dumps(job, indent=1), encoding="utf-8")
        files.append(path)
    return files


def _n_sub(entries: list, name: str) -> int:
    """Subproblems of a container in the dispatch list.

    Returns
    -------
    int
        The container's subproblem count, or 0 if it is not in entries.
    """
    for f, _, n_sub, _, _ in entries:
        if f.name == name:
            return n_sub
    return 0


def read_job(path: str | Path) -> dict:
    """Read and check a job file.

    Returns
    -------
    dict
        The parsed job.

    Raises
    ------
    ValueError
        If the file is not a SILo job file or its job format is newer than supported.
    """
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    if job.get("format") != JOB_FORMAT:
        raise ValueError(f"{path} is not a SILo job file")
    if int(job.get("format_version", 0)) > JOB_VERSION:
        raise ValueError(f"{path}: job format {job['format_version']} is newer")
    return job


def solve_job(
    job_file: str | Path,
    containers_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    execution: Optional[SiloExecution] = None,
) -> dict:
    """Run one job file (stage solve on one machine).

    Parameters
    ----------
    job_file : str or Path
        The job.
    containers_dir, results_dir : str or Path, optional
        Where the containers are and the results go (default: the job
        folder's siblings containers and results).
    execution : SiloExecution, optional
        Processes and threads to solve with (the job's device, precision
        and batch size are used).

    Returns
    -------
    dict
        Per item: seconds (None if up to date); total seconds.

    Raises
    ------
    ValueError
        If a container's settings hash differs from the one the job was made for.
    """
    from ..extraction.raster.solver import SolverOptions

    job_file = Path(job_file)
    job = read_job(job_file)
    root = job_file.parent.parent
    containers_dir = Path(containers_dir or root / "containers")
    results_dir = Path(results_dir or root / "results")
    ex = execution or SiloExecution()
    # job files written before valid_kernel existed were made for MATLAB's
    # 3 x 3 support (their containers record none, which means 3), not for
    # today's default
    params = SiloParams(**{"valid_kernel": 3, **job["params"]})
    options = SolverOptions(**job["solver"])
    t0 = time.perf_counter()
    done = {}
    pool = _pool(ex, options)
    try:
        for it in job["items"]:
            f = containers_dir / it["container"]
            h = attr(f, "settings_hash")
            if h != it["container_hash"]:
                raise ValueError(
                    f"{f} is not the container the job was made for (settings hash differs)"
                )
            done[it["results"]] = solve_container(
                f,
                results_dir / it["results"],
                params,
                options,
                it["span"],
                pool,
                ex.overwrite,
            )
    finally:
        if pool is not None:
            pool.shutdown()
    return {"items": done, "seconds": time.perf_counter() - t0}


def solve_containers(
    session: SiloSession,
    params: SiloParams,
    execution: Optional[SiloExecution] = None,
) -> dict:
    """Solve every container of a session here, one results file each.

    Returns
    -------
    dict
        The solve_container outcome of each container, keyed by container file name.
    """
    ex = execution or SiloExecution()
    options = ex.solver_options()
    done = {}
    pool = _pool(ex, options)
    try:
        for (d, t), f in _containers(session):
            done[f.name] = solve_container(
                f,
                session.results_file(d, t),
                params,
                options,
                None,
                pool,
                ex.overwrite,
            )
    finally:
        if pool is not None:
            pool.shutdown()
    return done


def _pool(ex: SiloExecution, options: SolverOptions) -> cf.ProcessPoolExecutor | None:
    """Make a pool of solver processes, or None to solve here.

    None when one process is asked for, or with batches; this process's
    threads are then set to solver_threads.

    Returns
    -------
    cf.ProcessPoolExecutor or None
        The pool, or None to solve in this process.
    """
    if ex.solver_workers > 1 and effective_batch(options) is None:
        return make_pool(ex.solver_workers, ex.solver_threads)
    thread_env(ex.solver_threads)
    return None


def thread_env(threads: int) -> None:
    """Set this process's thread counts (before the solver runs)."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(threads)
    import torch

    torch.set_num_threads(threads)
