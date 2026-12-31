"""The F0 network's baselines for SILo (stage baseline).

slap2-f0 predict-registered (slap2-F0-network) writes one
<trial>_BASELINE-80Hz.h5 per registered trial-path. GIAnT-Python does
not import slap2-f0: :func:`predict_baselines` runs its command line, when
it is installed, for the trial-paths whose baseline file is missing
(giant silo --f0-ckpt PATH). Elsewhere (Code Ocean) the prediction is
its own step and the files are given with --baseline-dir.

slap2-f0's files record only how frames were discarded (their attributes
motion_discards and its thresholds, since December 2026), not the rest of
the trial's preparation (channel, NaN threshold). :func:`predict_baselines`
therefore writes a record beside each file it makes (<trial>_BASELINE-80Hz.json: those settings,
the movie, alignment and baseline files' identities, and the checkpoint's
SHA-256 at prediction time), and :func:`check_baseline_record` refuses a
baseline whose record does not fit the run. A file without a record (made
elsewhere) is used as it is: its checkpoint is then known only by the
path and step the file names.

Files are identified by name, size and modification time. A record written
with digests=True also holds each file's SHA-256, so that it still
identifies the files after they are copied or moved (a Code Ocean data
asset's files carry their upload times): a file whose modification time
differs is then accepted if its content has the recorded SHA-256.

In a two-colour recording that the run unmixes, the prediction reads the
activity channel without the other channel's bleed-through
(:func:`f0_unmix_alpha`, slap2-f0's --unmix_alpha). The files say so
themselves (attribute unmix_alpha), so it is not in the record: baselines
predicted from the channel as recorded are used with a warning
(:func:`check_baseline_unmixing`), but one session does not mix the two.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import warnings
from collections.abc import Iterable
from pathlib import Path, PurePath

from ..models.params import SiloParams
from .silo_session import SiloSession

F0_COMMAND = "slap2-f0"
"""The slap2-F0-network command line (found on the PATH)."""

RECORD_FORMAT = "giant-silo-baseline-record"

# the run's settings that the prediction prepares the trial with
_PREDICTION_SETTINGS = (
    "activity_channel",
    "nan_thresh",
    "motion_thresh",
    "discard_initial_s",
)

# and, with the focal-shift discards, how they discard frames
_FOCUS_SETTINGS = ("motion_discards", "focus_loss_thresh", "focus_z_thresh")

_SHA_CACHE: dict = {}


def file_sha256(path: str | Path) -> str:
    """Return a file's SHA-256 (cached per path, size and modification time).

    Returns
    -------
    str
        The hexadecimal SHA-256 digest of the file's content.
    """
    path = Path(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def checkpoint_identity(path: str | Path) -> dict:
    """Return a checkpoint's name, size and SHA-256.

    The SHA-256 is cached per path, size and
    modification time.

    Returns
    -------
    dict
        name, size (bytes) and sha256 of the checkpoint file.
    """
    path = Path(path)
    sha = file_sha256(path)
    return {"name": path.name, "size": path.stat().st_size, "sha256": sha}


def baseline_path(baseline_dir: str | Path, movie: Path) -> Path:
    """Return the network baseline file of a registered movie.

    Returns
    -------
    Path
        The baseline file in baseline_dir for movie.
    """
    from ..extraction.raster.baseline_map import baseline_file

    return baseline_file(baseline_dir, Path(movie).name)


def f0_command(command: str | None = None) -> str:
    """Return the slap2-f0 executable: command or slap2-f0 on the PATH.

    Returns
    -------
    str
        The path of the executable.

    Raises
    ------
    FileNotFoundError
        If it is not found.
    """
    found = shutil.which(command or F0_COMMAND)
    if found is None:
        raise FileNotFoundError(
            f"{command or F0_COMMAND!r} not found: install slap2-F0-network "
            "(slap2-f0) or give its executable (--f0-command), or give the "
            "baselines' folder (--baseline-dir)"
        )
    return found


def record_path(baseline: Path) -> Path:
    """Return the record of a baseline file (<trial>_BASELINE-80Hz.json).

    Returns
    -------
    Path
        The record file beside baseline.
    """
    return Path(baseline).with_suffix(".json")


def _file_id(path: Path) -> dict:
    """Return a file's identity (name, size, modification time).

    Returns
    -------
    dict
        The file's identity (see :func:`~giant_python.pipeline.silo_session.file_id`).
    """
    from .silo_session import file_id

    return file_id(Path(path))


def _identity(path: Path, digest: bool) -> dict:
    """Return a file's identity for a record.

    This is :func:`_file_id`, with its SHA-256
    when digest.

    Returns
    -------
    dict
        The file's identity, with sha256 when digest.
    """
    out = _file_id(path)
    if digest:
        out["sha256"] = file_sha256(path)
    return out


def same_file(recorded: dict | None, path: Path) -> bool:
    """Return whether a recorded identity is path's.

    It is when the file has the same name and size,
    and the same modification time, or (a file moved or copied since, e.g.
    into a data asset, whose files carry their upload times) the same
    SHA-256 when the record has one.

    Returns
    -------
    bool
        True if the recorded identity is path's.
    """
    if not recorded:
        return False
    now = _file_id(path)
    if recorded.get("name") != now["name"] or recorded.get("size") != now["size"]:
        return False
    if recorded.get("mtime_ns") == now["mtime_ns"]:
        return True
    sha = recorded.get("sha256")
    return bool(sha) and sha == file_sha256(path)


def prediction_settings(params: SiloParams) -> dict:
    """Return the run's settings that a baseline's prediction depends on.

    With the focal-shift discards (motion_discards 'focus') they include
    motion_discards and its thresholds; recNegErr's rule adds nothing, so
    that records written before December 2026 (recNegErr's discards) still
    fit runs with it.

    Returns
    -------
    dict
        The value of each prediction setting of params, by name.
    """
    out = {n: getattr(params, n) for n in _PREDICTION_SETTINGS}
    if params.focus_rule() is not None:
        out.update({n: getattr(params, n) for n in _FOCUS_SETTINGS})
    return out


def f0_unmix_alpha(session: SiloSession, params: SiloParams) -> float:
    """Return the bleed-through slope that the F0 prediction takes out of the activity channel.

    Returns
    -------
    float
        :meth:`~giant_python.models.params.SiloParams.bleedthrough_slope`
        in a two-channel recording; 0 (the channel as recorded) without a
        matrix, with another number of channels, with f0_unmix=False, or for
        settings without f0_unmix (slap2-F0-network's Code Ocean step before
        December 2026 passes its own).
    """
    if not getattr(params, "f0_unmix", False) or session.num_channels != 2:
        return 0.0
    return params.bleedthrough_slope()


def baseline_unmix_alpha(baseline: str | Path) -> float:
    """Return the bleed-through slope taken out before a baseline file was predicted.

    Returns
    -------
    float
        slap2-f0's attribute unmix_alpha; 0 for a file without it (the
        channel as recorded); NaN for one predicted from a pre-cleaned movie
        (:func:`restore_channel_noise`), which does not say the slope.
    """
    import h5py

    with h5py.File(baseline, "r") as f:
        alpha = float(_plain(f.attrs.get("unmix_alpha", 0.0)))
        if alpha == 0.0 and "sd" in f and "preclean_noise_removed" in f["sd"].attrs:
            return float("nan")
    return alpha


def _same_alpha(made: float, given: float) -> bool:
    """Return whether a baseline file's bleed-through slope is the run's.

    Returns
    -------
    bool
        True for equal slopes (to 1e-6 of them), and for a pre-cleaned movie's
        unknown one (NaN) when the run's is not 0.
    """
    if made != made:
        return given != 0.0
    return abs(made - given) <= 1e-6 * max(abs(made), abs(given))


def check_baseline_unmixing(
    session: SiloSession,
    params: SiloParams,
    baseline_dir: str | Path,
    units: Iterable[tuple[int, int]] | None = None,
) -> str | None:
    """Warn when baselines were not predicted from the channel as this run unmixes it.

    Two cases matter: the run unmixes, and the network read the activity
    channel with the other channel's bleed-through (F0 is then too high
    where that channel is active, and the unmixing subtracts the same signal
    again); or the network read it without, and the run does not unmix.
    Only warns: the run goes on with the files as they are.

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    baseline_dir : str or Path
        The baselines' folder.
    units : iterable of (int, int), optional
        Zero-based (path, trial) pairs (default: every kept one).

    Returns
    -------
    str or None
        The warning; None without a mismatch.
    """
    given = f0_unmix_alpha(session, params)
    made = [baseline_unmix_alpha(f) for f in _existing_baselines(session, baseline_dir, units)]
    other = [a for a in made if not _same_alpha(a, given)]
    if not other:
        return None
    n = f"{len(other)} of {len(made)} F0 baseline files"
    if given == 0.0 and params.bleedthrough_slope() != 0.0:  # f0_unmix=False
        text = (
            f"{n} were predicted without the other channel's bleed-through, but this run "
            "asks for the activity channel as recorded (f0_unmix=False). They fit the "
            "unmixing: leave f0_unmix at its default, or predict them again"
        )
    elif given == 0.0:
        text = (
            f"{n} were predicted without the other channel's bleed-through, but this run "
            "does not unmix the channels: F0 lacks the bleed-through that the activity "
            "channel still has. Set the unmixing_matrix, or predict them again"
        )
    elif any(a == 0.0 for a in other):
        text = (
            f"{n} were predicted from the activity channel as recorded, with the other "
            "channel's bleed-through: F0 is too high where that channel is active, and "
            "the unmixing takes the same signal out again, so events there come out too "
            "small. Predict them again (remove them; --f0-ckpt, or slap2-f0 "
            f"predict-registered --unmix_alpha {given!r}), or --set f0_unmix=false to "
            "accept them"
        )
    else:
        text = (
            f"{n} were predicted with a bleed-through of {sorted(set(other))}, this run's "
            f"unmixing_matrix has {given:.6g}: predict them again"
        )
    warnings.warn(text, stacklevel=2)
    return text


def _file_discards(baseline: Path) -> dict | None:
    """Return how slap2-f0 says a baseline file's frames were discarded.

    Returns
    -------
    dict or None
        motion_discards and its thresholds as prediction_settings has them
        (focus_loss_thresh and focus_z_thresh, or motion_thresh); None for
        a file that records no rule (slap2-f0 before December 2026, which
        discarded by recNegErr).
    """
    import h5py

    with h5py.File(baseline, "r") as f:
        a = dict(f.attrs)
    rule = a.get("motion_discards")
    if rule is None:
        return None
    rule = rule.decode() if isinstance(rule, bytes) else str(rule)
    if rule == "focus":
        return {
            "motion_discards": "focus",
            "focus_loss_thresh": float(a.get("focus_loss_thresh", float("nan"))),
            "focus_z_thresh": float(a.get("focus_z_thresh", float("nan"))),
        }
    return {"motion_discards": rule, "motion_thresh": float(a.get("motion_thresh", float("nan")))}


def _check_file_discards(baseline: Path, params: SiloParams) -> None:
    """Refuse a baseline file without a record whose frames were discarded otherwise.

    A file that records no rule (made before December 2026, by recNegErr)
    is used with a warning when the run discards by the loss of in-focus
    structure.

    Raises
    ------
    ValueError
        If the file records another rule or other thresholds than the run's.
    """
    made = _file_discards(baseline)
    rule = params.focus_rule()
    if rule is None:
        given = {"motion_discards": "recnegerr", "motion_thresh": float(params.motion_thresh)}
    else:
        given = {
            "motion_discards": "focus",
            "focus_loss_thresh": float(rule.loss_thresh),
            "focus_z_thresh": float(rule.z_thresh),
        }
    if made is None:
        if rule is not None:
            warnings.warn(
                "baseline files that record no discard rule (slap2-f0 before December "
                "2026, which discarded frames by recNegErr) are used with this run's "
                "focal-shift discards; predict them again for the same frames"
            )
        return
    if made != given:
        raise ValueError(
            f"{Path(baseline).name} was predicted with frames discarded by {made}, "
            f"this run discards by {given}: predict it again (remove it), or give "
            "the run the same rule (--set motion_discards=...)"
        )


def _pooled_paths(alignment: Path, params: SiloParams, digest: bool) -> list | None:
    """Return the trial's other paths whose loss the focal-shift discards pool.

    The discards of a trial-path pool the loss of in-focus structure of
    every path of its trial, so its baseline depends on their registrations
    too.

    Returns
    -------
    list of dict or None
        Per other path (:func:`~giant_python.extraction.raster.discards.trial_paths`):
        its stem and its alignment file's and registered movie's identities
        (:func:`_identity`; movie None without one); None for recNegErr's
        rule, which uses the trial-path alone.
    """
    if params.focus_rule() is None:
        return None
    import h5py

    from ..extraction.raster.discards import trial_paths
    from ..registration.focus import registered_movie

    alignment = Path(alignment)
    moco = alignment.parent
    stems, me = trial_paths(moco, alignment.name.removesuffix("_ALIGNMENTDATA.h5"))
    out = []
    for i, other in enumerate(stems):
        if i == me:
            continue
        adata = moco / f"{other}_ALIGNMENTDATA.h5"
        with h5py.File(adata, "r") as f:
            hz = float(f["alignHz"][()].ravel()[0]) if "alignHz" in f else None
        movie = registered_movie(moco, other, hz)
        out.append({
            "stem": other,
            "alignment": _identity(adata, digest),
            "movie": None if movie is None else _identity(movie, digest),
        })
    return out


def _check_pooled_paths(recorded: list | None, alignment: Path, params: SiloParams) -> str | None:
    """Return why the trial's other paths differ from those a baseline was predicted with.

    Returns
    -------
    str or None
        None when they are the same paths with the same files (by
        :func:`same_file`), or the rule is recNegErr's.
    """
    now = _pooled_paths(alignment, params, False)
    if now is None:
        return None
    if recorded is None:
        return "the record does not list the trial's other paths"
    if [r.get("stem") for r in recorded] != [n["stem"] for n in now]:
        return (
            f"the trial's paths were {[r.get('stem') for r in recorded]}, "
            f"now {[n['stem'] for n in now]}"
        )
    moco = Path(alignment).parent
    for rec, cur in zip(recorded, now):
        if not same_file(rec.get("alignment"), moco / cur["alignment"]["name"]):
            return f"{cur['stem']}'s alignment file changed (registered again?)"
        if (rec.get("movie") is None) != (cur["movie"] is None) or (
            cur["movie"] is not None and not same_file(rec["movie"], moco / cur["movie"]["name"])
        ):
            return f"{cur['stem']}'s registered movie changed"
    return None


def write_baseline_record(
    baseline: Path,
    movie: Path,
    alignment: Path,
    params: SiloParams,
    checkpoint: dict,
    done: bool = True,
    digests: bool = False,
) -> Path:
    """Record how a baseline file was predicted (see the module).

    Written before the prediction runs with done=False (the baseline
    file's identity left empty), so that a file written by a prediction
    that then fails or is stopped still has its settings; and again with
    the file's identity once it is there.

    With digests the baseline, movie and alignment files' identities
    also hold their SHA-256, so that the record still identifies them after
    they are copied or moved to another place (:func:`same_file`), for
    example when the baselines and the registration become data assets.
    With the focal-shift discards the record also lists the trial's other
    paths, whose loss of in-focus structure the discards pool, with their
    alignment files' and movies' identities (:func:`_pooled_paths`).

    Returns
    -------
    Path
        The record file that was written.
    """
    path = record_path(baseline)
    rec = {
        "format": RECORD_FORMAT,
        "baseline": _identity(baseline, digests) if done else None,
        "movie": _identity(movie, digests),
        "alignment": _identity(alignment, digests),
        "settings": prediction_settings(params),
        "checkpoint": checkpoint,
    }
    pooled = _pooled_paths(alignment, params, digests)
    if pooled is not None:
        rec["pooled_paths"] = pooled
    path.write_text(json.dumps(rec, indent=1, sort_keys=True))
    return path


def check_baseline_record(
    baseline: Path, movie: Path | None, alignment: Path, params: SiloParams
) -> dict | None:
    """Return the record of a baseline file, checked against the run.

    Returns
    -------
    dict or None
        The record; None for a file without one (made elsewhere).

    Raises
    ------
    ValueError
        If the record is not of this file (replaced since), or the file was
        predicted with other settings, or from another movie or alignment
        than the run's, or (focal-shift discards) the trial's other paths or
        their files changed since; for a file without a record, if it says
        its frames were discarded otherwise than the run discards them. Files are
        compared by :func:`same_file`: a file moved or copied since
        (another modification time) passes only if the record has its
        SHA-256 and the content still has it.
    """
    path = record_path(baseline)
    if not path.exists():
        _check_file_discards(baseline, params)
        return None
    rec = json.loads(path.read_text())
    again = f"predict {Path(baseline).name} again (remove it and its record)"
    # a record without the file's identity was written before a prediction
    # that did not finish: the file (written whole by slap2-f0) is its
    if rec.get("baseline") is not None and not same_file(rec["baseline"], baseline):
        raise ValueError(
            f"{path.name} does not describe {Path(baseline).name} (replaced "
            f"since?): remove the record, or {again}"
        )
    given = prediction_settings(params)
    if rec.get("settings") != given:
        raise ValueError(
            f"{Path(baseline).name} was predicted with {rec.get('settings')}, "
            f"this run has {given}: {again}"
        )
    for name, f in (("movie", movie), ("alignment", alignment)):
        if f is not None and not same_file(rec.get(name), f):
            raise ValueError(
                f"{Path(baseline).name} was predicted from another {name} "
                f"file than {Path(f).name} is now: {again}"
            )
    why = _check_pooled_paths(rec.get("pooled_paths"), alignment, params)
    if why is not None:
        raise ValueError(
            f"{Path(baseline).name}'s discards pool the trial's other paths, and {why}: {again}"
        )
    return rec


def _units(session: SiloSession, units: Iterable[tuple[int, int]] | None = None) -> list:
    """Return the kept trial-paths (d, t) of units or all.

    Returns
    -------
    list
        The kept (d, t) trial-paths.
    """
    from .silo import _units as kept_units

    return kept_units(session, units)


def _existing_baselines(
    session: SiloSession,
    baseline_dir: str | Path,
    units: Iterable[tuple[int, int]] | None = None,
) -> list:
    """Return the baseline files that exist of units or all kept trial-paths.

    Returns
    -------
    list of Path
        The files, found by the names in the trial table: the registered
        movie itself need not be there (inputs='collect').
    """
    names = [str(session.fn_reg_ds[d, t] or "") for d, t in _units(session, units)]
    files = [
        baseline_path(baseline_dir, Path(PurePath(n.replace("\\", "/")).name)) for n in names if n
    ]
    return [f for f in files if f.is_file()]


def missing_baselines(
    session: SiloSession,
    baseline_dir: str | Path,
    units: Iterable[tuple[int, int]] | None = None,
) -> list:
    """Return the kept trial-paths without a baseline file.

    Returns
    -------
    list
        [(d, t, movie), ...] of the trial-paths without a baseline file.
    """
    out = []
    for d, t in _units(session, units):
        movie = session.movie(d, t)
        if not baseline_path(baseline_dir, movie).exists():
            out.append((d, t, movie))
    return out


def f0_movie(moco_dir: str | Path, stem: str) -> Path | None:
    """Return the registered movie of a trial that predict-registered reads.

    It is the
    .tif or .h5, the newer where both exist (slap2-f0's
    registered_movies).

    Returns
    -------
    Path or None
        The movie, or None if the trial has neither.
    """
    chosen = None
    for ext in (".tif", ".h5"):
        p = Path(moco_dir) / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz{ext}"
        if p.exists() and (chosen is None or p.stat().st_mtime > chosen.stat().st_mtime):
            chosen = p
    return chosen


def _check_movies(session: SiloSession, todo: list) -> None:
    """Refuse to predict from another movie than SILo reads.

    This is a trial with
    both a TIFF and an HDF5 movie whose newer one is not SILo's.

    Raises
    ------
    ValueError
        If slap2-f0 would read another movie of a trial than SILo does.
    """
    for _, _, movie in todo:
        stem = movie.name[: movie.name.index("_REGISTERED")]
        other = f0_movie(session.moco_dir, stem)
        if other is not None and other.name != movie.name:
            raise ValueError(
                f"slap2-f0 would predict {stem} from {other.name}, SILo "
                f"reads {movie.name}, its alignment file's: remove the other"
            )


def _check_kept(
    session: SiloSession,
    params: SiloParams,
    baseline_dir: str | Path,
    units: Iterable[tuple[int, int]] | None,
    todo: set[tuple[int, int]],
    identity: dict,
) -> None:
    """Check that the baseline files that are kept fit the run.

    Their records
    (:func:`check_baseline_record`), and the checkpoint they were predicted
    with must be this one (by its SHA-256), so that one run does not mix
    the predictions of two models. When others are predicted now (todo),
    all files of the session, also of trials that are not in units, must have
    been predicted from the activity channel with the same bleed-through
    taken out (:func:`f0_unmix_alpha`).

    Raises
    ------
    ValueError
        If a kept baseline file was predicted with another checkpoint, or
        with another bleed-through than the missing ones will be.
    """
    for d, t in _units(session, units):
        if (d, t) in todo:
            continue
        base = baseline_path(baseline_dir, session.movie(d, t))
        rec = check_baseline_record(base, session.movie(d, t), session.alignment(d, t), params)
        made = (rec or {}).get("checkpoint") or {}
        if made.get("sha256") and made["sha256"] != identity["sha256"]:
            raise ValueError(
                f"{base.name} was predicted with another checkpoint "
                f"({made.get('name')}, SHA-256 {made['sha256'][:12]}...) "
                f"than {identity['name']} ({identity['sha256'][:12]}...): "
                "remove it and its record to predict it again, or give "
                "that checkpoint"
            )
    if not todo:
        return
    alpha = f0_unmix_alpha(session, params)
    # the whole session, also when only some trials are predicted
    for base in _existing_baselines(session, baseline_dir):
        had = baseline_unmix_alpha(base)
        if not _same_alpha(had, alpha):
            raise ValueError(
                f"{base.name} was predicted with a bleed-through of {had:g} taken out of "
                f"the activity channel, the missing baselines would be with {alpha:g}: "
                "one session should not mix them. Remove it and its record to predict "
                "it again"
                + (
                    ", or keep the channel as recorded for all (--set f0_unmix=false)"
                    if had == 0.0
                    else ""
                )
            )


def _check_checkpoint(
    session: SiloSession,
    baseline_dir: str | Path,
    units: Iterable[tuple[int, int]] | None,
    ckpt: Path,
) -> None:
    """Warn when existing baseline files name another checkpoint."""
    import h5py

    others = set()
    for d, t in _units(session, units):
        f = baseline_path(baseline_dir, session.movie(d, t))
        if not f.exists():
            continue
        with h5py.File(f, "r") as h:
            name = h.attrs.get("checkpoint")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        if name is not None and Path(str(name)).name != ckpt.name:
            others.add(Path(str(name)).name)
    if others:
        warnings.warn(
            f"baseline files in {baseline_dir} were made with "
            f"{sorted(others)}, not {ckpt.name}; they are used as they are "
            "(remove them to predict them again)"
        )


F0_INDICATOR_ATTRS = {
    "f0_indicator": "name",
    "f0_tau_s": "tau_s",
    "f0_gap": "gap",
    "f0_frame_hz": "frame_hz",
}
"""Attributes of slap2-f0's baseline files that name the checkpoint's indicator, and their keys.

The keys are those of a checkpoint's top-level 'indicator' dict."""


def _plain(value: object) -> object:
    """Return an HDF5 attribute as a Python str, float or int.

    Returns
    -------
    object
        The value (bytes decoded, numpy scalars converted).
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if hasattr(value, "item") and getattr(value, "size", 2) == 1:
        return value.item()
    return value


def baseline_file_indicator(path: str | Path) -> dict:
    """Return the indicator a baseline file was predicted for, as slap2-f0 records it.

    Parameters
    ----------
    path : str or Path
        A <trial>_BASELINE-80Hz.h5 file.

    Returns
    -------
    dict
        name, tau_s, gap and frame_hz from its f0_indicator, f0_tau_s, f0_gap and
        f0_frame_hz attributes, as far as it has them (empty for a file made by a
        released checkpoint, which records none of them).
    """
    import h5py

    with h5py.File(path, "r") as h:
        return {k: _plain(h.attrs[a]) for a, k in F0_INDICATOR_ATTRS.items() if a in h.attrs}


def checkpoint_indicator(ckpt: str | Path) -> dict | None:
    """Return a slap2-f0 checkpoint's indicator dict (name, tau_s, frame_hz, gap).

    The checkpoint is read with torch.load(weights_only=True), so nothing in it
    is executed.

    Parameters
    ----------
    ckpt : str or Path
        The checkpoint.

    Returns
    -------
    dict or None
        Its top-level 'indicator' entry; an empty dict if it has none (a released
        checkpoint); None if it cannot be read that way.
    """
    try:
        import torch

        obj = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - unreadable here: the baseline files' own record decides
        return None
    if not isinstance(obj, dict):
        return None
    info = obj.get("indicator")
    return {k: _plain(v) for k, v in info.items()} if isinstance(info, dict) else {}


def _indicator_text(info: dict) -> str:
    """Describe a checkpoint's or baseline's indicator for a warning.

    Returns
    -------
    str
        The indicator with its decay and blind window, as far as they are recorded.
    """
    from ..calibration.indicators import RELEASED_F0_INDICATOR

    name = info.get("name")
    if not name:
        return (
            f"{RELEASED_F0_INDICATOR} (no indicator recorded: every released F0 "
            f"checkpoint without one is {RELEASED_F0_INDICATOR}'s, 80 Hz, an 8-frame blind window)"
        )
    extra = []
    if info.get("tau_s") is not None:
        extra.append(f"tau {float(info['tau_s']):g} s")
    if info.get("gap") is not None:
        extra.append(f"blind window {int(info['gap'])} frames")
    if info.get("frame_hz") is not None:
        extra.append(f"{float(info['frame_hz']):g} Hz")
    return f"{name}" + (f" ({', '.join(extra)})" if extra else "")


def _mismatch_message(what: str, info: dict, recording: str | None) -> str:
    """Return the warning for an F0 baseline made for another indicator.

    Returns
    -------
    str
        The warning.
    """
    from ..calibration.indicators import DEFAULT_TAU_S, indicator_kinetics
    from ..calibration.unmixing import normalize_indicator

    rec = normalize_indicator(recording)
    if rec == "none":
        rec_text = f"not recorded (SILo assumes iGluSnFR4f, tau_s {DEFAULT_TAU_S} s)"
        use = "the recording's indicator"
    else:
        k = indicator_kinetics(rec)
        rec_text = rec + (f" (tau {k.tau_s:g} s)" if k is not None else "")
        use = rec
    return (
        f"\n*** F0 BASELINE INDICATOR MISMATCH ***\n"
        f"{what} made for {_indicator_text(info)}, but this recording's green-channel "
        f"indicator is {rec_text}. The network's blind window is sized for its "
        f"indicator's decay: events of a slower indicator leak into F0, and SILo's "
        f"events shrink. Predict the baselines with a checkpoint made for {use}. "
        f"SILo runs on with these baselines.\n"
    )


def check_baseline_indicator(
    recording_indicator: str | None,
    files: Iterable[str | Path] = (),
    ckpt: str | Path | None = None,
) -> list:
    """Warn when F0 baselines, or their checkpoint, were made for another indicator.

    The baseline files' f0_indicator attributes and the checkpoint's 'indicator'
    entry are compared with the recording's green-channel indicator
    (:func:`~giant_python.calibration.indicators.baseline_indicator_mismatch`): a
    file or checkpoint without one was made by a released iGluSnFR4f checkpoint.
    Only warns (prominently, once per indicator found); the run goes on.

    Parameters
    ----------
    recording_indicator : str or None
        The recording's green-channel indicator ('none' or None if not recorded).
    files : iterable of str or Path
        Baseline files (missing ones are passed over).
    ckpt : str or Path, optional
        The checkpoint that predicts the missing ones.

    Returns
    -------
    list of str
        The warnings issued.
    """
    from ..calibration.indicators import baseline_indicator_mismatch
    from ..calibration.unmixing import normalize_indicator

    messages = []
    if ckpt is not None:
        info = checkpoint_indicator(ckpt)
        if info is not None and baseline_indicator_mismatch(info.get("name"), recording_indicator):
            what = f"The F0 checkpoint {Path(ckpt).name} was"
            messages.append(_mismatch_message(what, info, recording_indicator))
    groups: dict = {}
    for f in files:
        f = Path(f)
        if not f.is_file():
            continue
        try:
            info = baseline_file_indicator(f)
        except OSError:
            continue
        name = info.get("name")
        key = normalize_indicator(name) if name else None
        groups.setdefault(key, (info, []))[1].append(f)
    for key, (info, fs) in groups.items():
        if baseline_indicator_mismatch(key, recording_indicator):
            n = len(fs)
            what = (
                f"{n} baseline file{'s' if n > 1 else ''} in {fs[0].parent} "
                f"(e.g. {fs[0].name}) {'were' if n > 1 else 'was'}"
            )
            messages.append(_mismatch_message(what, info, recording_indicator))
    for m in messages:
        warnings.warn(m, stacklevel=2)
    return messages


def check_session_baseline_indicator(
    session: SiloSession,
    baseline_dir: str | Path,
    recording_indicator: str | None,
    ckpt: str | Path | None = None,
    units: Iterable[tuple[int, int]] | None = None,
) -> list:
    """Check the indicator of a session's baseline files and checkpoint (check_baseline_indicator).

    Parameters
    ----------
    session : SiloSession
    baseline_dir : str or Path
        The baselines' folder.
    recording_indicator : str or None
        The recording's green-channel indicator.
    ckpt : str or Path, optional
        The checkpoint that predicts the missing baselines.
    units : iterable of (int, int), optional
        Zero-based (path, trial) pairs (default: every kept one).

    Returns
    -------
    list of str
        The warnings issued.
    """
    files = [baseline_path(baseline_dir, session.movie(d, t)) for d, t in _units(session, units)]
    return check_baseline_indicator(recording_indicator, files, ckpt)


def _run(args: list, log: Path, verbose: bool) -> subprocess.CompletedProcess:
    """Run a command, its output shown or appended to log.

    Returns
    -------
    subprocess.CompletedProcess
        The finished process.
    """
    env = dict(os.environ)
    if verbose:
        return subprocess.run(args, env=env)
    with open(log, "a", encoding="utf-8") as out:
        out.write(" ".join(args) + "\n")
        out.flush()
        return subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, env=env)


def _predict_args(
    exe: str,
    session: SiloSession,
    params: SiloParams,
    ckpt: str | Path,
    baseline_dir: str | Path,
    todo: list,
    device: str,
    out_frames: int | None,
    fast: bool = True,
) -> list:
    """Return the predict-registered command line for the trial-paths todo.

    It uses the run's trial preparation settings.

    Returns
    -------
    list
        The command and its arguments.
    """
    keys = sorted({m.name[: m.name.index("_REGISTERED")] for _, _, m in todo})
    args = [
        exe,
        "predict-registered",
        str(session.moco_dir),
        "--ckpt",
        str(ckpt),
        "--out",
        str(baseline_dir),
        "--files",
        ",".join(f"{k}_REGISTERED" for k in keys),
        "--channel",
        str(params.activity_channel),
        "--nan_thresh",
        repr(float(params.nan_thresh)),
        "--motion_thresh",
        repr(float(params.motion_thresh)),
        "--discard_initial_s",
        repr(float(params.discard_initial_s)),
        "--motion_discards",
        str(params.motion_discards),
    ]
    rule = params.focus_rule()
    if rule is not None:
        args += [
            "--focus_loss_thresh",
            repr(float(rule.loss_thresh)),
            "--focus_z_thresh",
            repr(float(rule.z_thresh)),
        ]
    alpha = f0_unmix_alpha(session, params)
    if alpha != 0.0:  # an option of slap2-f0 since December 2026
        args += ["--unmix_alpha", repr(alpha)]
    args += [
        "--device",
        device,
        "--sd",
    ]
    if out_frames:
        args += ["--out_frames", str(int(out_frames))]
    elif fast:
        args.append("--fast")
    return args


def predict_baselines(
    session: SiloSession,
    params: SiloParams,
    baseline_dir: str | Path,
    ckpt: str | Path,
    units: Iterable[tuple[int, int]] | None = None,
    device: str = "cuda",
    command: str | None = None,
    verbose: bool = False,
    out_frames: int | None = None,
    digests: bool = False,
    fast: bool = True,
    workers: int = 1,
) -> dict:
    """Predict the missing baselines with slap2-f0 predict-registered.

    One process predicts every missing trial-path (the model is loaded
    once). The prediction prepares each trial as SILo does, with the run's
    activity_channel, nan_thresh, discard_initial_s and motion discards
    (motion_discards with its thresholds). With the focal-shift discards,
    the loss of in-focus structure of trial-paths registered without it
    is first saved beside their movies
    (:func:`~giant_python.pipeline.silo.ensure_focus_statistics`), so that
    slap2-f0 reads it instead of computing it. A two-colour recording that
    the run unmixes is predicted from the activity channel without the other
    channel's bleed-through (:func:`f0_unmix_alpha`; f0_unmix=False: as
    recorded).

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    baseline_dir : str or Path
        Where the files are (and are written).
    ckpt : str or Path
        The slap2-f0 checkpoint.
    units : iterable of (int, int), optional
        Zero-based (path, trial) pairs (default: every kept one).
    device : str
        predict-registered's device ('cuda' by default; 'cpu' works,
        at many times the time; 'auto' takes the GPU if there is one).
    command : str, optional
        The slap2-f0 executable (default: slap2-f0 on the PATH).
    verbose : bool
        Show its output (otherwise it goes to predict.log in
        baseline_dir).
    out_frames : int, optional
        Frames per tile of the network (--out_frames; default: as many
        as fit in 85% of the free GPU memory). On a GPU that also drives a
        display, memory beyond what is free spills into shared system
        memory instead of failing, several times slower; a fixed size
        (512 on an 8 GB card) avoids that. Tiles overlap by the network's
        reach, so the baseline is the same (to float16 rounding).
    digests : bool
        Also record the SHA-256 of the baseline, movie and alignment files
        (:func:`write_baseline_record`), so that the records still identify
        them after the files are copied or moved (data assets). Costs one
        read of each file.
    fast : bool
        Pass --fast to predict-registered (streaming inference,
        prefetch and chunked HDF5 reads; about three times faster, with
        the same baselines to float16 rounding) when out_frames is not
        given.
    workers : int
        Parallel trial-paths when saving the loss of in-focus structure.

    Returns
    -------
    dict
        predicted (one-based [path, trial] pairs), seconds,
        checkpoint (:func:`checkpoint_identity`).

    Raises
    ------
    FileNotFoundError
        If ckpt is not a file.
    RuntimeError
        If the command fails or leaves a file missing.
    """
    ckpt = Path(ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(f"no checkpoint {ckpt}")
    baseline_dir = Path(baseline_dir)
    units = None if units is None else list(units)  # read more than once
    identity = checkpoint_identity(ckpt)
    _check_checkpoint(session, baseline_dir, units, ckpt)
    todo = missing_baselines(session, baseline_dir, units)
    have = {(d, t) for d, t, _ in todo}
    _check_kept(session, params, baseline_dir, units, have, identity)
    record = {"predicted": [], "seconds": 0.0, "checkpoint": identity}
    if not todo:
        return record
    _check_movies(session, todo)
    exe = f0_command(command)
    from .silo import ensure_focus_statistics

    focus = ensure_focus_statistics(session, params, workers, [(d, t) for d, t, _ in todo])
    if focus:
        record["focus_stats_seconds"] = focus["seconds"]
    baseline_dir.mkdir(parents=True, exist_ok=True)
    for d, t, movie in todo:  # the settings, before any file is written
        write_baseline_record(
            baseline_path(baseline_dir, movie),
            movie,
            session.alignment(d, t),
            params,
            identity,
            done=False,
            digests=digests,
        )
    args = _predict_args(
        exe,
        session,
        params,
        ckpt,
        baseline_dir,
        todo,
        device,
        out_frames,
        fast=fast,
    )
    t0 = time.perf_counter()
    log = baseline_dir / "predict.log"
    proc = _run(args, log, verbose)
    record["seconds"] = time.perf_counter() - t0
    for d, t, movie in todo:  # the files written, also by a failed run
        if baseline_path(baseline_dir, movie).exists():
            write_baseline_record(
                baseline_path(baseline_dir, movie),
                movie,
                session.alignment(d, t),
                params,
                identity,
                digests=digests,
            )
    if proc.returncode != 0:
        raise RuntimeError(
            f"slap2-f0 predict-registered exited with {proc.returncode}"
            + ("" if verbose else f" (see {log})")
            + (
                "; a slap2-f0 without --unmix_alpha (before December 2026) cannot take the "
                "other channel's bleed-through out: update it, or --set f0_unmix=false"
                if "--unmix_alpha" in args and proc.returncode == 2
                else ""
            )
        )
    left = missing_baselines(session, baseline_dir, units)
    if left:
        raise RuntimeError(
            "slap2-f0 predict-registered wrote no baseline for "
            + ", ".join(m.name for _, _, m in left)
        )
    record["predicted"] = [[d + 1, t + 1] for d, t, _ in todo]
    return record


def preclean_movie_file(
    movie_path: str | Path,
    alignment_path: str | Path,
    out_path: str | Path,
    *,
    activity_channel: int = 1,
    alpha_sec_to_act: float = 0.0,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> Path:
    """Write a bleedthrough-precleaned 80 Hz HDF5 movie for ``slap2-f0`` (``s8_ft``).

    Reads a 2-channel registered 80 Hz movie (``.h5`` or ``.tif``), subtracts
    the dynamic secondary-channel bleedthrough from the activity channel via
    :func:`~giant_python.numerics.unmixing.preclean_activity_movie_80hz`
    (preserving static baselines, NaN masks, and the secondary channel), and
    writes an interleaved HDF5 movie ``/data`` (pages x MATLAB col x row)
    ready for ``slap2-f0 predict-registered``. The noise variance that the
    subtraction adds per pixel is stored as ``/preclean_noise_var`` (MATLAB
    col x row). The network's ``/sd`` contains it, and ``giant silo`` with an
    ``unmixing_matrix`` adds the same noise again, so give the baselines to
    :func:`restore_channel_noise` before extraction.

    Parameters
    ----------
    movie_path : str or Path
        Input 2-channel registered 80 Hz movie (``.h5`` or ``.tif``).
    alignment_path : str or Path
        Corresponding ``*_ALIGNMENTDATA.h5``.
    out_path : str or Path
        Destination ``.h5`` movie path.
    activity_channel : int
        One-based physical channel of the primary activity signal (1 or 2).
    alpha_sec_to_act : float
        Secondary-to-activity bleedthrough slope to subtract dynamically.
    motion_thresh, discard_initial_s : float
        Discard-frame parameters matching SILo localization.

    Returns
    -------
    Path
        Path to the written HDF5 movie.

    Raises
    ------
    ValueError
        If ``activity_channel`` is not 1 or 2, or the movie is not 2-channel.
    """
    import tempfile

    import h5py
    import numpy as np

    from ..calibration.estimate import _read_alignment, _read_two_channel_movie
    from ..extraction.raster.trial import discard_frames
    from ..numerics.unmixing import preclean_activity_movie_80hz, subtracted_noise_var_80hz

    if activity_channel not in (1, 2):
        raise ValueError(f"activity_channel must be 1 or 2, not {activity_channel!r}")
    align = _read_alignment(alignment_path)
    if align["num_channels"] != 2:
        raise ValueError(
            f"preclean_movie_file requires a 2-channel movie, got {align['num_channels']}"
        )

    stack = _read_two_channel_movie(movie_path)  # (frames, 2, rows, cols)
    n_f = stack.shape[0]
    if align["rec_neg_err"] is not None:
        disc = discard_frames(
            align["rec_neg_err"][:n_f], align["align_hz"], motion_thresh, discard_initial_s
        )
    else:
        import math

        disc = np.zeros(n_f, dtype=bool)
        if discard_initial_s > 0.0:
            disc[: math.ceil(float(discard_initial_s) * float(align["align_hz"]))] = True
    act_idx = activity_channel - 1
    sec_idx = 1 - act_idx
    stack[:, act_idx] = preclean_activity_movie_80hz(
        stack[:, act_idx],
        stack[:, sec_idx],
        float(alpha_sec_to_act),
        bad_frames=disc,
        align_hz=align["align_hz"],
    )
    noise_var = subtracted_noise_var_80hz(
        stack[:, sec_idx],
        float(alpha_sec_to_act),
        bad_frames=disc,
        align_hz=align["align_hz"],
        act_movie=stack[:, act_idx],
    )

    # Write interleaved (frames * 2, cols, rows) in 256-frame blocks to avoid
    # copying the full non-contiguous transposed 2-channel array in RAM.
    n_rows, n_cols = stack.shape[2], stack.shape[3]
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as f:
            ds = f.create_dataset(
                "data",
                shape=(n_f * 2, n_cols, n_rows),
                dtype=np.float32,
                chunks=(1, n_cols, n_rows),
                compression="gzip",
                compression_opts=1,
            )
            block = 256
            for a in range(0, n_f, block):
                b = min(n_f, a + block)
                chunk = np.ascontiguousarray(
                    np.transpose(stack[a:b], (0, 1, 3, 2)).reshape((b - a) * 2, n_cols, n_rows),
                    dtype=np.float32,
                )
                ds[a * 2 : b * 2] = chunk
            # sorts after "data": readers take the file's first dataset
            f.create_dataset("preclean_noise_var", data=noise_var.T)
            f.attrs["preclean_activity_channel"] = int(activity_channel)
            f.attrs["preclean_alpha_sec_to_act"] = float(alpha_sec_to_act)
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dst


def restore_channel_noise(
    baseline_path: str | Path, movie_path: str | Path, out_path: str | Path
) -> Path:
    """Write a baseline file whose ``/sd`` is the activity channel's own noise.

    For a baseline that ``slap2-f0`` predicted from a pre-cleaned movie
    (:func:`preclean_movie_file`). Its ``/sd`` contains the secondary
    channel's noise that the cleaning subtracted, which ``giant silo`` with an
    ``unmixing_matrix`` adds again from the raw samples: the noise counted
    twice raises the event penalty, and small events are lost. ``/baseline``
    and everything else is copied unchanged.

    Parameters
    ----------
    baseline_path : str or Path
        ``<trial>_BASELINE-80Hz.h5`` predicted from the cleaned movie.
    movie_path : str or Path
        The cleaned movie, with ``/preclean_noise_var``.
    out_path : str or Path
        Destination, another file than ``baseline_path`` (a record beside
        that file identifies its content).

    Returns
    -------
    Path
        Path to the written baseline file.

    Raises
    ------
    ValueError
        If ``out_path`` is ``baseline_path``, the movie has no
        ``/preclean_noise_var``, the baseline no ``/sd`` or one that was
        restored already, or their pixels do not agree.
    """
    import tempfile

    import h5py
    import numpy as np

    from ..numerics.unmixing import _deflation

    src, dst = Path(baseline_path), Path(out_path)
    if src.resolve() == dst.resolve():
        raise ValueError(f"out_path must be another file than {src}")
    with h5py.File(movie_path, "r") as f:
        if "preclean_noise_var" not in f:
            raise ValueError(f"{movie_path} has no /preclean_noise_var: not a pre-cleaned movie")
        added = np.asarray(f["preclean_noise_var"][()], dtype=np.float64)
    with h5py.File(src, "r") as f:
        if "sd" not in f:
            raise ValueError(f"{src} has no /sd")
        if "preclean_noise_removed" in f["sd"].attrs:
            raise ValueError(f"{src}: the pre-cleaning's noise is already taken out of /sd")
        if f["sd"].shape[1:] != added.shape:
            raise ValueError(f"{src}: /sd is {f['sd'].shape}, {movie_path} {added.shape}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    try:
        with h5py.File(src, "r") as f, h5py.File(tmp_name, "w") as g:
            for key in f:
                if key != "sd":
                    f.copy(key, g)
            for key, value in f.attrs.items():
                g.attrs[key] = value
            sd = f["sd"]
            n_f, block = sd.shape[0], (sd.chunks[0] if sd.chunks else 256)
            total = np.zeros(sd.shape[1:], dtype=np.float64)
            count = np.zeros(sd.shape[1:], dtype=np.int64)
            for a in range(0, n_f, block):
                x = np.square(sd[a : a + block], dtype=np.float64)
                fin = np.isfinite(x)
                total += np.where(fin, x, 0.0).sum(axis=0)
                count += fin.sum(axis=0)
            factor = _deflation(total / np.maximum(count, 1), added)
            out = g.create_dataset(
                "sd",
                shape=sd.shape,
                dtype=sd.dtype,
                chunks=sd.chunks,
                compression=sd.compression,
                compression_opts=sd.compression_opts,
                shuffle=sd.shuffle,
            )
            for key, value in sd.attrs.items():
                out.attrs[key] = value
            out.attrs["preclean_noise_removed"] = True
            for a in range(0, n_f, block):
                out[a : a + block] = sd[a : a + block] * factor
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dst
