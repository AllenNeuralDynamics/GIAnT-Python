"""Users' ROIs from older sources, and the check that a session's somata have ROIs.

giant silo reads users' ROIs from ``<savedr>/annotations/annotations.h5``
(GIAnT-MATLAB's layout, see :mod:`.annotations`). Two other sources of the same
information would otherwise be passed over without a word, and sources would
then be seeded on somata:

* ``ANNOTATIONS.mat``, written by earlier versions of SILo beside a session's
  registered files: ``ROIs(path)`` with ``dr``, ``fn`` (the registered movie
  the ROIs were drawn on) and ``roiData`` (each ROI with ``Label``, ``Type``
  and ``mask``). Its masks are in the frame of the registration they were
  drawn on, which need not be this session's: earlier GIAnT-MATLAB
  registrations kept a margin around the imaged pixels. :func:`import_legacy`
  places each path's ROIs in this session's registration of the same trial, by
  matching the mean image of the old registered movie (``<fn>.tif`` or
  ``<fn>.h5`` beside the file) to this registration's (the alignment file's
  ``meanIM``), and writes annotations.h5.
* The acquisition's own record (``<raw file stem>.annotation.json`` beside the
  raw files, written by the SLAP2 software): ``soma_planes_raster`` and
  ``soma_planes_integration`` list the planes that image a soma, without
  outlines. :func:`check_soma_rois` stops a run whose acquisition records a
  soma while its annotations hold no soma ROI. The record is the operator's
  entry and can name the wrong path, so it is checked per session: a soma ROI
  on another path only warns.
"""

from __future__ import annotations

import json
import os
import re
import uuid
import warnings
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np

from .annotations import PathAnnotations, UserRoi, annotation_trial, read_annotations

LEGACY_NAME = "ANNOTATIONS.mat"
MEAN_FRAMES = 300
"""Frames (per channel) of the old registered movie averaged for its mean image."""
SEARCH_PX = 6
"""Offsets searched beyond the edge-aligned ones (the frames' size difference), px."""
MIN_NCC = 0.9
"""Smallest correlation of the two mean images (log scale) at the chosen offset.

On 20 sessions' soma ROIs the correct offsets gave 0.96-1.00, a wrong one 0.67.
"""


class LegacyAnnotationError(RuntimeError):
    """An ANNOTATIONS.mat that cannot be read or placed in this registration."""


class MissingSomaRoisError(RuntimeError):
    """The acquisition records a soma, but the annotations hold no soma ROI."""


def find_legacy(folders: Sequence[str | Path | None]) -> Path | None:
    """Find the first ANNOTATIONS.mat in the folders, in their order.

    Parameters
    ----------
    folders : sequence of str or Path or None
        Folders to look in (not their subfolders); None entries are skipped.

    Returns
    -------
    Path or None
        The file, or None if no folder has one.
    """
    for folder in folders:
        if folder is None:
            continue
        path = Path(folder) / LEGACY_NAME
        if path.is_file():
            return path
    return None


def _items(roi_data: object) -> list:
    """Return roiData as a list of structs.

    loadmat gives one struct, an array of them, or an empty array.

    Parameters
    ----------
    roi_data : object
        A path's roiData as loadmat returns it.

    Returns
    -------
    list
        The ROI structs.
    """
    if roi_data is None:
        return []
    if isinstance(roi_data, np.ndarray):
        return [x for x in roi_data.ravel() if x is not None and not isinstance(x, np.ndarray)]
    return [roi_data]


def read_legacy(path: str | Path) -> list[PathAnnotations]:
    """Read an ANNOTATIONS.mat of earlier SILo versions.

    Parameters
    ----------
    path : str or Path
        The file (MATLAB v5/v7; ROIs saved as structs with a mask).

    Returns
    -------
    list of PathAnnotations
        One entry per element of ROIs, numbered from 1; masks in the frame of
        the movie fn, in MATLAB's (rows, cols) orientation.

    Raises
    ------
    LegacyAnnotationError
        If the file is a MATLAB v7.3 file, has no ROIs variable, or an ROI
        has no mask.
    """
    import scipy.io as sio

    try:
        m = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    except NotImplementedError as e:  # v7.3 (HDF5): ROI objects are not readable here
        raise LegacyAnnotationError(
            f"{path} is a MATLAB v7.3 file; load it in MATLAB and save ROIs with -v7, "
            "or convert it to annotations.h5"
        ) from e
    if "ROIs" not in m:
        raise LegacyAnnotationError(f"{path} has no ROIs variable")
    out = []
    for i, r in enumerate(np.atleast_1d(m["ROIs"]).ravel(), 1):
        rois = []
        for x in _items(getattr(r, "roiData", None)):
            mask = getattr(x, "mask", None)
            if mask is None or np.size(mask) == 0:
                raise LegacyAnnotationError(f"{path}: an ROI of path {i} has no mask")
            label = getattr(x, "Label", None)
            rtype = str(getattr(x, "Type", "") or "polygon")
            rois.append(
                UserRoi(
                    label=str(label) if label is not None else "",
                    type=rtype.removeprefix("images.roi.").lower(),
                    mask=np.asarray(mask).astype(bool),
                )
            )
        out.append(
            PathAnnotations(
                fn=str(getattr(r, "fn", "") or ""),
                dr=str(getattr(r, "dr", "") or ""),
                rois=rois,
                path=i,
            )
        )
    return out


def _movie_mean(path: Path, mask_shape: tuple, n_frames: int = MEAN_FRAMES) -> np.ndarray:
    """Average the first frames of a registered movie, all channels.

    A TIFF holds one page per frame and channel, each (cols, rows) as
    MATLAB writes it; an .h5 holds ``data`` as MATLAB stores it (frames and
    channels first in h5py, then cols, rows). Both are turned to (rows,
    cols); a pixel's mean leaves out the frames where it is NaN.

    Parameters
    ----------
    path : Path
        The movie (.tif, .tiff or .h5).
    mask_shape : tuple
        (rows, cols) of the ROIs' masks.
    n_frames : int
        Frames per channel averaged.

    Returns
    -------
    np.ndarray
        The mean image, (rows, cols).

    Raises
    ------
    LegacyAnnotationError
        If the movie has no frames.
    """
    total = count = None

    def add(frame: np.ndarray) -> None:
        """Add one page to the per-pixel sums and counts of finite values."""
        nonlocal total, count
        ok = np.isfinite(frame)
        if total is None:
            total, count = np.zeros(frame.shape), np.zeros(frame.shape)
        total += np.where(ok, frame, 0.0)
        count += ok

    # one page at a time: the mean of up to 2 n_frames pages without holding them
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as t:
            for i in range(min(len(t.pages), 2 * n_frames)):
                add(t.pages[i].asarray().astype(np.float64))
    else:
        with h5py.File(path, "r") as f:
            data = f["data"]
            n = min(data.shape[0], 2 * n_frames)
            for a in range(0, n, 16):
                for page in np.asarray(data[a : min(n, a + 16)], np.float64):
                    add(page)
    if total is None:
        raise LegacyAnnotationError(f"{path} has no frames")
    with np.errstate(invalid="ignore", divide="ignore"):
        img = np.where(count > 0, total / np.maximum(count, 1), np.nan).T
    if img.shape != tuple(mask_shape) and img.shape == tuple(mask_shape)[::-1]:
        img = img.T  # a movie written as (rows, cols)
    return img


def _log(img: np.ndarray) -> np.ndarray:
    """Take log1p of an image, NaN where it is not imaged.

    Parameters
    ----------
    img : np.ndarray
        The image; non-finite or non-positive where not imaged.

    Returns
    -------
    np.ndarray
        log1p of the image, NaN where not imaged.
    """
    img = np.asarray(img, np.float64)
    ok = np.isfinite(img) & (img > 0)
    return np.where(ok, np.log1p(np.where(ok, img, 0)), np.nan)


def match_offset(
    old: np.ndarray, new: np.ndarray, search: int = SEARCH_PX
) -> tuple[int, int, float]:
    """Find the whole-pixel offset placing the old image on the new one.

    Offsets (dy, dx), with new[y, x] matching old[y - dy, x - dx], are
    searched from one frame edge aligned to the other (the frames may differ
    in size on one side only, or on both) and ``search`` px beyond, by the
    correlation of the two images' logs over the pixels imaged in both.

    Parameters
    ----------
    old, new : np.ndarray
        The mean images, (rows, cols); NaN or 0 where not imaged.
    search : int
        Offsets searched beyond the edge-aligned ones, px.

    Returns
    -------
    tuple
        (dy, dx, ncc) of the best offset.
    """
    a, b = _log(old), _log(new)
    gy, gx = b.shape[0] - a.shape[0], b.shape[1] - a.shape[1]
    best = (int(round(gy / 2)), int(round(gx / 2)), -np.inf)
    for dy in range(min(0, gy) - search, max(0, gy) + search + 1):
        for dx in range(min(0, gx) - search, max(0, gx) + search + 1):
            y0, y1 = max(0, dy), min(b.shape[0], a.shape[0] + dy)
            x0, x1 = max(0, dx), min(b.shape[1], a.shape[1] + dx)
            if y1 - y0 < 8 or x1 - x0 < 8:
                continue
            u = b[y0:y1, x0:x1]
            v = a[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
            ok = np.isfinite(u) & np.isfinite(v)
            if ok.sum() < 200:
                continue
            uu, vv = u[ok] - u[ok].mean(), v[ok] - v[ok].mean()
            den = np.sqrt((uu * uu).sum() * (vv * vv).sum())
            ncc = float((uu * vv).sum() / den) if den > 0 else -np.inf
            if ncc > best[2]:
                best = (dy, dx, ncc)
    return best


def move_mask(mask: np.ndarray, dy: int, dx: int, shape: tuple) -> np.ndarray:
    """Move a mask by (dy, dx) into an array of another shape.

    Parameters
    ----------
    mask : np.ndarray
        The mask, (rows, cols).
    dy, dx : int
        The offset, px.
    shape : tuple
        (rows, cols) of the result; pixels moved outside it are dropped.

    Returns
    -------
    np.ndarray
        The moved mask (bool).
    """
    out = np.zeros(tuple(shape), bool)
    r, c = np.nonzero(mask)
    r2, c2 = r + dy, c + dx
    ok = (r2 >= 0) & (r2 < shape[0]) & (c2 >= 0) & (c2 < shape[1])
    out[r2[ok], c2[ok]] = True
    return out


def _alignment_mean(path: Path) -> np.ndarray:
    """Read a trial's mean image from its alignment file (meanIM, summed over channels).

    Parameters
    ----------
    path : Path
        The alignment file.

    Returns
    -------
    np.ndarray
        The mean image, (rows, cols).
    """
    from ...annotator.session import read_alignment

    mean = read_alignment(path).mean  # (rows, cols, channels)
    return np.nansum(mean, axis=2) if mean.ndim == 3 else mean


def write_annotations_h5(
    path: str | Path, entries: Sequence[PathAnnotations], attrs: dict | None = None
) -> Path:
    """Write annotations.h5 in GIAnT-MATLAB's layout, as read_annotations reads it.

    Parameters
    ----------
    path : str or Path
        The file to write (its folder is made).
    entries : sequence of PathAnnotations
        One per path, in path order (Path1, Path2, ...); fn, dr and the ROIs'
        label, type and mask are written.
    attrs : dict, optional
        Root attributes (provenance); values other than numbers and strings
        are written as JSON.

    Returns
    -------
    Path
        The written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sdt = h5py.string_dtype(encoding="utf-8")
    # written beside it and moved into place when complete, so that a command
    # reading the annotations never sees a partial file
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial")
    try:
        _write_entries(tmp, entries, attrs, sdt)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _write_entries(
    path: Path, entries: Sequence[PathAnnotations], attrs: dict | None, sdt: object
) -> None:
    """Write the annotation entries to path (see :func:`write_annotations_h5`).

    Parameters
    ----------
    path : Path
        The file to write.
    entries : sequence of PathAnnotations
        One per path, in order.
    attrs : dict or None
        File attributes (non-scalars as JSON).
    sdt : object
        The HDF5 string dtype.
    """
    with h5py.File(path, "w") as f:
        f["row_major"] = np.uint8(0)
        f["coords_zero_indexed"] = np.uint8(1)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v if isinstance(v, (int, float, str)) else json.dumps(v)
        for i, e in enumerate(entries, 1):
            g = f.create_group(f"Path{i}")
            g.create_dataset("dr", data=e.dr or "", dtype=sdt)
            g.create_dataset("fn", data=e.fn or "", dtype=sdt)
            g.create_dataset("n_rois", data=np.uint32(len(e.rois)))
            for k, roi in enumerate(e.rois, 1):
                r = g.create_group(f"roi_{k:03d}")
                r.create_dataset("type", data=roi.type or "polygon", dtype=sdt)
                r.create_dataset("label", data=roi.label or "", dtype=sdt)
                # MATLAB's column-major storage: read_annotations transposes back
                mask = np.ascontiguousarray(roi.mask.astype(np.uint8).T)
                r.create_dataset("mask", data=mask, compression="gzip", shuffle=True)


def _old_movie(legacy: Path, fn: str) -> Path | None:
    """Find the registered movie the ROIs were drawn on, beside the legacy file.

    Parameters
    ----------
    legacy : Path
        The ANNOTATIONS.mat.
    fn : str
        The ROIs' fn (the movie's stem or file name).

    Returns
    -------
    Path or None
        ``<stem>.tif``, ``.tiff`` or ``.h5`` in the legacy file's folder.
    """
    stem = Path(str(fn).replace("\\", "/")).stem
    for ext in (".tif", ".tiff", ".h5"):
        candidate = legacy.parent / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _place(
    legacy: Path,
    entry: PathAnnotations,
    new: np.ndarray,
    adata: Path,
    min_ncc: float,
    search: int,
) -> tuple[int, int, float, str]:
    """Find the offset of one path's ROIs into this registration.

    Parameters
    ----------
    legacy : Path
        The ANNOTATIONS.mat.
    entry : PathAnnotations
        The path's ROIs as read.
    new : np.ndarray
        This registration's mean image of the annotation trial.
    adata : Path
        Its alignment file (for messages).
    min_ncc : float
        Smallest accepted correlation.
    search : int
        Offsets searched beyond the edge-aligned ones, px.

    Returns
    -------
    tuple
        (dy, dx, ncc, how the offset was found).

    Raises
    ------
    LegacyAnnotationError
        If the images do not match, or there is no old movie and the frames
        differ in size.
    """
    shape = entry.rois[0].mask.shape
    movie = _old_movie(legacy, entry.fn)
    if movie is not None:
        dy, dx, ncc = match_offset(_movie_mean(movie, shape), new, search)
        if not ncc >= min_ncc:
            raise LegacyAnnotationError(
                f"{legacy}: path {entry.path}'s ROIs could not be placed on this registration "
                f"({movie.name} against {adata.name}: best correlation {ncc:.2f} < {min_ncc})"
            )
        return dy, dx, ncc, f"matched {movie.name}"
    if shape == new.shape:
        warnings.warn(
            f"{legacy}: the movie {entry.fn} is not beside it; path {entry.path}'s ROIs are "
            "used as drawn (their frame has this registration's size)",
            stacklevel=3,
        )
        return 0, 0, float("nan"), "same frame size, no old movie to match"
    raise LegacyAnnotationError(
        f"{legacy}: path {entry.path}'s ROIs are in a {shape[0]} x {shape[1]} frame, this "
        f"registration's is {new.shape[0]} x {new.shape[1]}, and the movie they were drawn "
        f"on ({entry.fn}) is not beside the file"
    )


def import_legacy(
    legacy: str | Path,
    fn_reg_ds: np.ndarray,
    fn_adata: np.ndarray,
    moco_dir: str | Path,
    out: str | Path,
    min_ncc: float = MIN_NCC,
    search: int = SEARCH_PX,
) -> tuple[Path, list[dict]]:
    """Place an ANNOTATIONS.mat in this session's registration and save it as annotations.h5.

    Each path's ROIs were drawn on the old registration of trial fn. That
    trial's mean image in this registration (its alignment file's meanIM) is
    matched to the mean image of the old registered movie beside the legacy
    file (:func:`match_offset`), and the masks are moved by the offset.
    Without the old movie, ROIs are used as they are only if their masks have
    this registration's frame size.

    Parameters
    ----------
    legacy : str or Path
        The ANNOTATIONS.mat.
    fn_reg_ds, fn_adata : np.ndarray
        This session's registered-movie and alignment file names, (paths,
        trials) (trial table).
    moco_dir : str or Path
        This session's motion-correction folder.
    out : str or Path
        The annotations.h5 to write.
    min_ncc : float
        Smallest accepted correlation of the two mean images.
    search : int
        Offsets searched beyond the edge-aligned ones, px.

    Returns
    -------
    tuple
        (the written file, one record per path with ROIs: path, fn, offset,
        ncc, how, rois).

    Raises
    ------
    LegacyAnnotationError
        If a path's ROIs cannot be placed: the session has fewer paths, the
        trial they were drawn on is not in this session's table, its
        alignment file has no mean image, or the images do not match.
    """
    legacy = Path(legacy)
    n_paths = fn_reg_ds.shape[0]
    placed = [PathAnnotations(path=d + 1) for d in range(n_paths)]
    records = []
    for e in read_legacy(legacy):
        if not e.rois:
            continue
        d = e.path - 1
        if d >= n_paths:
            raise LegacyAnnotationError(
                f"{legacy}: path {e.path} has ROIs but the session has {n_paths} paths"
            )
        trial = annotation_trial(e.fn, list(fn_reg_ds[d]))
        if trial is None:
            raise LegacyAnnotationError(
                f"{legacy}: path {e.path}'s ROIs were drawn on {e.fn!r}, which is not in this "
                "session's trial table"
            )
        adata = Path(moco_dir) / str(fn_adata[d, trial])
        try:
            new = _alignment_mean(adata)
        except (OSError, KeyError) as err:
            raise LegacyAnnotationError(
                f"{legacy}: no mean image in {adata} to place path {e.path}'s ROIs"
            ) from err
        dy, dx, ncc, how = _place(legacy, e, new, adata, min_ncc, search)
        rois = [
            UserRoi(label=r.label, type=r.type, mask=move_mask(r.mask, dy, dx, new.shape))
            for r in e.rois
        ]
        fn = Path(str(fn_reg_ds[d, trial])).stem
        placed[d] = PathAnnotations(fn=fn, dr=str(moco_dir), rois=rois, path=e.path)
        records.append(
            {
                "path": e.path,
                "fn": fn,
                "offset": [dy, dx],
                "ncc": ncc,
                "how": how,
                "rois": [r.label for r in rois],
            }
        )
    attrs = {"source": str(legacy), "imported_by": "giant_python import_legacy"}
    attrs["placement"] = records
    attrs["target"] = import_target(legacy, fn_reg_ds, fn_adata, moco_dir)
    return write_annotations_h5(out, placed, attrs), records


def import_target(
    legacy: str | Path, fn_reg_ds: np.ndarray, fn_adata: np.ndarray, moco_dir: str | Path
) -> str:
    """Describe the registration an import of legacy is placed on.

    Per path with ROIs: the registered movie of the trial they were drawn on,
    and the size and modification time of its alignment file (whose mean
    image places them). An earlier import is reused only when this is the
    same.

    Parameters
    ----------
    legacy : str or Path
        The ANNOTATIONS.mat.
    fn_reg_ds, fn_adata : np.ndarray
        The trial table's registered movies and alignment files (paths, trials).
    moco_dir : str or Path
        Where they are.

    Returns
    -------
    str
        JSON of the motion-correction folder and, per path, the movie, the
        alignment file and its size and modification time (None where missing).
    """
    paths = []
    for e in read_legacy(legacy):
        if not e.rois:
            continue
        d = e.path - 1
        trial = annotation_trial(e.fn, list(fn_reg_ds[d])) if d < fn_reg_ds.shape[0] else None
        if trial is None:
            paths.append([e.path, None])
            continue
        adata = Path(moco_dir) / str(fn_adata[d, trial])
        try:
            st = adata.stat()
            stamp = [st.st_size, st.st_mtime_ns]
        except OSError:
            stamp = None
        paths.append([e.path, str(fn_reg_ds[d, trial]), adata.name, stamp])
    return json.dumps({"moco_dir": str(Path(moco_dir)), "paths": paths})


def acquisition_stem(raw_name: str | Path) -> str:
    """Name a raw file's acquisition: its stem without ``-TRIAL<n>`` and ``-CYCLE-<n>``.

    ``acq_DMD1-TRIAL000001.dat``, ``acq_DMD1-CYCLE-000000.dat`` and
    ``acq_DMD1-TRIAL000001-CYCLE-000000.dat`` all belong to ``acq_DMD1``,
    whose record is ``acq_DMD1.annotation.json``. As SLAP2's file readers,
    the hyphen after CYCLE is optional and case is ignored.

    Parameters
    ----------
    raw_name : str or Path
        A raw file's name (trial table).

    Returns
    -------
    str
        The acquisition's stem.
    """
    return re.sub(r"(-TRIAL\d+)?(-CYCLE-?\d+)?$", "", Path(str(raw_name)).stem, flags=re.IGNORECASE)


def _acquisition_record(datadr: Path, raw_name: str) -> dict | None:
    """Read the acquisition's record of a raw file.

    The SLAP2 software writes ``<stem>.annotation.json`` beside the raw files,
    where stem is the raw file's without ``-TRIAL<n>``.

    Parameters
    ----------
    datadr : Path
        The raw data folder.
    raw_name : str
        A raw file's name.

    Returns
    -------
    dict or None
        The record, or None if there is none.
    """
    stem = acquisition_stem(raw_name)
    path = Path(datadr) / f"{stem}.annotation.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        warnings.warn(f"{path} could not be read", stacklevel=2)
        return None


def acquisition_soma_paths(datadr: str | Path, filename: np.ndarray) -> dict[int, list]:
    """List the paths whose acquisition record lists soma planes.

    Parameters
    ----------
    datadr : str or Path
        The raw data folder.
    filename : np.ndarray
        The raw file names, (paths, trials) (trial table).

    Returns
    -------
    dict
        Zero-based path -> the planes listed (raster and integration); only
        paths that list any.
    """
    out = {}
    for d in range(filename.shape[0]):
        stems = {acquisition_stem(n): n for n in filename[d] if n}
        planes = []
        for name in stems.values():  # every acquisition on the path
            rec = _acquisition_record(Path(datadr), name)
            if rec:
                planes += list(rec.get("soma_planes_raster") or [])
                planes += list(rec.get("soma_planes_integration") or [])
        if planes:
            out[d] = planes
    return out


def check_soma_rois(
    datadr: str | Path,
    filename: np.ndarray,
    annotations: str | Path | None,
    require: bool = True,
) -> dict:
    """Stop a run whose acquisition records a soma while its annotations hold no soma ROI.

    Parameters
    ----------
    datadr : str or Path
        The raw data folder (where the acquisition's ``*.annotation.json``
        are).
    filename : np.ndarray
        The raw file names, (paths, trials).
    annotations : str or Path or None
        The annotations.h5 the run uses.
    require : bool
        False only warns.

    Returns
    -------
    dict
        ``flagged`` (one-based paths the acquisition marks as imaging a soma)
        and ``soma_rois`` (one-based paths with a soma ROI).

    Raises
    ------
    MissingSomaRoisError
        If require and a path is marked as imaging a soma but no path has a
        soma ROI.
    """
    flagged = acquisition_soma_paths(datadr, filename)
    soma = []
    if annotations is not None and Path(annotations).is_file():
        # paths of this session only (the session's annotations drop the others)
        soma = [
            e.path
            for e in read_annotations(annotations)
            if e.path is not None
            and 1 <= e.path <= filename.shape[0]
            and any(r.is_soma and np.any(r.mask) for r in e.rois)
        ]
    info = {"flagged": sorted(d + 1 for d in flagged), "soma_rois": sorted(soma)}
    if not flagged:
        return info
    names = ", ".join(f"path {d + 1}" for d in sorted(flagged))
    if not soma:
        where = "there are no annotations" if annotations is None else f"{annotations} has none"
        msg = (
            f"the acquisition records a soma ({names}, in the raw files' *.annotation.json) "
            f"but no soma ROI: {where}, so sources would be seeded on the soma. Draw the "
            "soma (giant annotate-raster), pass --annotations, or run with "
            "--allow-missing-soma-rois."
        )
        if require:
            raise MissingSomaRoisError(msg)
        warnings.warn(msg, stacklevel=2)
    elif set(info["flagged"]) - set(soma):
        rois = ", ".join(f"path {p}" for p in soma)
        warnings.warn(
            f"the acquisition records a soma on {names}, the annotations on {rois}; "
            "using the annotations",
            stacklevel=2,
        )
    return info
