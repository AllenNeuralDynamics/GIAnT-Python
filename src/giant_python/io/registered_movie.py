"""Which file holds a trial-path's registered movie.

A movie is saved as TIFF or HDF5. Registering a trial again in the other
format replaces its alignment file but leaves the earlier movie in place, so
that the folder holds two, of which only one belongs to the alignment file.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py

SETTINGS_ATTR = "align_params"
"""Root attribute of an alignment file with the registration's settings (JSON)."""

SUFFIXES = (".tif", ".h5")
"""Formats of registered movies."""


def recorded_suffix(alignment: h5py.File) -> str | None:
    """Return the movie format that an open alignment file's registration wrote.

    Parameters
    ----------
    alignment : h5py.File
        The alignment file.

    Returns
    -------
    str or None
        '.tif' or '.h5'; None if it records none, as GIAnT-MATLAB's.
    """
    try:
        save_tif = json.loads(alignment.attrs[SETTINGS_ATTR])["saveTif"]
    except (KeyError, TypeError, ValueError):
        return None
    return ".tif" if save_tif else ".h5"


def current_movie(moco_dir: str | Path, stem: str, alignment: str | Path) -> Path | None:
    """Return the registered movie that belongs to an alignment file.

    If the folder holds the movie in both formats, it is the one in the
    format that the alignment file records, and the newer one if it records
    none (the TIFF if they are equally old).

    Parameters
    ----------
    moco_dir : str or Path
        The motion-correction folder.
    stem : str
        The movie's name without its suffix
        (E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz).
    alignment : str or Path
        The trial-path's alignment file.

    Returns
    -------
    Path or None
        The movie; None if the folder has neither.
    """
    found = {s: p for s in SUFFIXES if (p := Path(moco_dir) / f"{stem}{s}").exists()}
    if len(found) < 2:
        return next(iter(found.values()), None)
    suffix = None
    try:
        with h5py.File(alignment, "r") as f:
            suffix = recorded_suffix(f)
    except OSError:  # no alignment file, or not a readable one
        pass
    if suffix is not None:
        return found[suffix]
    return max(found.values(), key=lambda p: p.stat().st_mtime)
