"""Which of two movies is the registration's: every reader takes the same one."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.calibration.estimate import _discover_registered_trials
from giant_python.io.hdf5 import save_struct_h5
from giant_python.io.registered_movie import SETTINGS_ATTR, current_movie
from giant_python.io.slap2_raster import RasterLayout
from giant_python.pipeline import register
from giant_python.pipeline.silo_session import SiloSession
from giant_python.registration import focus, multiroi
from giant_python.viewer.trial import Session

from .synthetic import make_layout, write_recording

STEM = "E1T1DMD1"
MOVIE = f"{STEM}_REGISTERED_DOWNSAMPLED-80Hz"
ADATA = f"{STEM}_ALIGNMENTDATA.h5"


def _write_table(layout: RasterLayout, savedr: Path) -> Path:
    """Write a single-trial table.

    Returns
    -------
    Path
        The table.
    """
    dat = Path(layout.files[0])
    table = savedr / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(savedr),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[1.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0]]),
                "last_line": np.array([[1200.0]]),
            },
        },
    )
    return table


@pytest.mark.parametrize("save_tif", [False, True])
def test_every_reader_takes_the_movie_registered_last(
    save_tif: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trial registered again in the other format is read from its new movie.

    Also where copying made the earlier movie the newer file.
    """
    path = tmp_path / "synthetic_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=600, seed=11)
    write_recording(layout, seed=12)
    monkeypatch.setattr(multiroi, "raster_layout", lambda _path: layout)
    table = _write_table(layout, tmp_path)
    for fmt in (not save_tif, save_tif):
        fields = register.register_multiroi(
            table,
            params={"maxshift": 5, "save_tif": fmt, "schedule": "grow"},
            execution={"device": "cpu", "max_workers": 1},
            stats=False,
        )
        assert not fields["registration_failed"].any()
    moco = tmp_path / "motion_correction"
    new, old = (moco / f"{MOVIE}{s}" for s in ((".tif", ".h5") if save_tif else (".h5", ".tif")))
    assert new.exists() and old.exists()  # registration keeps the earlier one
    os.utime(old, ns=(4 * 10**18, 4 * 10**18))
    assert SiloSession.open(table).movie(0, 0) == new
    assert Session(table).movie_file(0, 0) == new
    assert focus.registered_movie(moco, STEM, 80.0) == new
    assert [(m, a) for _, m, a in _discover_registered_trials(moco)] == [(new, moco / ADATA)]
    new.unlink()  # one movie: it is read whatever its format
    assert SiloSession.open(table).movie(0, 0) == old
    assert focus.registered_movie(moco, STEM, 80.0) == old


def test_without_a_recorded_format_the_newer_movie_is_taken(tmp_path: Path) -> None:
    """GIAnT-MATLAB's alignment files name no format; nor do missing or damaged ones."""
    tif, h5 = tmp_path / f"{MOVIE}.tif", tmp_path / f"{MOVIE}.h5"
    adata = tmp_path / ADATA
    assert current_movie(tmp_path, MOVIE, adata) is None
    tif.write_bytes(b"")
    assert current_movie(tmp_path, MOVIE, adata) == tif
    h5.write_bytes(b"")

    def newest(path: Path) -> None:
        """Make a file the newer of the two."""
        for p in (tif, h5):
            os.utime(p, ns=((2 if p == path else 1) * 10**18,) * 2)

    def check() -> None:
        """Expect the newer movie, whichever it is."""
        for p in (tif, h5):
            newest(p)
            assert current_movie(tmp_path, MOVIE, adata) == p

    check()  # no alignment file
    adata.write_bytes(b"damaged")
    check()
    save_struct_h5(adata, {"alignHz": 80.0})
    check()
    for settings in ("not json", json.dumps({"alignHz": 80.0}), json.dumps(None)):
        with h5py.File(adata, "a") as f:
            f.attrs[SETTINGS_ATTR] = settings
        check()
    for p in (tif, h5):
        os.utime(p, ns=(10**18, 10**18))
    assert current_movie(tmp_path, MOVIE, adata) == tif  # equally old
