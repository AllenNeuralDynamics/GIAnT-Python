"""Users' ROIs from an ANNOTATIONS.mat of earlier SILo versions, and the soma check."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io as sio

from giant_python import cli_silo
from giant_python.extraction.raster import legacy_annotations
from giant_python.extraction.raster.annotations import PathAnnotations, UserRoi, read_annotations
from giant_python.extraction.raster.legacy_annotations import (
    LegacyAnnotationError,
    MissingSomaRoisError,
    acquisition_soma_paths,
    acquisition_stem,
    check_soma_rois,
    find_legacy,
    import_legacy,
    match_offset,
    read_legacy,
    write_annotations_h5,
)
from giant_python.models.params import SiloParams
from giant_python.pipeline import silo_session
from giant_python.pipeline.silo_session import SiloSession, _writable

from .test_raster_silo_stages import make_session

OLD = (60, 70)  # the old registration's frame (rows, cols), with a margin
OFFSET = (-11, -9)  # new[y, x] = old[y - dy, x - dx]
NEW = (40, 50)
FN = "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz"


def _images(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Make a textured old mean image and the new one cut from it at OFFSET.

    Returns
    -------
    tuple
        (old, new) mean images.
    """
    rng = np.random.default_rng(seed)
    old = np.exp(rng.normal(3.0, 0.6, OLD))
    old[25:35, 30:40] *= 8.0  # a bright soma
    dy, dx = OFFSET
    new = old[-dy : -dy + NEW[0], -dx : -dx + NEW[1]].copy()
    return old, new


def _mask() -> np.ndarray:
    """Make the soma ROI in the old frame.

    Returns
    -------
    np.ndarray
        The mask (uint8).
    """
    m = np.zeros(OLD, np.uint8)
    m[24:36, 29:41] = 1
    return m


def write_legacy(folder: Path, mask: np.ndarray, fn: str = FN) -> Path:
    """Write an ANNOTATIONS.mat as earlier SILo versions did (ROIs with dr, fn, roiData).

    Returns
    -------
    Path
        The file.
    """
    rois = np.zeros((2,), dtype=[("dr", "O"), ("fn", "O"), ("roiData", "O")])
    soma = {
        "Label": "soma",
        "Type": "images.roi.polygon",
        "mask": mask,
        "Position": np.array([[30.0, 25.0], [40.0, 25.0], [40.0, 35.0]]),
    }
    rois[0] = ("C:\\old\\moco", fn, soma)
    rois[1] = ("C:\\old\\moco", fn.replace("DMD1", "DMD2"), np.zeros((0, 0)))
    path = folder / "ANNOTATIONS.mat"
    sio.savemat(str(path), {"ROIs": rois})
    return path


def write_old_movie(folder: Path, old: np.ndarray, fn: str = FN) -> Path:
    """Write the old registered movie beside the file (MATLAB's layout in h5py).

    Returns
    -------
    Path
        The movie.
    """
    path = folder / f"{fn}.h5"
    with h5py.File(path, "w") as f:
        f["data"] = np.repeat(old.T[None].astype(np.float32), 8, axis=0)
    return path


def write_alignment(path: Path, new: np.ndarray) -> Path:
    """Add meanIM to a trial's alignment file as GIAnT writes it (cols x rows in h5py).

    Returns
    -------
    Path
        The alignment file.
    """
    with h5py.File(path, "a") as f:
        if "meanIM" in f:
            del f["meanIM"]
        f["meanIM"] = new.T.astype(np.float32)
    return path


def _tables() -> tuple[np.ndarray, np.ndarray]:
    """Make the registered-movie and alignment file names of one trial on two paths.

    Returns
    -------
    tuple
        (fn_reg_ds, fn_adata), (paths, trials).
    """
    reg = np.array([[f"{FN}.h5"], [f"{FN.replace('DMD1', 'DMD2')}.h5"]], dtype=object)
    adata = np.array([["E1T1DMD1_ALIGNMENTDATA.h5"], ["E1T1DMD2_ALIGNMENTDATA.h5"]], dtype=object)
    return reg, adata


def _acquisition(datadr: Path, dmd: int, soma: list) -> None:
    """Write the SLAP2 software's acquisition record of a path's raw files."""
    rec = {
        "neuron_id": 1,
        "soma_planes_raster": soma,
        "soma_planes_integration": [],
        "dendrite_planes_raster": [1],
    }
    (datadr / f"x_DMD{dmd}.annotation.json").write_text(json.dumps(rec))


def test_read_legacy(tmp_path: Path) -> None:
    """Read the paths' ROIs, labels, types and masks; find the file in folders."""
    write_legacy(tmp_path, _mask())
    entries = read_legacy(tmp_path / "ANNOTATIONS.mat")
    assert [e.path for e in entries] == [1, 2]
    assert entries[0].fn == FN and entries[1].rois == []
    roi = entries[0].rois[0]
    assert roi.label == "soma" and roi.type == "polygon" and roi.is_soma
    assert np.array_equal(roi.mask, _mask().astype(bool))
    assert find_legacy([None, tmp_path / "nope", tmp_path]) == tmp_path / "ANNOTATIONS.mat"
    assert find_legacy([tmp_path / "nope"]) is None


def test_match_offset_finds_the_shift() -> None:
    """Find a centred crop's offset, and an edge-aligned one."""
    old, new = _images()
    dy, dx, ncc = match_offset(old, new)
    assert (dy, dx) == OFFSET and ncc > 0.99
    one_side = old[: NEW[0], 5 : 5 + NEW[1]]
    assert match_offset(old, one_side)[:2] == (0, -5)


def test_import_places_rois_and_writes_annotations(tmp_path: Path) -> None:
    """Move the soma ROI into the new frame and write a readable annotations.h5."""
    old, new = _images()
    legacy = write_legacy(tmp_path, _mask())
    write_old_movie(tmp_path, old)
    moco = tmp_path / "moco"
    moco.mkdir()
    write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", new)
    reg, adata = _tables()
    out, records = import_legacy(legacy, reg, adata, moco, tmp_path / "ann" / "annotations.h5")
    assert records[0]["offset"] == list(OFFSET) and records[0]["ncc"] > 0.99
    back = read_annotations(out)
    assert back[0].fn == FN and back[1].rois == []
    expected = np.zeros(NEW, bool)
    expected[24 + OFFSET[0] : 36 + OFFSET[0], 29 + OFFSET[1] : 41 + OFFSET[1]] = True
    assert np.array_equal(back[0].rois[0].mask, expected) and back[0].rois[0].is_soma
    with h5py.File(out, "r") as f:
        assert json.loads(f.attrs["placement"])[0]["offset"] == list(OFFSET)


def test_import_refuses_rois_it_cannot_place(tmp_path: Path) -> None:
    """Refuse an unknown trial, a missing old movie and a mismatch; use same-size ROIs as drawn."""
    old, new = _images()
    moco = tmp_path / "moco"
    moco.mkdir()
    write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", new)
    reg, adata = _tables()
    out = tmp_path / "out.h5"
    legacy = write_legacy(tmp_path, _mask(), fn="E1T9DMD1_REGISTERED_DOWNSAMPLED-80Hz")
    with pytest.raises(LegacyAnnotationError, match="not in this session's trial table"):
        import_legacy(legacy, reg, adata, moco, out)
    legacy = write_legacy(tmp_path, _mask())
    with pytest.raises(LegacyAnnotationError, match="is not beside the file"):
        import_legacy(legacy, reg, adata, moco, out)
    write_old_movie(tmp_path, _images(seed=5)[0][::-1, ::-1].copy())  # another field of view
    with pytest.raises(LegacyAnnotationError, match="could not be placed"):
        import_legacy(legacy, reg, adata, moco, out)
    (tmp_path / f"{FN}.h5").unlink()
    write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", old)
    with pytest.warns(UserWarning, match="used as drawn"):
        _, records = import_legacy(legacy, reg, adata, moco, out)
    assert records[0]["offset"] == [0, 0]


def test_check_soma_rois(tmp_path: Path) -> None:
    """Stop without a soma ROI when one is recorded; warn when it is on another path."""
    names = np.array([["x_DMD1-TRIAL000001.dat"], ["x_DMD2-TRIAL000001.dat"]], dtype=object)
    assert check_soma_rois(tmp_path, names, None) == {"flagged": [], "soma_rois": []}
    _acquisition(tmp_path, 1, [1])
    _acquisition(tmp_path, 2, [])
    assert acquisition_soma_paths(tmp_path, names) == {0: [1]}
    with pytest.raises(MissingSomaRoisError, match="path 1"):
        check_soma_rois(tmp_path, names, None)
    with pytest.warns(UserWarning, match="sources would be seeded on the soma"):
        check_soma_rois(tmp_path, names, None, require=False)
    mask = np.zeros((5, 5), bool)
    mask[1:3, 1:3] = True
    soma = UserRoi("soma", "polygon", mask)
    ann = write_annotations_h5(
        tmp_path / "a.h5", [PathAnnotations(path=1), PathAnnotations(fn="f", rois=[soma], path=2)]
    )
    with pytest.warns(UserWarning, match="using the annotations"):
        info = check_soma_rois(tmp_path, names, ann)
    assert info == {"flagged": [1], "soma_rois": [2]}
    spine = UserRoi("spine 1", "circle", mask)
    no_soma = write_annotations_h5(tmp_path / "b.h5", [PathAnnotations(fn="f", rois=[spine])])
    with pytest.raises(MissingSomaRoisError, match="has none"):
        check_soma_rois(tmp_path, names, no_soma)


def test_session_imports_legacy_and_checks_somata(tmp_path: Path) -> None:
    """Open a session: stop on a recorded soma without ROIs, import ANNOTATIONS.mat."""
    table = make_session(tmp_path)
    raw, moco = tmp_path / "raw", tmp_path / "motion_correction"
    _acquisition(raw, 1, [1])
    with pytest.raises(MissingSomaRoisError):
        SiloSession.open(table)
    with pytest.warns(UserWarning):
        assert SiloSession.open(table, require_soma_rois=False).annotations is None
    assert SiloSession.open(table, inputs="collect").annotations is None  # not checked
    old, new = _images()
    write_legacy(tmp_path, _mask())
    write_old_movie(tmp_path, old)
    write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", new)
    with pytest.warns(UserWarning, match="ignore"), pytest.raises(MissingSomaRoisError):
        SiloSession.open(table, legacy_annotations="ignore")
    s = SiloSession.open(table)
    assert s.annotations == tmp_path / "annotations" / "annotations.h5"
    assert read_annotations(s.annotations)[0].rois[0].is_soma
    assert SiloSession.open(table).annotations == s.annotations  # read, not imported again


def test_session_reuses_an_import_in_the_work_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With savedr read-only the import goes to the work folder and is reused, not rewritten."""
    table = make_session(tmp_path)
    raw, moco = tmp_path / "raw", tmp_path / "motion_correction"
    _acquisition(raw, 1, [1])
    old, new = _images()
    write_legacy(tmp_path, _mask())
    write_old_movie(tmp_path, old)
    write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", new)
    read_only = tmp_path / "annotations"
    monkeypatch.setattr(silo_session, "_writable", lambda folder: folder != read_only)
    s = SiloSession.open(table)
    assert s.annotations == s.work_dir / "annotations" / "annotations.h5"
    stamp = s.annotations.stat().st_mtime_ns
    again = SiloSession.open(table)
    assert again.annotations == s.annotations
    assert s.annotations.stat().st_mtime_ns == stamp
    # a new registration (alignment file rewritten): imported again onto it
    write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", new * 1.5)
    SiloSession.open(table)
    assert s.annotations.stat().st_mtime_ns != stamp


def test_soma_check_handles_cycle_files_and_other_paths(tmp_path: Path) -> None:
    """CYCLE-split files find their record; soma ROIs on paths the session lacks do not count."""
    assert acquisition_stem("acq_DMD1-TRIAL000001-CYCLE-000000.dat") == "acq_DMD1"
    assert acquisition_stem("acq_DMD1-CYCLE-000003.dat") == "acq_DMD1"
    assert acquisition_stem("acq_DMD1-TRIAL000002.dat") == "acq_DMD1"
    assert acquisition_stem("acq_DMD1-CYCLE000003.dat") == "acq_DMD1"
    assert acquisition_stem("acq_DMD1-trial000001-cycle000000.dat") == "acq_DMD1"
    names = np.array([["acq_DMD1-CYCLE-000000.dat"], ["acq_DMD2-CYCLE-000000.dat"]], dtype=object)
    rec = {"neuron_id": 1, "soma_planes_raster": [1], "soma_planes_integration": []}
    (tmp_path / "acq_DMD1.annotation.json").write_text(json.dumps(rec))
    assert acquisition_soma_paths(tmp_path, names) == {0: [1]}
    mask = np.zeros((5, 5), bool)
    mask[1:3, 1:3] = True
    soma = UserRoi("soma", "polygon", mask)
    entries = [PathAnnotations(path=1), PathAnnotations(path=2)]
    entries.append(PathAnnotations(fn="f", rois=[soma], path=3))
    elsewhere = write_annotations_h5(tmp_path / "a.h5", entries)
    with pytest.raises(MissingSomaRoisError, match="has none"):
        check_soma_rois(tmp_path, names, elsewhere)


def test_soma_check_reads_every_acquisition_and_needs_soma_pixels(tmp_path: Path) -> None:
    """A later acquisition on a path that records a soma counts; an empty soma ROI does not."""
    names = np.array([["x_DMD1-TRIAL000001.dat", "y_DMD1-TRIAL000001.dat"]], dtype=object)
    _acquisition(tmp_path, 1, [])
    rec = {"neuron_id": 1, "soma_planes_raster": [2], "soma_planes_integration": []}
    (tmp_path / "y_DMD1.annotation.json").write_text(json.dumps(rec))
    assert acquisition_soma_paths(tmp_path, names) == {0: [2]}
    empty = UserRoi("soma", "polygon", np.zeros((5, 5), bool))
    ann = write_annotations_h5(tmp_path / "a.h5", [PathAnnotations(fn="f", rois=[empty])])
    with pytest.raises(MissingSomaRoisError, match="has none"):
        check_soma_rois(tmp_path, names, ann)


def test_annotations_file_appears_only_when_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write leaves the earlier file as it was and no partial file."""
    mask = np.zeros((5, 5), bool)
    mask[1:3, 1:3] = True
    entries = [PathAnnotations(fn="f", rois=[UserRoi("soma", "polygon", mask)])]
    out = write_annotations_h5(tmp_path / "a.h5", entries)
    before = out.read_bytes()

    def fail_midway(path: Path, *args: object) -> None:
        """Write part of a file, then fail.

        Raises
        ------
        OSError
            Always.
        """
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(legacy_annotations, "_write_entries", fail_midway)
    with pytest.raises(OSError, match="disk full"):
        write_annotations_h5(out, entries)
    assert out.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["a.h5"]


def test_tiff_pages_are_turned_even_when_square(tmp_path: Path) -> None:
    """A TIFF movie's (cols, rows) pages give a (rows, cols) mean; NaN frames are skipped."""
    import tifffile

    img = np.arange(36, dtype=np.float32).reshape(6, 6)
    pages = np.repeat(img.T[None], 4, axis=0)
    pages[0, 1, 2] = np.nan
    tifffile.imwrite(tmp_path / "m.tif", pages, photometric="minisblack")
    got = legacy_annotations._movie_mean(tmp_path / "m.tif", (6, 6), n_frames=2)
    np.testing.assert_allclose(got, img)


def test_import_falls_back_when_savedr_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing folder that refuses files is not used for the imported annotations."""
    folder = tmp_path / "annotations"
    assert _writable(folder) and list(folder.iterdir()) == []

    def refuse(self: Path, *args: object, **kwargs: object) -> None:
        """Refuse to create a file (a read-only mount).

        Raises
        ------
        PermissionError
            Always.
        """
        raise PermissionError(f"{self}: read-only")

    monkeypatch.setattr(Path, "touch", refuse)
    assert not _writable(folder)


def test_staged_commands_need_soma_rois_only_with_user_rois(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--set user_rois=false lifts the soma check in the staged commands, as in giant silo."""
    seen = {}

    def fake_open(cls: type, *args: object, **kwargs: object) -> None:
        """Record the options the session is opened with."""
        seen.update(kwargs)

    monkeypatch.setattr(SiloSession, "open", classmethod(fake_open))
    args = argparse.Namespace(
        command="silo-localize",
        trial_table="trial_table.h5",
        moco_dir=None,
        data_dir=None,
        out_dir=None,
        work_dir=None,
        annotations=None,
        legacy_annotations="import",
        allow_missing_soma_rois=False,
    )
    cli_silo._session(args, SiloParams(user_rois=False))
    assert seen["require_soma_rois"] is False
    cli_silo._session(args, SiloParams())
    assert seen["require_soma_rois"] is True
    args.allow_missing_soma_rois = True
    cli_silo._session(args, SiloParams())
    assert seen["require_soma_rois"] is False
