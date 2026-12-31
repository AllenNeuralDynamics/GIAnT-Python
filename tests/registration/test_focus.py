"""Loss of in-focus structure of registered frames (registration.focus)."""

import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from giant_python.io.hdf5 import write_matlab_value
from giant_python.registration import focus

HZ = 80.0


def _structure(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Return a positive image with fine structure on a broad background.

    Returns
    -------
    np.ndarray
        Expected photons per pixel (about 3 to 30).
    """
    fine = gaussian_filter(rng.random(shape), 1.5)
    fine = (fine - fine.min()) / np.ptp(fine)
    broad = gaussian_filter(rng.random(shape), 12)
    broad = (broad - broad.min()) / np.ptp(broad)
    return 3.0 + 6.0 * broad + 20.0 * fine**2


def _movie(
    n: int = 1200, shape: tuple[int, int] = (96, 72), seed: int = 0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a two-channel photon-count movie with a focal shift, a dim and a blank frame.

    Returns
    -------
    movie : np.ndarray
        (frames, 2, rows, cols) float32.
    marks : dict
        Frame indices of the events: 'shift' (in-focus structure 20%
        dimmer), 'dim' (whole frame 20% dimmer) and 'blank' (NaN).
    """
    rng = np.random.default_rng(seed)
    t = np.stack([_structure(rng, shape), 0.5 * _structure(rng, shape)])
    broad = np.stack([gaussian_filter(c, 20) for c in t])
    rate = np.repeat(t[None], n, 0)
    marks = {
        "shift": n // 4 + np.arange(6),
        "dim": n // 2 + np.arange(6),
        "blank": np.array([3 * n // 4]),
    }
    rate[marks["shift"]] = broad + 0.8 * (t - broad)
    rate[marks["dim"]] = 0.8 * t
    movie = rng.poisson(rate).astype(np.float32)
    movie[:, :, :3, :] = np.nan  # an unimaged edge
    movie[marks["blank"]] = np.nan
    return movie, marks


def test_loss_measures_lost_fine_structure_and_ignores_brightness() -> None:
    """A frame whose in-focus structure is 20% dimmer has a loss near 0.2.

    A frame 20% dimmer overall has a gain near 0.8 and a loss near 0; an
    unimaged frame gives NaN.
    """
    movie, marks = _movie()
    gain, loss = focus.focus_statistics(movie, 2, HZ)
    assert gain.shape == loss.shape == (movie.shape[0], 2)
    quiet = np.ones(movie.shape[0], bool)
    for idx in marks.values():
        quiet[idx] = False
    assert np.isnan(loss[marks["blank"]]).all()
    sd = np.nanstd(loss[quiet], axis=0)
    assert (sd < 0.04).all()
    # about 0.2: the shift dims structure finer than 20 px, the loss measures
    # structure finer than 8 px
    np.testing.assert_allclose(loss[marks["shift"]].mean(0), 0.2, atol=0.05)
    np.testing.assert_allclose(loss[marks["dim"]].mean(0), 0.0, atol=0.03)
    np.testing.assert_allclose(gain[marks["dim"]].mean(0), 0.8, atol=0.03)
    np.testing.assert_allclose(np.nanmedian(gain[quiet], 0), 1.0, atol=0.01)


def _write_h5_movie(path: Path, movie: np.ndarray) -> None:
    """Write (frames, channels, rows, cols) as registration's HDF5 movie (pages, cols, rows)."""
    pages = movie.reshape(-1, *movie.shape[2:]).transpose(0, 2, 1)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=pages, chunks=(1, *pages.shape[1:]))


def test_movie_files_and_registration_templates_give_the_same_values(tmp_path: Path) -> None:
    """HDF5 and TIFF movies give the array's values; so do templates summed beforehand.

    Orientation (rows and columns swapped in the file) does not change
    the statistics.
    """
    import tifffile

    movie, _ = _movie(n=900)
    ref = focus.focus_statistics(movie, 2, HZ)
    h5 = tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
    _write_h5_movie(h5, movie)
    tif = tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif"
    with tifffile.TiffWriter(tif, bigtiff=True) as tw:
        for page in movie.reshape(-1, *movie.shape[2:]).transpose(0, 2, 1):
            tw.write(page)
    bounds = focus.chunk_bounds(movie.shape[0], HZ)
    sums = np.stack([np.nansum(movie[a:b], 0, dtype=np.float64) for a, b in bounds])
    counts = np.stack([np.isfinite(movie[a:b]).sum(0).astype(np.float64) for a, b in bounds])
    sums, counts = sums.transpose(0, 1, 3, 2), counts.transpose(0, 1, 3, 2)
    for got in (
        focus.focus_statistics(h5, 2, HZ),
        focus.focus_statistics(tif, 2, HZ),
        focus.focus_statistics(h5, 2, HZ, templates=(sums, counts)),
    ):
        for a, b in zip(got, ref):
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_chunks_are_those_of_rec_neg_err() -> None:
    """Chunks of at most 10 s, of nearly equal length, cover every frame once."""
    assert focus.chunk_bounds(0, HZ) == []
    assert focus.chunk_bounds(800, HZ) == [(0, 800)]
    b = focus.chunk_bounds(1406, HZ)
    assert b == [(0, 703), (703, 1406)]
    b = focus.chunk_bounds(2253, HZ)
    assert len(b) == 3 and b[0][0] == 0 and b[-1][1] == 2253
    assert all(b0[1] == b1[0] for b0, b1 in zip(b, b[1:]))


def _write_alignment(path: Path, n: int, motion: float = 0.0, fields: dict | None = None) -> None:
    """Write the alignment fields the statistics' readers use."""
    with h5py.File(path, "w") as f:
        for key, value in {
            "alignHz": HZ,
            "numChannels": 2.0,
            "DSframes": np.arange(n, dtype=np.float64) * 10,
            "motionDSr": np.full(n, motion),
            "motionDSc": np.zeros(n),
            "recNegErr": np.zeros(n),
            **(fields or {}),
        }.items():
            write_matlab_value(f, key, value)
        if fields:
            focus.mark_version(f)


def test_saved_fields_are_read_back_as_frames_by_channels(tmp_path: Path) -> None:
    """Alignment fields of the current version are read as (frames, channels).

    Fields of another version are not.
    """
    rng = np.random.default_rng(1)
    gain, loss = rng.random((50, 2)), rng.random((50, 2))
    path = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    _write_alignment(path, 50, fields=focus.focus_fields(gain, loss))
    got = focus.read_focus(path)
    assert got is not None
    np.testing.assert_allclose(got[0], gain.astype(np.float32))
    np.testing.assert_allclose(got[1], loss.astype(np.float32))
    with h5py.File(path, "r+") as f:
        f[focus.LOSS_FIELD].attrs["focus_version"] = focus.FOCUS_VERSION + 1
    assert focus.read_focus(path) is None


def test_sidecar_serves_its_registration_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar is read while the registration it was made from stands.

    It is ignored once the trial is registered again, and the loss is
    then computed from the movie.
    """
    movie, _ = _movie(n=400)
    _write_h5_movie(tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5", movie)
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    _write_alignment(adata, 400)
    side = focus.write_sidecar(tmp_path, "E1T1DMD1")
    assert side == tmp_path / "E1T1DMD1_FOCUS-80Hz.h5"
    ref = focus.focus_statistics(movie, 2, HZ)[1]

    def no_compute(*args: object, **kwargs: object) -> None:
        """Fail: the sidecar should be read.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("computed again")

    monkeypatch.setattr(focus, "focus_statistics", no_compute)
    loss, hz = focus.trial_path_focus(tmp_path, "E1T1DMD1")
    assert hz == HZ
    np.testing.assert_allclose(loss, ref.astype(np.float32), equal_nan=True)
    # an up-to-date sidecar is kept
    assert focus.write_sidecar(tmp_path, "E1T1DMD1") == side
    monkeypatch.undo()
    # the movie written again: the sidecar describes another file
    movie_path = tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
    os.utime(movie_path, ns=(10**18, 10**18))
    assert focus._read_sidecar(side, adata, movie_path) is None
    assert focus.write_sidecar(tmp_path, "E1T1DMD1") == side
    assert focus._read_sidecar(side, adata, movie_path) is not None
    # a TIFF at the same rate is read before the HDF5 movie the sidecar is of
    import tifffile

    tif = tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif"
    tifffile.imwrite(tif, movie.reshape(-1, *movie.shape[2:]))
    assert focus._read_sidecar(side, adata, tif) is None
    tif.unlink()
    _write_alignment(adata, 400, motion=0.5)  # registered again
    calls = []
    real = focus.focus_statistics

    def counted(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        """Count the computations.

        Returns
        -------
        tuple of np.ndarray
            The statistics.
        """
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(focus, "focus_statistics", counted)
    focus._CACHE.clear()
    loss2, _ = focus.trial_path_focus(tmp_path, "E1T1DMD1")
    focus.trial_path_focus(tmp_path, "E1T1DMD1")  # kept in memory
    assert len(calls) == 1
    np.testing.assert_allclose(loss2, ref, equal_nan=True)


def test_alignment_fields_take_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Statistics saved by registration are used; no sidecar is written for them."""
    loss = np.full((30, 2), 0.25)
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    _write_alignment(adata, 30, fields=focus.focus_fields(np.ones((30, 2)), loss))
    _write_h5_movie(
        tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5", np.ones((30, 2, 8, 8), np.float32)
    )
    monkeypatch.setattr(focus, "focus_statistics", None)  # never called
    got, _ = focus.trial_path_focus(tmp_path, "E1T1DMD1")
    np.testing.assert_allclose(got, 0.25)
    assert focus.write_sidecar(tmp_path, "E1T1DMD1") is None
    assert focus.trial_path_focus(tmp_path, "E1T2DMD1") is None


def test_backfill_writes_every_sidecar(tmp_path: Path) -> None:
    """Write a sidecar per trial-path with giant focus-stats; report the rest."""
    from giant_python.cli import main

    movie, _ = _movie(n=200)
    for stem in ("E1T1DMD1", "E1T1DMD2"):
        _write_h5_movie(tmp_path / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", movie)
        _write_alignment(tmp_path / f"{stem}_ALIGNMENTDATA.h5", 200)
    _write_alignment(tmp_path / "E1T2DMD1_ALIGNMENTDATA.h5", 200)  # no movie
    assert main(["focus-stats", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.glob("*_FOCUS-80Hz.h5")) == [
        "E1T1DMD1_FOCUS-80Hz.h5",
        "E1T1DMD2_FOCUS-80Hz.h5",
    ]


def test_the_movie_is_the_one_silo_reads(tmp_path: Path) -> None:
    """The movie at the alignment's rate is preferred, and a TIFF to an HDF5 file."""
    for name in ("-40Hz.tif", "-80Hz.h5", "-80Hz.tif", "-80Hz.tif.partial"):
        (tmp_path / f"E1T1DMD1_REGISTERED_DOWNSAMPLED{name}").write_bytes(b"")
    pick = focus.registered_movie
    assert pick(tmp_path, "E1T1DMD1", 80.0).name.endswith("-80Hz.tif")
    (tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif").unlink()
    assert pick(tmp_path, "E1T1DMD1", 80.0).name.endswith("-80Hz.h5")
    assert pick(tmp_path, "E1T1DMD1", 40.0).name.endswith("-40Hz.tif")
    assert pick(tmp_path, "E1T1DMD1", 79.7).name.endswith("-80Hz.h5")  # names have whole rates
    assert pick(tmp_path, "E1T2DMD1", 80.0) is None


def test_concurrent_writers_leave_one_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that finds the same sidecar put in place first keeps it.

    Each writer has a temporary file of its own, which is removed in every
    case.
    """
    movie, _ = _movie(n=200)
    _write_h5_movie(tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5", movie)
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    _write_alignment(adata, 200)
    side = focus.write_sidecar(tmp_path, "E1T1DMD1")
    real = os.replace
    temps = []

    def busy(src: str | Path, dst: str | Path) -> None:
        """Refuse as Windows does while another process reads the sidecar.

        Raises
        ------
        PermissionError
            Always.
        """
        temps.append(Path(src))
        raise PermissionError("in use")

    monkeypatch.setattr(focus.os, "replace", busy)
    assert focus.write_sidecar(tmp_path, "E1T1DMD1", overwrite=True) == side
    assert temps and temps[0] != side.with_name(side.name + ".partial")
    assert not list(tmp_path.glob("*.partial"))
    monkeypatch.setattr(focus.os, "replace", real)
    side.unlink()
    _write_alignment(tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5", 200, motion=0.5)
    monkeypatch.setattr(focus.os, "replace", busy)
    with pytest.raises(PermissionError):  # nothing valid in place: an error
        focus.write_sidecar(tmp_path, "E1T1DMD1")
    assert not list(tmp_path.glob("*.partial"))
