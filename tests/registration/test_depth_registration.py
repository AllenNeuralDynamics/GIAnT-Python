"""Registration with the depth estimate: outputs, failures and trials registered before."""

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from giant_python.io.hdf5 import save_struct_h5
from giant_python.io.slap2_raster import RasterLayout
from giant_python.pipeline import register
from giant_python.registration import depth, multiroi

from .synthetic import make_layout, scene, write_recording

STEM = "E1T1DMD1"
MOVIE = f"{STEM}_REGISTERED_DOWNSAMPLED-80Hz.h5"
ADATA = f"{STEM}_ALIGNMENTDATA.h5"
SIDE = f"{STEM}_STACKDEPTH-80Hz.h5"
Z = np.arange(9.0) - 24.0
PLANE = 5  # the recording's scene


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> RasterLayout:
    """Write a synthetic recording.

    Returns
    -------
    RasterLayout
        Its layout.
    """
    path = tmp_path_factory.mktemp("depth") / "synthetic_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=1400, seed=11)
    write_recording(layout, seed=12)
    return layout


def _stack(layout: RasterLayout) -> depth.ReferenceStack:
    """Return a stack whose plane PLANE is the recording's scene, blending into others around it.

    Returns
    -------
    ReferenceStack
        The stack, with the recording's two channels.
    """
    img = scene(layout)
    noise = gaussian_filter(np.random.default_rng(8).random((Z.size, *img.shape)), (1.5, 1.5, 1.5))
    noise = 2 + 60 * ((noise - noise.min()) / np.ptp(noise)) ** 2
    w = np.exp(-0.5 * ((np.arange(Z.size) - PLANE) / 2.0) ** 2)[:, None, None]
    planes = w * img + (1 - w) * noise
    return depth.make_stack(np.stack([planes, 0.5 * planes]).astype(np.float32), Z, (1, 2))


def _write_table(layout: RasterLayout, savedr: Path, stack: depth.ReferenceStack | None) -> Path:
    """Write a single-trial table, with the reference stack if given.

    Returns
    -------
    Path
        The table.
    """
    dat = Path(layout.files[0])
    info = {"first_line": np.array([[1.0]]), "last_line": np.array([[3000.0]])}
    if stack is not None:
        pages = stack.images.swapaxes(0, 1).reshape(-1, *stack.images.shape[2:])
        info["ref_stack"] = {
            "DMD1": {
                "IM": pages.transpose(2, 1, 0),
                "Zs": stack.z,
                "channels": np.array([stack.channels], float),
            }
        }
    table = savedr / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(savedr),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[1.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": info,
        },
    )
    return table


def _content(path: Path, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """Return the SHA-256 of every dataset of a file.

    Returns
    -------
    dict of str
        By name, without those that start with one of skip.
    """
    out = {}

    def visit(name: str, obj: h5py.HLObject) -> None:
        """Hash one dataset."""
        if isinstance(obj, h5py.Dataset) and not name.startswith(skip or ("\0",)):
            value = obj[()]
            data = repr(value).encode() if obj.dtype == object else np.asarray(value).tobytes()
            out[name] = hashlib.sha256(data).hexdigest()

    with h5py.File(path) as f:
        f.visititems(visit)
    return out


def _register(table: Path, **kwargs: object) -> np.ndarray:
    """Register the table's trial on the CPU.

    Returns
    -------
    np.ndarray
        registration_failed.
    """
    fields = register.register_multiroi(
        table,
        params={"maxshift": 5, "save_tif": False, "schedule": "grow"},
        execution={"device": "cpu", "max_workers": 1},
        stats=False,
        **kwargs,
    )
    return fields["registration_failed"]


def test_registration_saves_depths_and_nothing_else_changes(
    recording: RasterLayout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a stack in the table the alignment file gains stackDepth; the rest is identical.

    A trial registered without it gets a sidecar, without being registered
    again.
    """
    monkeypatch.setattr(multiroi, "raster_layout", lambda _path: recording)
    stack = _stack(recording)
    out = {}
    for name, ref, kwargs in (
        ("with", stack, {}),
        ("off", stack, {"stack_depth": False}),
        ("none", None, {}),
    ):
        (tmp_path / name).mkdir()
        table = _write_table(recording, tmp_path / name, ref)
        assert not _register(table, **kwargs).any()
        out[name] = tmp_path / name / "motion_correction"
        assert not (out[name] / SIDE).exists()
    for name in ("off", "none"):
        assert depth.read_depth(out[name], STEM) is None
        assert _content(out[name] / MOVIE) == _content(out["with"] / MOVIE)
        assert _content(out[name] / ADATA, ("slap2/timing",)) == _content(
            out["with"] / ADATA, (depth.DEPTH_GROUP, "slap2/timing")
        )
    got = depth.read_depth(out["with"], STEM, stack.digest)
    with h5py.File(out["with"] / ADATA) as f:
        n = f["motionDSr"].size
        crop = [float(f[f"slap2/{k}"][()].ravel()[0]) - 1 for k in ("cropRow", "cropCol")]
    assert got.z.size == n and np.isfinite(got.z).mean() > 0.9
    np.testing.assert_allclose([got.placement.row, got.placement.col], crop, atol=2.5)
    assert got.placement.corr > 0.8
    assert abs(got.placement.z - Z[PLANE]) < 1.0
    # the kept trial gets the estimate beside it, equal to registration's own
    monkeypatch.setattr(multiroi, "register_trial", None)  # not registered again
    table = tmp_path / "off" / "trial_table.h5"
    before = _content(out["off"] / ADATA)
    assert not _register(table).any()
    assert _content(out["off"] / ADATA) == before
    side = depth.read_depth(out["off"], STEM, stack.digest)
    np.testing.assert_allclose(side.z, got.z, atol=2e-3)
    assert not _register(tmp_path / "with" / "trial_table.h5").any()
    assert not (out["with"] / SIDE).exists()


def test_a_failed_estimate_does_not_fail_the_trial(
    recording: RasterLayout,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Errors of the estimate are logged; the trial and its other fields are saved."""
    monkeypatch.setattr(multiroi, "raster_layout", lambda _path: recording)
    stack = _stack(recording)
    folders = {}
    for name in ("place", "add", "table"):
        (tmp_path / name).mkdir()
        folders[name] = tmp_path / name / "motion_correction"

    def broken(*_args: object, **_kwargs: object) -> None:
        """Fail.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("broken estimate")

    with monkeypatch.context() as m:
        m.setattr(depth, "place", broken)
        assert not _register(_write_table(recording, tmp_path / "place", stack)).any()
    with monkeypatch.context() as m:
        m.setattr(depth.DepthEstimator, "add", broken)
        assert not _register(_write_table(recording, tmp_path / "add", stack)).any()
    assert caplog.text.count("saving without it") == 2
    few = depth.ReferenceStack(stack.images[:, :3], Z[:3], (1, 2), "")
    assert not _register(_write_table(recording, tmp_path / "table", few)).any()
    assert "3 planes" in caplog.text
    for folder in folders.values():
        with h5py.File(folder / ADATA) as f:
            assert depth.DEPTH_GROUP not in f
            assert "focusLoss" in f
