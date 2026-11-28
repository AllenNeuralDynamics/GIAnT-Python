"""GFP kind of the F0 training data (giant export-f0-injected) on a
synthetic recording with injected events."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.cli import main
from giant_python.export.f0_injected import export_injected
from giant_python.export.f0_training import ExportOptions
from giant_python.io import slap2_raster
from giant_python.pipeline.register import register_multiroi
from giant_python.registration import multiroi
from giant_python.simulation import injection as inj

from ..registration.synthetic import (
    make_layout,
    online_offsets,
    write_recording,
)
from ..simulation.test_injection import (
    BRIGHT,
    BRIGHT_AT,
    N_CYCLES,
    registered_table,
)


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    """A synthetic recording, registered as two trials, a copy with bright
    injected events, the copy registered and compared (positions on the
    copy's grid); the raster layouts patched while the module's tests run
    (the synthetic files have no real header)."""
    root = tmp_path_factory.mktemp("gfpkind")
    path = root / "rec" / "inj_DMD1-TRIAL000001.dat"
    path.parent.mkdir()
    layout = make_layout(path, n_cycles=N_CYCLES, seed=5)
    offs = online_offsets(layout.total_lines)
    write_recording(layout, seed=6, online=offs)
    path.with_name("inj_DMD1.meta").write_bytes(b"meta" * 100)
    mp = pytest.MonkeyPatch()
    mp.setattr(multiroi, "raster_layout", lambda p: layout)
    reg = root / "reg"
    reg.mkdir()
    table = registered_table(layout, reg, True, [(1, 4800), (4801, 9700)])
    out = root / "copy"
    mp.setattr(inj, "raster_layout", lambda p: layout)
    inj.inject_session(
        table, out, paths=(1,), settings=BRIGHT, positions=BRIGHT_AT
    )
    copy_layout = replace(
        layout, files=(str(out / "raw" / Path(layout.files[0]).name),)
    )
    mp.setattr(multiroi, "raster_layout", lambda p: copy_layout)
    register_multiroi(
        out / "trial_table.h5",
        {"maxshift": 6, "compensate_online": True},
        execution={"device": "cpu", "max_workers": 1},
    )
    assert inj.main(["compare", str(out)]) == 0
    # f0_injected reads the original's layout and replaces its files
    mp.setattr(slap2_raster, "raster_layout", lambda p: layout)
    yield out
    mp.undo()


def test_activity_is_the_injected_photons(copy, tmp_path):
    """The activity holds the injected photons as drawn: their sum matches
    the noiseless expectation within Poisson noise, nothing is injected
    far from the sources, and the file has the training layout."""
    s = export_injected(
        copy, tmp_path / "out", ExportOptions(label="syn"), expected=True
    )
    assert [q["trial"] for q in s["trials"]] == [1, 2]
    truth = inj.read_truth(copy / inj.TRUTH_NAME)["paths"][1]
    for q in s["trials"]:
        assert "error" not in q, q
        assert q["kind"] == "gfp_injected" and q["nSources"] == 3
        assert q["drawnOverExpected"] == pytest.approx(1.0, abs=0.05)
        with h5py.File(q["file"], "r") as f:
            a, m = f["activity"][0], f["movie"][0]
            e = f["activity_expected"][0]
            sup = f["mask/footprint_support"][()].astype(bool)
            r0, c0 = (int(v) for v in np.ravel(f.attrs["cropOriginRC"]))
            assert a.shape == m.shape and e.shape == a.shape
            assert f.attrs["kind"] == "gfp_injected"
            assert int(f.attrs["originalTrial"]) == q["trial"]
            pr, pc = f["sources/peak_row"][()], f["sources/peak_col"][()]
        pos = truth["trials_detail"][q["trial"]]["positions_copy_rc"]
        np.testing.assert_array_equal(pr, np.rint(pos[:, 0]).astype(int) - r0)
        np.testing.assert_array_equal(pc, np.rint(pos[:, 1]).astype(int) - c0)
        assert sup.any() and np.abs(a[:, ~sup]).max() < 1e-2 * a.max()
        assert e[:, sup].sum() > 0 and a[:, sup].sum() == pytest.approx(
            e[:, sup].sum(), rel=0.05
        )


def test_cli_and_selection(copy, tmp_path):
    """giant export-f0-injected writes the chosen trial; trials the copy
    does not have are refused."""
    out = tmp_path / "out"
    rc = main(["export-f0-injected", str(copy), str(out), "--trials", "2"])
    assert rc == 0
    assert (out / "Path1" / "trial_002.h5").exists()
    assert not (out / "Path1" / "trial_001.h5").exists()
    with pytest.raises(SystemExit) as e:
        main(["export-f0-injected", str(copy), str(out), "--trials", "3"])
    assert e.value.code == 2
