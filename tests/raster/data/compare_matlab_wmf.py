"""Audit the public WMF call against every checkpoint in the full MATLAB H5.

Generate the fixture with ``make_matlab_wmf.m`` and GIAnT-MATLAB e61873b.
The generator includes ``close_pair`` and ``close_pair_no_deblend`` by
default. For the two real-crop cases, copy the ``actT`` and ``excludeMask``
datasets from ``real_crop/in`` in the checked-in fixture to the root of
``fixtures/real_crop_input.h5`` beside the MATLAB script.

Run from the repository root with the source tree on PYTHONPATH:
python -m tests.raster.data.compare_matlab_wmf /path/to/matlab_wmf_full.h5
"""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import h5py
import numpy as np

from giant_python.extraction.raster import wmf
from tests.raster.wmf_reference import load_case

# Group columns by stage to keep the generated Markdown tables readable.
_TABLES = (
    ("Trial standardization and coverage", ("zT", "zA", "Z", "Zh1", "Zh2")),
    ("Matched filters", ("K", "R", "F", "Fh1", "Fh2")),
    ("Local maxima and dip", ("cand", "kept", "seeds_centroid")),
    ("Deblending", ("seeds_deblend", "v_deblend", "anchor", "dbg/added")),
    ("Final outputs", ("seeds", "value", "nTrials", "added")),
)


def _trace(act, mask, params):
    """Observe the actual implementation, including paths that skip the fit."""
    with ExitStack() as stack:

        outputs = {}

        def record(name):
            """Capture this helper's results in the order the port calls it."""
            results = outputs[name] = []
            original = getattr(wmf, name)

            def run(*args, **kwargs):
                """Observe the unmodified stage result."""
                result = original(*args, **kwargs)
                results.append(result)
                return result

            stack.enter_context(patch.object(wmf, name, run))

        for name in (
            "_trial_images",
            "_combine_trials",
            "_wmf_image",
            "_candidates",
            "_keep_candidates",
            "_centroids",
        ):
            record(name)
        before_final = {}

        def finish(seeds, values, added, anchors, *rest):
            """Capture fit results before anchor repair and activity checks."""
            before_final.update(
                seeds_deblend=seeds.copy(),
                v_deblend=values.copy(),
                anchor=anchors.copy(),
            )
            before_final["dbg/added"] = added.copy()
            return original_finish(seeds, values, added, anchors, *rest)

        original_finish = wmf._finish_seeds
        stack.enter_context(patch.object(wmf, "_finish_seeds", finish))
        seeds, info = wmf.find_sources_wmf(act, **params, exclude_mask=mask)
    z_t, z_a = outputs["_trial_images"][0]
    got = dict(
        info,
        seeds=seeds,
        nTrials=info["n_trials"],
        zT=z_t,
        zA=z_a,
        cand=outputs["_candidates"][0],
        kept=outputs["_keep_candidates"][0],
        seeds_centroid=outputs["_centroids"][0],
        **before_final,
    )
    for h, (z, filters) in enumerate(
        zip(outputs["_combine_trials"][1:], outputs["_wmf_image"][1:]), 1
    ):
        got[f"Zh{h}"], got[f"Fh{h}"] = z, filters[0]
    return got


def _compare(key, got, ref):
    """Check shape, non-finite locations, discrete fields and tolerances."""
    assert got.shape == ref.shape, key
    for flag in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(flag(got), flag(ref), err_msg=key)
    if key in ("cand", "kept"):
        np.testing.assert_array_equal(got[:, :2], ref[:, :2], err_msg=key)
    if key in ("added", "dbg/added", "anchor", "nTrials"):
        np.testing.assert_array_equal(got, ref, err_msg=key)
    elif key in ("seeds", "seeds_centroid", "seeds_deblend"):
        tol = 1e-9 if key == "seeds_centroid" else 1e-6
        assert np.linalg.norm(got - ref, axis=1).max(initial=0) <= tol, key
    else:
        tol = 1e-12 if key in ("zT", "zA", "Z", "Zh1", "Zh2") else 1e-9
        np.testing.assert_allclose(got, ref, atol=tol, rtol=tol, err_msg=key)
    finite = np.isfinite(ref)
    mag = np.abs(ref[finite].astype(float))
    diff = np.abs(got[finite].astype(float) - ref[finite].astype(float))
    nonzero = mag != 0
    return diff.max(initial=0), (diff[nonzero] / mag[nonzero]).max(initial=0)


def compare_case(group):
    """Compare every supplied field and return the errors and seed counts."""
    act, mask, params, out, dbg = load_case(group)
    if "added" not in dbg:
        raise ValueError(
            f"{group.name} is missing the dbg/added checkpoint. "
            "Run make_matlab_wmf.m to generate the full MATLAB fixture."
        )
    dbg["dbg/added"] = dbg.pop("added")
    ref = dict(out, **dbg)
    got = _trace(act, mask, params)
    errors = {key: _compare(key, got[key], val) for key, val in ref.items()}
    for key in ("Zh1", "Zh2", "Fh1", "Fh2"):
        assert (key in got) == (key in ref), key
    shifts = np.linalg.norm(got["seeds"] - out["seeds"], axis=1)
    return errors, (
        len(shifts),
        int(got["added"].sum()),
        shifts.max(initial=0),
    )


def print_tables(path):
    """Print per-case absolute and pointwise relative maxima as Markdown."""
    with h5py.File(path, "r") as f:
        cases = {name: compare_case(group) for name, group in f.items()}
    print("| Case | Seeds | Added | Maximum displacement (px) | Seed parity |")
    print("|---|---:|---:|---:|---|")
    for name, (_, (n, added, shift)) in cases.items():
        print(f"| {name} | {n} | {added} | {shift:.3g} | pass |")
    for title, keys in _TABLES:
        print(f"\n#### {title}\n")
        print("| Case | " + " | ".join(keys) + " |")
        print("|---|" + "---:|" * len(keys))
        for name, (errors, _) in cases.items():
            row = []
            for key in keys:
                if key not in errors:
                    row.append("n/a")
                else:
                    a, r = errors[key]
                    row.append(f"{a:.3g} / {r:.3g}")
            print(f"| {name} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture")
    print_tables(parser.parse_args().fixture)
