"""CLI subcommand ``giant calibrate-unmixing`` for bleedthrough calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .calibration.estimate import (
    SingleIndicatorParams,
    SomaCalibrationParams,
    calibrate_session,
)
from .calibration.unmixing import (
    CalibrationKey,
    UnmixingRegistry,
    bundled_registry_path,
    normalize_indicator,
    parse_acquisition_json,
    parse_instrument_json,
    user_registry_path,
)

UNMIXING_COMMANDS = ("calibrate-unmixing",)
"""CLI subcommands owned by :mod:`giant_python.cli_unmixing`."""


def add_unmixing_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Attach ``giant calibrate-unmixing`` to the top-level parser.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers action of the ``giant`` CLI.
    """
    p = subparsers.add_parser(
        "calibrate-unmixing",
        help="Measure SLAP2 cross-channel spectral bleedthrough from registered "
        "80 Hz movies and optionally update a rig calibration registry.",
    )
    p.add_argument(
        "moco_dir",
        help="Motion-correction folder with registered 80 Hz movies and ALIGNMENTDATA.",
    )
    p.add_argument(
        "--mode",
        choices=("soma", "single-indicator"),
        required=True,
        help="'soma' measures secondary->activity bleedthrough from annotated somata "
        "(e.g. red calcium into green); 'single-indicator' measures "
        "activity->secondary bleedthrough from a single-indicator recording.",
    )
    p.add_argument(
        "--activity-channel",
        type=int,
        choices=(1, 2),
        default=1,
        help="One-based physical channel of the primary activity signal (default: 1; "
        "use 2 for flipped rigs such as Wisconsin).",
    )
    p.add_argument(
        "--annotations",
        default=None,
        help="Path to annotations.h5 containing soma ROIs (required for --mode soma).",
    )
    p.add_argument(
        "--session-id",
        default=None,
        help="Session label recorded in provenance (default: parent folder name).",
    )
    p.add_argument(
        "--asset-uri",
        default="",
        help="Source asset URI (preferably s3://aind-open-data/<prefix>) recorded in provenance.",
    )
    p.add_argument(
        "--codeocean-asset-id",
        default="",
        help="Optional Code Ocean data asset UUID recorded in provenance.",
    )
    p.add_argument(
        "--instrument-json",
        default=None,
        help="Path to AIND instrument.json (used to build the rig calibration key).",
    )
    p.add_argument(
        "--acquisition-json",
        default=None,
        help="Path to AIND acquisition.json (used to infer indicators and rig ID).",
    )
    p.add_argument(
        "--instrument-id",
        default=None,
        help="Explicit rig ID override (when instrument.json is not provided).",
    )
    p.add_argument(
        "--ch1-indicator",
        default=None,
        help="Explicit physical channel 1 indicator override.",
    )
    p.add_argument(
        "--ch2-indicator",
        default=None,
        help="Explicit physical channel 2 indicator override.",
    )
    p.add_argument(
        "--registry",
        default=None,
        help="Unmixing registry JSON path to update (only updated when --update-registry "
        "is set or --registry is given).",
    )
    p.add_argument(
        "--update-registry",
        action="store_true",
        help="Update the registry with this session's measurement (uses --registry "
        "or the default user registry path).",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Write the detailed JSON calibration QC report to this path.",
    )
    p.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Cap the number of trial-paths processed (useful for quick checks).",
    )
    p.add_argument(
        "--event-z",
        type=float,
        default=5.0,
        help="Minimum matched-filter Z-score for detected events (default: 5.0).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Allow calibration even when declared channel indicators conflict with --mode.",
    )


def _resolve_key(args: argparse.Namespace) -> CalibrationKey | None:
    """Build a :class:`CalibrationKey` from CLI flags and optional AIND JSONs.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    CalibrationKey or None
        Constructed key, or None if no rig identifier was provided.

    Raises
    ------
    ValueError
        If both channel indicators resolve to ``'none'``.
    """
    optics = parse_instrument_json(args.instrument_json) if args.instrument_json else None
    meta = (
        parse_acquisition_json(args.acquisition_json, optics=optics)
        if args.acquisition_json
        else None
    )
    iid = (
        args.instrument_id
        or (meta.instrument_id if meta else "")
        or (optics.instrument_id if optics else "")
    )
    if not iid:
        return None
    sig = optics.optical_signature if optics else ""
    if meta and meta.excitation_nm:
        exc = meta.excitation_nm
    elif optics and optics.excitation_nm:
        exc = optics.excitation_nm
    else:
        exc = (1035,)

    # Physical file channel wiring is independent of activity_channel (which only
    # selects analysis order). Standard AIND acquisitions wire green->ch1 and
    # red->ch2; flipped rigs should pass --ch1-indicator / --ch2-indicator.
    g_ind = meta.green_indicator if meta else "none"
    r_ind = meta.red_indicator if meta else "none"
    ch1_ind = args.ch1_indicator or g_ind
    ch2_ind = args.ch2_indicator or r_ind
    key = CalibrationKey(
        instrument_id=iid,
        optical_signature=sig,
        ch1_indicator=ch1_ind,
        ch2_indicator=ch2_ind,
        excitation_nm=exc,
    )
    if key.ch1_indicator == "none" and key.ch2_indicator == "none":
        raise ValueError(
            "Updating a registry requires at least one indicator via "
            "--acquisition-json, --ch1-indicator, or --ch2-indicator"
        )
    return key


def _validate_mode_against_metadata(
    args: argparse.Namespace,
    key: CalibrationKey | None = None,
) -> None:
    """Validate that declared channel indicators are compatible with ``args.mode``.

    Resolves indicators from ``key`` when provided, or directly from
    ``--acquisition-json`` and ``--ch1-indicator`` / ``--ch2-indicator`` so
    validation runs even when no rig identifier is present.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    key : CalibrationKey, optional
        Pre-resolved rig and indicator key, if available.

    Raises
    ------
    ValueError
        If declared indicators conflict with ``args.mode`` and ``--force`` is
        not set.
    """
    if getattr(args, "force", False):
        return
    if key is not None:
        ch1_ind, ch2_ind = key.ch1_indicator, key.ch2_indicator
    elif args.acquisition_json or args.ch1_indicator or args.ch2_indicator:
        optics = parse_instrument_json(args.instrument_json) if args.instrument_json else None
        meta = (
            parse_acquisition_json(args.acquisition_json, optics=optics)
            if args.acquisition_json
            else None
        )
        g_ind = meta.green_indicator if meta else "none"
        r_ind = meta.red_indicator if meta else "none"
        ch1_ind = normalize_indicator(args.ch1_indicator or g_ind)
        ch2_ind = normalize_indicator(args.ch2_indicator or r_ind)
    else:
        return
    act_ind = ch1_ind if args.activity_channel == 1 else ch2_ind
    sec_ind = ch2_ind if args.activity_channel == 1 else ch1_ind
    if args.mode == "single-indicator":
        if act_ind == "none":
            raise ValueError(
                "mode='single-indicator' expects a declared indicator on the activity "
                "channel, but metadata resolved to 'none' (pass --force to override)"
            )
        if sec_ind != "none":
            raise ValueError(
                f"mode='single-indicator' expects no indicator on the target channel, "
                f"but metadata declares {sec_ind!r} (pass --force to override)"
            )
    elif args.mode == "soma":
        if sec_ind == "none":
            raise ValueError(
                "mode='soma' expects a declared secondary-channel indicator, "
                "but metadata resolved to 'none' (pass --force to override)"
            )


def run_unmixing_command(args: argparse.Namespace) -> int:
    """Execute ``giant calibrate-unmixing``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    int
        Exit code (0 on success, 1 if QC failed).

    Raises
    ------
    ValueError
        If registry update is requested without a rig identifier or if
        declared metadata conflicts with ``--mode``.
    """
    _validate_mode_against_metadata(args)
    key = _resolve_key(args) if (args.update_registry or args.registry) else None

    soma_p = SomaCalibrationParams(event_z_thresh=args.event_z)
    single_p = SingleIndicatorParams(event_z_thresh=args.event_z)
    meas, report = calibrate_session(
        args.moco_dir,
        args.mode,
        session_id=args.session_id,
        activity_channel=args.activity_channel,
        annotations_path=args.annotations,
        max_trials=args.max_trials,
        asset_uri=args.asset_uri,
        codeocean_asset_id=args.codeocean_asset_id,
        soma_params=soma_p,
        single_params=single_p,
    )

    print(
        f"giant calibrate-unmixing [{meas.session_id}] "
        f"({meas.method}, {meas.direction}): "
        f"alpha = {meas.estimate:.4f} +/- {meas.se:.4f} "
        f"(n_events={meas.n_events}, n_trials={meas.n_trials}, qc_pass={meas.qc_pass})"
    )
    if meas.dmd_estimates:
        parts = ", ".join(f"{k}={v:.4f}" for k, v in sorted(meas.dmd_estimates.items()))
        z_str = f", diff_z={meas.dmd_diff_z:.2f}" if meas.dmd_diff_z is not None else ""
        print(f"  per-DMD: {parts}{z_str}")
    for note in meas.qc_notes:
        print(f"  QC note: {note}")

    if args.update_registry or args.registry:
        if key is None:
            raise ValueError(
                "Updating a registry requires --instrument-json, --acquisition-json, "
                "or --instrument-id"
            )
        reg_path = Path(args.registry) if args.registry else user_registry_path()
        seed = None if args.registry else bundled_registry_path()
        legacy_sig = (
            parse_instrument_json(args.instrument_json).legacy_optical_signature
            if args.instrument_json
            else None
        )
        entry = UnmixingRegistry.atomic_update(
            reg_path,
            key,
            meas,
            seed_path=seed,
            legacy_optical_signature=legacy_sig,
        )
        report["registry_entry"] = entry.to_dict()
        print(
            f"  updated registry {reg_path} "
            f"(version={entry.calibration_version}, "
            f"alpha_2_to_1={entry.alpha_2_to_1:.4f}, alpha_1_to_2={entry.alpha_1_to_2:.4f})"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"  wrote QC report to {out_path}")

    return 0 if meas.qc_pass else 1
