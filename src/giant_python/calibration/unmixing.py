"""Rig-level spectral unmixing registry and AIND optical metadata parsing.

SLAP2 two-channel acquisitions share a single detection path (dichroic,
emission filters, and fixed-overvoltage SiPM detectors) across both DMD
excitation paths. A mixing matrix is therefore a property of a microscope rig,
its detection optics, its excitation wavelength(s), and the indicator pair,
independent of DMD path.

All stored mixing matrices are indexed in **physical file channel order**
``(ch1, ch2)`` matching ``instrument.json``, with unit diagonal:

.. code-block:: text

    [y_ch1]   [ 1           alpha_2_to_1 ] [f_ch1]
    [y_ch2] = [ alpha_1_to_2  1          ] [f_ch2] + static_background + noise

At analysis time, :meth:`MixingCalibration.matrix_analysis_order` permutes the
matrix by ``activity_channel`` (matching
:meth:`~giant_python.extraction.raster.trial_data.TrialLoadParams.ordered_channels`),
so rigs with flipped green/red channels (such as the Wisconsin rig with
``activity_channel=2``) are handled identically to standard Allen rigs
(``activity_channel=1``).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

REGISTRY_FORMAT = "giant-unmixing-calibration"
"""Format identifier written to unmixing registry JSON files."""

REGISTRY_VERSION = 1
"""Schema version of the unmixing registry JSON format."""

REGISTRY_ENV_VAR = "GIANT_UNMIXING_REGISTRY"
"""Environment variable overriding the default calibration registry path."""

VALID_DIRECTIONS = ("ch2_to_ch1", "ch1_to_ch2")
"""Supported bleedthrough measurement directions in physical file channel order."""

VALID_SECONDARY_ROLES = ("none", "structural", "calcium", "voltage")
"""Supported roles of the non-activity channel."""

_CANONICAL_INDICATORS = {
    "none": "none",
    "null": "none",
    "na": "none",
    "n/a": "none",
    "iglusnfr4f": "iGluSnFR4f",
    "iglusnfr4s": "iGluSnFR4s",
    "iglusnfr4": "iGluSnFR4",
    "iglusnfr3": "iGluSnFR3",
    "jrgeco1a": "jRGECO1a",
    "rcamp3": "RCaMP3",
    "vader": "VADER",
    "gfp": "GFP",
    "egfp": "EGFP",
    "asap7y": "ASAP7y",
    "mcherry": "mCherry",
    "tdtomato": "tdTomato",
    "forceb": "FORCEB",
}

_CALCIUM_INDICATORS = {"jrgeco1a", "rcamp3", "gcamp6f", "gcamp6s", "gcamp8f", "gcamp8m", "gcamp8s"}
_STRUCTURAL_INDICATORS = {"mcherry", "tdtomato", "mscarlet", "rfp", "gfp", "egfp"}
_VOLTAGE_INDICATORS = {"vader", "asap7y", "asap3", "voltron"}


def _acquire_advisory_lock(lock_file: BinaryIO, deadline: float) -> None:
    """Acquire an OS-managed advisory exclusive lock (released automatically on process exit).

    Parameters
    ----------
    lock_file : file object
        Open binary lock file handle.
    deadline : float
        Monotonic timestamp at which to raise ``TimeoutError``.

    Raises
    ------
    TimeoutError
        If the lock cannot be acquired before ``deadline``.
    """
    if os.name == "nt":
        import msvcrt

        lock_file.seek(0)
        if lock_file.seek(0, os.SEEK_END) == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        while True:
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for registry lock {lock_file.name}"
                    ) from None
                time.sleep(0.05)
    else:
        import fcntl

        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for registry lock {lock_file.name}"
                    ) from None
                time.sleep(0.05)


def _release_advisory_lock(lock_file: BinaryIO) -> None:
    """Release an OS-managed advisory lock acquired by :func:`_acquire_advisory_lock`.

    Parameters
    ----------
    lock_file : file object
        Open binary lock file handle.
    """
    if os.name == "nt":
        import msvcrt

        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format.

    Returns
    -------
    str
        UTC timestamp string ending in ``Z``.
    """
    return (
        datetime.datetime
        .now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def normalize_indicator(name: str | None) -> str:
    """Canonicalize an indicator name from AIND metadata or user input.

    Strips whitespace and stray unmatched punctuation (such as ``RCaMP3)``
    found in some metadata records) and maps empty/blank values to ``'none'``.

    Parameters
    ----------
    name : str or None
        Raw indicator name.

    Returns
    -------
    str
        Canonical indicator string, or ``'none'`` when empty/absent.
    """
    if name is None:
        return "none"
    cleaned = str(name).strip().strip("()[]{}.,; ")
    if not cleaned:
        return "none"
    key = re.sub(r"\s+", "", cleaned).lower()
    return _CANONICAL_INDICATORS.get(key, cleaned)


def infer_secondary_role(indicator: str | None) -> str:
    """Infer the functional role of a secondary-channel indicator.

    Parameters
    ----------
    indicator : str or None
        Secondary-channel indicator name.

    Returns
    -------
    str
        One of ``'none'``, ``'structural'``, ``'calcium'``, or ``'voltage'``.
    """
    norm = normalize_indicator(indicator)
    low = norm.lower()
    if low == "none":
        return "none"
    if low in _STRUCTURAL_INDICATORS:
        return "structural"
    if low in _VOLTAGE_INDICATORS:
        return "voltage"
    if low in _CALCIUM_INDICATORS or "rcamp" in low or "rgeco" in low or "gcamp" in low:
        return "calcium"
    return "calcium"


def ordered_channels(num_channels: int, activity_channel: int) -> list[int]:
    """Return zero-based physical file channel indices in analysis order.

    Matches :meth:`~giant_python.extraction.raster.trial_data.TrialLoadParams.ordered_channels`.

    Parameters
    ----------
    num_channels : int
        Total number of channels in the recording.
    activity_channel : int
        One-based physical channel of the primary activity signal.

    Returns
    -------
    list of int
        Zero-based channel indices, with the activity channel first.

    Raises
    ------
    ValueError
        If ``activity_channel`` is not a valid 1-based channel index.
    """
    if isinstance(activity_channel, bool) or not isinstance(activity_channel, (int, np.integer)):
        raise ValueError(f"activity_channel must be an integer, not {activity_channel!r}")
    a = int(activity_channel)
    if not 1 <= a <= num_channels:
        raise ValueError(
            f"activity_channel {a} is not one of the {num_channels} channels (1-based)"
        )
    return list(range(a - 1, num_channels)) + list(range(a - 1))


@dataclass(frozen=True)
class DetectorSpec:
    """Summary of one fluorescence detector from ``instrument.json``.

    Attributes
    ----------
    name : str
        Component name (e.g. ``'SiPM Green'``).
    detector_type : str
        Detector technology (e.g. ``'Silicon Photomultiplier'``).
    model : str
        Hardware model identifier (e.g. ``'C13366-5286'``).
    serial_number : str
        Hardware serial number.
    """

    name: str
    detector_type: str = ""
    model: str = ""
    serial_number: str = ""


@dataclass(frozen=True)
class FilterSpec:
    """Summary of one emission filter from ``instrument.json``.

    Attributes
    ----------
    name : str
        Component name (e.g. ``'Green Emission Filters'``).
    cut_on_nm : float or None
        Short-wavelength cut-on in nanometers.
    center_nm : float or None
        Center wavelength in nanometers.
    cut_off_nm : float or None
        Long-wavelength cut-off in nanometers.
    filter_type : str
        Filter type (e.g. ``'Band pass'``).
    notes : str
        Additional filter/dichroic description.
    """

    name: str
    cut_on_nm: float | None = None
    center_nm: float | None = None
    cut_off_nm: float | None = None
    filter_type: str = ""
    notes: str = ""


@dataclass(frozen=True)
class LaserSpec:
    """Summary of one excitation laser from ``instrument.json``.

    Attributes
    ----------
    name : str
        Component name (e.g. ``'Monaco 150'``).
    wavelength_nm : float or None
        Excitation wavelength in nanometers.
    model : str
        Laser model name.
    """

    name: str
    wavelength_nm: float | None = None
    model: str = ""


@dataclass(frozen=True)
class InstrumentOptics:
    """Detection and excitation optics parsed from AIND ``instrument.json``.

    Attributes
    ----------
    instrument_id : str
        Rig identifier (e.g. ``'SLAP2_1_VCO_1'``).
    modification_date : str
        Last modification date recorded in ``instrument.json``.
    detectors : tuple of DetectorSpec
        Fluorescence detectors (SiPMs/PMTs).
    filters : tuple of FilterSpec
        Optical emission filters.
    lasers : tuple of LaserSpec
        Excitation lasers.
    optical_signature : str
        Deterministic SHA-256 digest of the detection filters, detector models,
        and laser wavelengths.
    """

    instrument_id: str
    modification_date: str = ""
    detectors: tuple[DetectorSpec, ...] = ()
    filters: tuple[FilterSpec, ...] = ()
    lasers: tuple[LaserSpec, ...] = ()
    optical_signature: str = ""
    legacy_optical_signature: str = ""

    @property
    def excitation_nm(self) -> tuple[int, ...]:
        """Sorted unique integer laser wavelengths in nanometers."""
        vals = sorted({int(round(las.wavelength_nm)) for las in self.lasers if las.wavelength_nm})
        return tuple(vals)


@dataclass(frozen=True)
class SessionMetadata:
    """Session-level rig and indicator metadata from AIND JSON files.

    Attributes
    ----------
    instrument_id : str
        Rig identifier from ``instrument.json`` or ``acquisition.json``.
    subject_id : str
        Mouse / specimen identifier.
    green_indicator : str
        Canonical green-channel indicator name (or ``'none'``).
    red_indicator : str
        Canonical red-channel indicator name (or ``'none'``).
    acquisition_type : str
        Acquisition modality description.
    optics : InstrumentOptics or None
        Parsed optical configuration when ``instrument.json`` was supplied.
    """

    instrument_id: str = ""
    subject_id: str = ""
    green_indicator: str = "none"
    red_indicator: str = "none"
    acquisition_type: str = ""
    excitation_nm: tuple[int, ...] = ()
    optics: InstrumentOptics | None = None


def _opt_float(value: object) -> float | None:
    """Convert a JSON scalar to float, or None when absent/unparseable.

    Parameters
    ----------
    value : object
        Candidate numeric value.

    Returns
    -------
    float or None
        Finite float value, or None.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def compute_optical_signature(
    detectors: Sequence[DetectorSpec],
    filters: Sequence[FilterSpec],
    lasers: Sequence[LaserSpec] = (),
) -> str:
    """Compute a deterministic SHA-256 signature of a rig's emission path optics.

    Hashes emission filters, dichroics, and detector models so changes to the
    detection path invalidate stale calibrations. Small excitation wavelength
    variations (~1030–1035 nm) are intentionally excluded.

    Parameters
    ----------
    detectors : sequence of DetectorSpec
        Fluorescence detectors.
    filters : sequence of FilterSpec
        Emission filters and dichroics.
    lasers : sequence of LaserSpec, optional
        Ignored; retained for backwards compatibility.

    Returns
    -------
    str
        Hex digest prefixed with ``'sha256:'`` (16 hex chars).
    """
    _ = lasers
    payload = {
        "detectors": sorted(
            [
                {
                    "name": d.name.strip().lower(),
                    "model": d.model.strip(),
                    "type": d.detector_type.strip().lower(),
                }
                for d in detectors
            ],
            key=lambda x: (x["name"], x["model"]),
        ),
        "filters": sorted(
            [
                {
                    "name": f.name.strip().lower(),
                    "cut_on_nm": f.cut_on_nm,
                    "center_nm": f.center_nm,
                    "cut_off_nm": f.cut_off_nm,
                    "type": f.filter_type.strip().lower(),
                    "notes": re.sub(r"\s+", " ", f.notes.strip().lower()),
                }
                for f in filters
            ],
            key=lambda x: (x["center_nm"] or 0.0, x["name"], x["notes"]),
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]


def compute_legacy_optical_signature(
    detectors: Sequence[DetectorSpec],
    filters: Sequence[FilterSpec],
    lasers: Sequence[LaserSpec],
) -> str:
    """Compute the legacy laser-inclusive SHA-256 signature for saved registries.

    Parameters
    ----------
    detectors : sequence of DetectorSpec
        Fluorescence detectors.
    filters : sequence of FilterSpec
        Emission filters and dichroics.
    lasers : sequence of LaserSpec
        Excitation lasers.

    Returns
    -------
    str
        Legacy hex digest prefixed with ``'sha256:'`` (16 hex chars).
    """
    payload = {
        "detectors": sorted(
            [
                {
                    "name": d.name.strip().lower(),
                    "model": d.model.strip(),
                    "type": d.detector_type.strip().lower(),
                }
                for d in detectors
            ],
            key=lambda x: (x["name"], x["model"]),
        ),
        "filters": sorted(
            [
                {
                    "name": f.name.strip().lower(),
                    "cut_on_nm": f.cut_on_nm,
                    "center_nm": f.center_nm,
                    "cut_off_nm": f.cut_off_nm,
                    "type": f.filter_type.strip().lower(),
                    "notes": re.sub(r"\s+", " ", f.notes.strip().lower()),
                }
                for f in filters
            ],
            key=lambda x: (x["center_nm"] or 0.0, x["name"], x["notes"]),
        ),
        "lasers": sorted(
            [
                {
                    "wavelength_nm": las.wavelength_nm,
                    "model": las.model.strip(),
                }
                for las in lasers
            ],
            key=lambda x: (x["wavelength_nm"] or 0.0, x["model"]),
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]


def parse_instrument_json(source: str | Path | Mapping[str, Any]) -> InstrumentOptics:
    """Parse an AIND ``instrument.json`` file or mapping into :class:`InstrumentOptics`.

    Parameters
    ----------
    source : str, Path, or mapping
        Path to ``instrument.json`` or its already-decoded JSON mapping.

    Returns
    -------
    InstrumentOptics
        Parsed optical configuration and deterministic optical signature.
    """
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = dict(source)

    instrument_id = str(data.get("instrument_id") or "")
    mod_date = str(data.get("modification_date") or "")
    detectors: list[DetectorSpec] = []
    filters: list[FilterSpec] = []
    lasers: list[LaserSpec] = []

    for comp in data.get("components") or []:
        if not isinstance(comp, Mapping):
            continue
        ot = str(comp.get("object_type") or "")
        name = str(comp.get("name") or "")
        det_type = str(comp.get("detector_type") or "")
        if ot == "Detector" and (
            "sipm" in name.lower()
            or "silicon" in det_type.lower()
            or "pmt" in det_type.lower()
            or "photomultiplier" in det_type.lower()
        ):
            detectors.append(
                DetectorSpec(
                    name=name,
                    detector_type=det_type,
                    model=str(comp.get("model") or ""),
                    serial_number=str(comp.get("serial_number") or ""),
                )
            )
        elif ot in ("Filter", "Dichroic"):
            filters.append(
                FilterSpec(
                    name=name,
                    cut_on_nm=_opt_float(comp.get("cut_on_wavelength")),
                    center_nm=_opt_float(comp.get("center_wavelength")),
                    cut_off_nm=_opt_float(comp.get("cut_off_wavelength")),
                    filter_type=str(comp.get("filter_type") or ot),
                    notes=str(comp.get("notes") or ""),
                )
            )
        elif ot == "Laser":
            lasers.append(
                LaserSpec(
                    name=name,
                    wavelength_nm=_opt_float(comp.get("wavelength")),
                    model=str(comp.get("model") or ""),
                )
            )

    det_t = tuple(sorted(detectors, key=lambda d: d.name.lower()))
    flt_t = tuple(sorted(filters, key=lambda f: (f.center_nm or 0.0, f.name.lower())))
    las_t = tuple(sorted(lasers, key=lambda x: (x.wavelength_nm or 0.0, x.name.lower())))
    sig = compute_optical_signature(det_t, flt_t, las_t)
    legacy_sig = compute_legacy_optical_signature(det_t, flt_t, las_t)
    return InstrumentOptics(
        instrument_id=instrument_id,
        modification_date=mod_date,
        detectors=det_t,
        filters=flt_t,
        lasers=las_t,
        optical_signature=sig,
        legacy_optical_signature=legacy_sig,
    )


def parse_acquisition_json(
    source: str | Path | Mapping[str, Any],
    optics: InstrumentOptics | None = None,
) -> SessionMetadata:
    """Parse an AIND ``acquisition.json`` file or mapping into :class:`SessionMetadata`.

    Parameters
    ----------
    source : str, Path, or mapping
        Path to ``acquisition.json`` or its already-decoded JSON mapping.
    optics : InstrumentOptics, optional
        Parsed ``instrument.json`` for the same session.

    Returns
    -------
    SessionMetadata
        Rig identifier, subject identifier, and canonical green/red indicators.

    Raises
    ------
    ValueError
        If ``acquisition.json`` and ``optics`` specify conflicting non-empty
        ``instrument_id`` values.
    """
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = dict(source)

    green_set: set[str] = set()
    red_set: set[str] = set()
    exc_set: set[int] = set()
    for ds in data.get("data_streams") or []:
        if not isinstance(ds, Mapping):
            continue
        for cfg in ds.get("configurations") or []:
            if not isinstance(cfg, Mapping):
                continue
            for ch in cfg.get("channels") or []:
                if not isinstance(ch, Mapping):
                    continue
                ls = ch.get("light_sources") or ()
                for src_cfg in ls if isinstance(ls, Sequence) else ():
                    if isinstance(src_cfg, Mapping):
                        wl = _opt_float(src_cfg.get("wavelength"))
                        if wl:
                            exc_set.add(int(round(wl)))
                wl_ch = _opt_float(ch.get("excitation_wavelength"))
                if wl_ch:
                    exc_set.add(int(round(wl_ch)))
                meas = normalize_indicator(ch.get("intended_measurement"))
                if meas == "none":
                    continue
                cname = str(ch.get("channel_name") or "").lower()
                det = str((ch.get("detector") or {}).get("device_name") or "").lower()
                if "green" in cname or "green" in det:
                    green_set.add(meas)
                elif "red" in cname or "red" in det:
                    red_set.add(meas)

    green = "/".join(sorted(green_set)) if green_set else "none"
    red = "/".join(sorted(red_set)) if red_set else "none"
    acq_iid = str(data.get("instrument_id") or "").strip()
    opt_iid = optics.instrument_id.strip() if optics and optics.instrument_id else ""
    if acq_iid and opt_iid and acq_iid != opt_iid:
        raise ValueError(
            f"instrument_id mismatch: acquisition.json has {acq_iid!r}, "
            f"instrument.json has {opt_iid!r}"
        )
    iid = acq_iid or opt_iid
    return SessionMetadata(
        instrument_id=iid,
        subject_id=str(data.get("subject_id") or ""),
        green_indicator=green,
        red_indicator=red,
        acquisition_type=str(data.get("acquisition_type") or ""),
        excitation_nm=tuple(sorted(exc_set)),
        optics=optics,
    )


@dataclass(frozen=True)
class CalibrationKey:
    """Unique identifier of a rig-level spectral mixing calibration.

    Because both SLAP2 DMD excitation paths share the same detection path,
    DMD path is intentionally omitted from the key.

    Attributes
    ----------
    instrument_id : str
        Rig identifier (from ``instrument.json``).
    optical_signature : str
        Optical signature hash (from :func:`compute_optical_signature`).
    ch1_indicator : str
        Canonical indicator on physical file channel 1.
    ch2_indicator : str
        Canonical indicator on physical file channel 2.
    excitation_nm : tuple of int
        Sorted excitation laser wavelength(s) in nanometers.
    """

    instrument_id: str
    optical_signature: str
    ch1_indicator: str
    ch2_indicator: str
    excitation_nm: tuple[int, ...] = field(default=(), compare=False, hash=False)

    def __post_init__(self) -> None:
        """Canonicalize indicator names and excitation wavelengths."""
        object.__setattr__(self, "instrument_id", str(self.instrument_id).strip())
        object.__setattr__(self, "optical_signature", str(self.optical_signature).strip())
        object.__setattr__(self, "ch1_indicator", normalize_indicator(self.ch1_indicator))
        object.__setattr__(self, "ch2_indicator", normalize_indicator(self.ch2_indicator))
        object.__setattr__(
            self,
            "excitation_nm",
            tuple(sorted({int(round(w)) for w in self.excitation_nm})),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the key to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Plain dictionary representation.
        """
        return {
            "instrument_id": self.instrument_id,
            "optical_signature": self.optical_signature,
            "ch1_indicator": self.ch1_indicator,
            "ch2_indicator": self.ch2_indicator,
            "excitation_nm": list(self.excitation_nm),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationKey:
        """Deserialize a :class:`CalibrationKey` from a mapping.

        Parameters
        ----------
        data : mapping
            Dictionary previously written by :meth:`to_dict`.

        Returns
        -------
        CalibrationKey
            Reconstructed key.
        """
        return cls(
            instrument_id=str(data.get("instrument_id") or ""),
            optical_signature=str(data.get("optical_signature") or ""),
            ch1_indicator=str(data.get("ch1_indicator") or "none"),
            ch2_indicator=str(data.get("ch2_indicator") or "none"),
            excitation_nm=tuple(int(x) for x in (data.get("excitation_nm") or ())),
        )


@dataclass(frozen=True)
class SessionMeasurement:
    """One session's bleedthrough calibration measurement and QC summary.

    Attributes
    ----------
    session_id : str
        Session identifier (e.g. ``'780125_2025-03-14_09-30-06'``).
    direction : {'ch2_to_ch1', 'ch1_to_ch2'}
        Bleedthrough direction in physical file channel order.
    method : str
        Estimator name (e.g. ``'soma_decay_tail'`` or
        ``'single_indicator_decay'``).
    estimate : float
        Estimated bleedthrough slope (count-space ratio, target / source).
    se : float
        Bootstrap / analytical standard error of ``estimate`` (> 0).
    n_events : int
        Number of active events contributing to the estimate.
    n_trials : int
        Number of trials contributing to the estimate.
    dmd_estimates : dict
        Per-DMD path estimates (e.g. ``{'DMD1': 0.041, 'DMD2': 0.043}``) for
        shared-detection-path consistency QC.
    dmd_diff_z : float or None
        Z-score of the difference between DMD1 and DMD2 estimates, when both
        paths contributed.
    gain_ratio : float or None
        Optional ratio of channel-1 to channel-2 ``REGSTATS`` pulse gain
        ``g2``, recorded as a hardware-stability check.
    qc_pass : bool
        Whether the measurement passed calibration QC gates.
    qc_notes : tuple of str
        Human-readable QC warnings or failure reasons.
    asset_uri : str
        Source data URI (preferably an ``s3://aind-open-data/...`` URI).
    codeocean_asset_id : str
        Optional Code Ocean data asset UUID when the session is hosted on
        Code Ocean.
    measured_at : str
        UTC ISO-8601 timestamp of the measurement.
    """

    session_id: str
    direction: str
    method: str
    estimate: float
    se: float
    n_events: int
    n_trials: int
    dmd_estimates: dict[str, float] = field(default_factory=dict)
    dmd_diff_z: float | None = None
    gain_ratio: float | None = None
    qc_pass: bool = True
    qc_notes: tuple[str, ...] = ()
    asset_uri: str = ""
    codeocean_asset_id: str = ""
    measured_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        """Validate direction and numerical fields.

        Raises
        ------
        ValueError
            If ``direction`` is invalid, ``estimate`` is non-finite, or ``se``
            is negative/non-finite.
        """
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {VALID_DIRECTIONS}, not {self.direction!r}")
        if not math.isfinite(self.estimate):
            raise ValueError(f"estimate must be finite, not {self.estimate!r}")
        if not (math.isfinite(self.se) and self.se >= 0.0):
            raise ValueError(f"se must be finite and >= 0, not {self.se!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the measurement to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Plain dictionary representation.
        """
        out = asdict(self)
        out["qc_notes"] = list(self.qc_notes)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionMeasurement:
        """Deserialize a :class:`SessionMeasurement` from a mapping.

        Parameters
        ----------
        data : mapping
            Dictionary previously written by :meth:`to_dict`.

        Returns
        -------
        SessionMeasurement
            Reconstructed measurement record.
        """
        return cls(
            session_id=str(data["session_id"]),
            direction=str(data["direction"]),
            method=str(data["method"]),
            estimate=float(data["estimate"]),
            se=float(data["se"]),
            n_events=int(data.get("n_events", 0)),
            n_trials=int(data.get("n_trials", 0)),
            dmd_estimates={str(k): float(v) for k, v in (data.get("dmd_estimates") or {}).items()},
            dmd_diff_z=_opt_float(data.get("dmd_diff_z")),
            gain_ratio=_opt_float(data.get("gain_ratio")),
            qc_pass=bool(data.get("qc_pass", True)),
            qc_notes=tuple(str(x) for x in (data.get("qc_notes") or ())),
            asset_uri=str(data.get("asset_uri") or ""),
            codeocean_asset_id=str(data.get("codeocean_asset_id") or ""),
            measured_at=str(data.get("measured_at") or ""),
        )


def pool_measurements(
    measurements: Sequence[SessionMeasurement],
) -> tuple[float, float]:
    """Pool session estimates via DerSimonian-Laird random-effects weighting.

    Falls back to inverse-variance fixed-effects pooling when only one
    measurement is present or between-session variance ``tau^2 <= 0``.

    Parameters
    ----------
    measurements : sequence of SessionMeasurement
        Qualifying (``qc_pass=True``) measurements for one bleedthrough
        direction.

    Returns
    -------
    estimate : float
        Pooled bleedthrough ratio (0.0 when ``measurements`` is empty).
    se : float
        Standard error of the pooled estimate (NaN when empty).
    """
    valid = [m for m in measurements if m.qc_pass and math.isfinite(m.estimate)]
    if not valid:
        return 0.0, math.nan
    if len(valid) == 1:
        return float(valid[0].estimate), float(valid[0].se)

    y = np.array([m.estimate for m in valid], dtype=np.float64)
    v = np.array([max(m.se, 1e-6) ** 2 for m in valid], dtype=np.float64)
    w = 1.0 / v
    w_sum = float(np.sum(w))
    mu_fe = float(np.sum(w * y) / w_sum)
    q = float(np.sum(w * (y - mu_fe) ** 2))
    df = len(valid) - 1
    c = w_sum - float(np.sum(w * w)) / w_sum
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    w_re_sum = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * y) / w_re_sum)
    se_re = math.sqrt(1.0 / w_re_sum)
    return mu_re, se_re


@dataclass
class MixingCalibration:
    """Pooled rig-level 2x2 mixing calibration with full session provenance.

    Attributes
    ----------
    key : CalibrationKey
        Rig, optics, and indicator-pair key.
    alpha_2_to_1 : float
        Physical Ch2 -> Ch1 bleedthrough ratio (counts of Ch1 per count of Ch2).
    alpha_2_to_1_se : float
        Standard error of ``alpha_2_to_1`` (NaN if unmeasured).
    alpha_1_to_2 : float
        Physical Ch1 -> Ch2 bleedthrough ratio (counts of Ch2 per count of Ch1).
    alpha_1_to_2_se : float
        Standard error of ``alpha_1_to_2`` (NaN if unmeasured).
    calibration_version : int
        Monotonic version bumped on every update.
    updated_at : str
        UTC ISO-8601 timestamp of the last update.
    provenance : list of SessionMeasurement
        Contributing session measurements.
    """

    key: CalibrationKey
    alpha_2_to_1: float = 0.0
    alpha_2_to_1_se: float = math.nan
    alpha_1_to_2: float = 0.0
    alpha_1_to_2_se: float = math.nan
    calibration_version: int = 1
    updated_at: str = field(default_factory=_utc_now_iso)
    provenance: list[SessionMeasurement] = field(default_factory=list)

    def matrix_file_order(self) -> np.ndarray:
        """Return the 2x2 mixing matrix in physical file channel order ``(ch1, ch2)``.

        Returns
        -------
        np.ndarray
            Float64 array of shape ``(2, 2)`` with unit diagonal.
        """
        return np.array(
            [
                [1.0, float(self.alpha_2_to_1)],
                [float(self.alpha_1_to_2), 1.0],
            ],
            dtype=np.float64,
        )

    def matrix_analysis_order(self, activity_channel: int = 1) -> np.ndarray:
        """Return the 2x2 mixing matrix permuted into analysis order ``[activity, secondary]``.

        Parameters
        ----------
        activity_channel : int
            One-based physical channel of the primary activity signal (1 for
            standard Allen rigs, 2 for flipped rigs such as Wisconsin).

        Returns
        -------
        np.ndarray
            Float64 array of shape ``(2, 2)`` in ``[activity, secondary]`` order.
        """
        order = ordered_channels(2, activity_channel)
        m = self.matrix_file_order()
        return m[np.ix_(order, order)]

    def effective_matrix(
        self,
        activity_channel: int = 1,
        secondary_role: str | None = None,
    ) -> np.ndarray:
        """Return the analysis-order mixing matrix adjusted for the secondary channel's role.

        When the secondary channel has no dynamic fluorophore (``'none'`` or
        ``'structural'``), the ``secondary -> activity`` off-diagonal entry is
        zeroed so secondary-channel shot noise and static artifacts are never
        subtracted from the activity channel.

        Parameters
        ----------
        activity_channel : int
            One-based physical channel of the primary activity signal.
        secondary_role : str, optional
            One of ``'none'``, ``'structural'``, ``'calcium'``, ``'voltage'``.
            When omitted, inferred from the secondary channel's indicator in
            :attr:`key`.

        Returns
        -------
        np.ndarray
            Float64 array of shape ``(2, 2)`` in ``[activity, secondary]`` order.

        Raises
        ------
        ValueError
            If ``secondary_role`` is not one of :data:`VALID_SECONDARY_ROLES`.
        """
        order = ordered_channels(2, activity_channel)
        if secondary_role is None:
            indicators = (self.key.ch1_indicator, self.key.ch2_indicator)
            role = infer_secondary_role(indicators[order[1]])
        else:
            role = str(secondary_role).lower()
            if role not in VALID_SECONDARY_ROLES:
                raise ValueError(
                    f"secondary_role must be one of {VALID_SECONDARY_ROLES}, not {role!r}"
                )
        m = self.matrix_analysis_order(activity_channel).copy()
        if role in ("none", "structural"):
            m[0, 1] = 0.0
        return m

    def recompute_from_provenance(self) -> None:
        """Re-pool ``alpha_2_to_1`` and ``alpha_1_to_2`` from :attr:`provenance`.

        Directions with no qualifying (``qc_pass=True``) measurements are reset
        to ``(0.0, nan)``.
        """
        m21 = [m for m in self.provenance if m.direction == "ch2_to_ch1" and m.qc_pass]
        m12 = [m for m in self.provenance if m.direction == "ch1_to_ch2" and m.qc_pass]
        self.alpha_2_to_1, self.alpha_2_to_1_se = pool_measurements(m21)
        self.alpha_1_to_2, self.alpha_1_to_2_se = pool_measurements(m12)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this calibration entry to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Plain dictionary representation.
        """
        return {
            "key": self.key.to_dict(),
            "alpha_2_to_1": self.alpha_2_to_1,
            "alpha_2_to_1_se": None if math.isnan(self.alpha_2_to_1_se) else self.alpha_2_to_1_se,
            "alpha_1_to_2": self.alpha_1_to_2,
            "alpha_1_to_2_se": None if math.isnan(self.alpha_1_to_2_se) else self.alpha_1_to_2_se,
            "calibration_version": self.calibration_version,
            "updated_at": self.updated_at,
            "provenance": [m.to_dict() for m in self.provenance],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MixingCalibration:
        """Deserialize a :class:`MixingCalibration` from a mapping.

        Parameters
        ----------
        data : mapping
            Dictionary previously written by :meth:`to_dict`.

        Returns
        -------
        MixingCalibration
            Reconstructed calibration entry.
        """
        se21 = _opt_float(data.get("alpha_2_to_1_se"))
        se12 = _opt_float(data.get("alpha_1_to_2_se"))
        return cls(
            key=CalibrationKey.from_dict(data["key"]),
            alpha_2_to_1=float(data.get("alpha_2_to_1", 0.0)),
            alpha_2_to_1_se=math.nan if se21 is None else se21,
            alpha_1_to_2=float(data.get("alpha_1_to_2", 0.0)),
            alpha_1_to_2_se=math.nan if se12 is None else se12,
            calibration_version=int(data.get("calibration_version", 1)),
            updated_at=str(data.get("updated_at") or ""),
            provenance=[SessionMeasurement.from_dict(m) for m in (data.get("provenance") or [])],
        )


def bundled_registry_path() -> Path:
    """Return the path of the package-bundled unmixing calibration registry.

    Returns
    -------
    Path
        Path to ``giant_python/assets/unmixing_registry.json``.
    """
    return Path(__file__).resolve().parent.parent / "assets" / "unmixing_registry.json"


def user_registry_path() -> Path:
    """Return the writable per-user unmixing calibration registry path.

    Reads :data:`REGISTRY_ENV_VAR` if set, otherwise returns
    ``~/.config/giant_python/unmixing_registry.json``.

    Returns
    -------
    Path
        Writable user registry file path.
    """
    env = os.environ.get(REGISTRY_ENV_VAR)
    if env:
        return Path(env)
    return Path.home() / ".config" / "giant_python" / "unmixing_registry.json"


def default_registry_path() -> Path:
    """Return the active read path of the unmixing calibration registry.

    Checks :data:`REGISTRY_ENV_VAR` first, then the per-user registry if it
    exists, and falls back to the bundled package registry.

    Returns
    -------
    Path
        Registry file path to read from.
    """
    env = os.environ.get(REGISTRY_ENV_VAR)
    if env:
        return Path(env)
    user_path = user_registry_path()
    if user_path.exists():
        return user_path
    return bundled_registry_path()


def load_default_registry(path: str | Path | None = None) -> UnmixingRegistry:
    """Load the active unmixing calibration registry.

    Checks ``path`` if given, otherwise :func:`default_registry_path`
    (respecting :data:`REGISTRY_ENV_VAR`, per-user registry, and bundled
    package registry in that order).

    Parameters
    ----------
    path : str or Path, optional
        Explicit registry JSON file path.

    Returns
    -------
    UnmixingRegistry
        Loaded registry.
    """
    target = Path(path) if path is not None else default_registry_path()
    return UnmixingRegistry.load(target)


class UnmixingRegistry:
    """Reusable, updateable JSON store of rig-level spectral mixing matrices.

    Parameters
    ----------
    entries : iterable of MixingCalibration, optional
        Initial calibration entries.
    """

    def __init__(self, entries: Iterable[MixingCalibration] = ()) -> None:
        """Initialize the registry, merging provenance if loaded keys collide."""
        self._entries: dict[CalibrationKey, MixingCalibration] = {}
        for entry in entries:
            existing = self._entries.get(entry.key)
            if existing is None:
                self._entries[entry.key] = entry
                continue
            if not existing.provenance and not entry.provenance:
                self._entries[entry.key] = entry
                continue
            merged_prov = list(existing.provenance)
            for meas in entry.provenance:
                merged_prov = [
                    m
                    for m in merged_prov
                    if not (
                        m.session_id == meas.session_id
                        and m.direction == meas.direction
                        and m.method == meas.method
                    )
                ]
                merged_prov.append(meas)
            merged = MixingCalibration(
                key=existing.key,
                calibration_version=max(existing.calibration_version, entry.calibration_version),
                updated_at=max(existing.updated_at, entry.updated_at),
                provenance=merged_prov,
            )
            merged.recompute_from_provenance()
            # Preserve stored coefficients for any direction without provenance
            if not any(m.direction == "ch2_to_ch1" for m in merged_prov):
                has_in = entry.alpha_2_to_1 != 0.0 or (
                    entry.alpha_2_to_1_se is not None and math.isfinite(entry.alpha_2_to_1_se)
                )
                src = entry if has_in else existing
                merged.alpha_2_to_1 = src.alpha_2_to_1
                merged.alpha_2_to_1_se = src.alpha_2_to_1_se
            if not any(m.direction == "ch1_to_ch2" for m in merged_prov):
                has_in = entry.alpha_1_to_2 != 0.0 or (
                    entry.alpha_1_to_2_se is not None and math.isfinite(entry.alpha_1_to_2_se)
                )
                src = entry if has_in else existing
                merged.alpha_1_to_2 = src.alpha_1_to_2
                merged.alpha_1_to_2_se = src.alpha_1_to_2_se
            self._entries[entry.key] = merged

    @property
    def entries(self) -> list[MixingCalibration]:
        """All calibration entries in deterministic key order."""
        return [self._entries[k] for k in sorted(self._entries, key=lambda x: str(x.to_dict()))]

    def __len__(self) -> int:
        """Return the number of entries in the registry.

        Returns
        -------
        int
            Entry count.
        """
        return len(self._entries)

    def lookup(self, key: CalibrationKey) -> MixingCalibration | None:
        """Return the exact calibration matching ``key``, or None.

        Parameters
        ----------
        key : CalibrationKey
            Exact rig + optics + indicator key.

        Returns
        -------
        MixingCalibration or None
            Matching entry, or None if not present.
        """
        return self._entries.get(key)

    def lookup_by_rig(
        self,
        instrument_id: str,
        ch1_indicator: str,
        ch2_indicator: str,
        optical_signature: str | None = None,
        excitation_nm: Sequence[int] | None = None,
        legacy_optical_signature: str | None = None,
    ) -> MixingCalibration | None:
        """Find a calibration for a rig and indicator pair.

        When ``optical_signature`` is given, matches it (or
        ``legacy_optical_signature`` for pre-migration registries) so emission
        optics changes never reuse stale matrices. When omitted, returns the
        matching entry only if it is unambiguous for that rig and indicator
        pair.

        Parameters
        ----------
        instrument_id : str
            Rig identifier.
        ch1_indicator, ch2_indicator : str
            Physical channel 1 and 2 indicator names.
        optical_signature : str, optional
            Emission-path optical signature hash from ``instrument.json``.
        excitation_nm : sequence of int, optional
            Ignored; retained for backwards compatibility.
        legacy_optical_signature : str, optional
            Optional legacy laser-inclusive optical signature fallback.

        Returns
        -------
        MixingCalibration or None
            Matching entry, or None if no entry matches.

        Raises
        ------
        ValueError
            If multiple entries match the given filters for that rig and
            indicator pair.
        """
        c1 = normalize_indicator(ch1_indicator)
        c2 = normalize_indicator(ch2_indicator)
        _ = excitation_nm
        base = [
            e
            for e in self._entries.values()
            if e.key.instrument_id == instrument_id
            and e.key.ch1_indicator == c1
            and e.key.ch2_indicator == c2
        ]
        if optical_signature is not None:
            matches = [e for e in base if e.key.optical_signature == optical_signature]
            if not matches and legacy_optical_signature:
                matches = [e for e in base if e.key.optical_signature == legacy_optical_signature]
        else:
            matches = base
        if not matches:
            return None
        if len(matches) > 1:
            raise ValueError(
                f"Multiple calibrations exist for {instrument_id} ({c1}, {c2}); "
                "specify optical_signature"
            )
        return matches[0]

    def migrate_optical_signature(
        self,
        instrument_id: str,
        old_signatures: Iterable[str],
        new_signature: str,
    ) -> int:
        """Re-key legacy optical signature entries for a rig onto ``new_signature``.

        Merges provenance when multiple legacy wavelength-specific entries
        collapse onto the same emission-only signature.

        Parameters
        ----------
        instrument_id : str
            Rig identifier whose entries should be migrated.
        old_signatures : iterable of str
            Legacy signature hashes verified to share the same emission optics.
        new_signature : str
            Target emission-only optical signature hash.

        Returns
        -------
        int
            Number of entries re-keyed.
        """
        old_set = {str(s).strip() for s in old_signatures if str(s).strip()}
        if not old_set:
            return 0
        new_sig = str(new_signature).strip()
        rekeyed = 0
        updated: list[MixingCalibration] = []
        for e in self._entries.values():
            if e.key.instrument_id == instrument_id and e.key.optical_signature in old_set:
                new_key = CalibrationKey(
                    instrument_id=e.key.instrument_id,
                    optical_signature=new_sig,
                    ch1_indicator=e.key.ch1_indicator,
                    ch2_indicator=e.key.ch2_indicator,
                    excitation_nm=e.key.excitation_nm,
                )
                updated.append(
                    MixingCalibration(
                        key=new_key,
                        alpha_2_to_1=e.alpha_2_to_1,
                        alpha_2_to_1_se=e.alpha_2_to_1_se,
                        alpha_1_to_2=e.alpha_1_to_2,
                        alpha_1_to_2_se=e.alpha_1_to_2_se,
                        calibration_version=e.calibration_version,
                        updated_at=e.updated_at,
                        provenance=list(e.provenance),
                    )
                )
                rekeyed += 1
            else:
                updated.append(e)
        if rekeyed:
            self._entries = UnmixingRegistry(updated)._entries
        return rekeyed

    def update(
        self,
        key: CalibrationKey,
        measurement: SessionMeasurement,
    ) -> MixingCalibration:
        """Add or replace a session measurement and re-pool the rig calibration.

        If a prior measurement with the same ``(session_id, direction, method)``
        exists in the entry's provenance, it is replaced rather than duplicated.

        Parameters
        ----------
        key : CalibrationKey
            Rig + optics + indicator key.
        measurement : SessionMeasurement
            New session calibration measurement.

        Returns
        -------
        MixingCalibration
            Updated calibration entry.
        """
        existing = self._entries.get(key)
        if existing is None:
            entry = MixingCalibration(key=key, calibration_version=1, provenance=[measurement])
        else:
            kept = [
                m
                for m in existing.provenance
                if (m.session_id, m.direction, m.method)
                != (measurement.session_id, measurement.direction, measurement.method)
            ]
            kept.append(measurement)
            entry = MixingCalibration(
                key=key,
                alpha_2_to_1=existing.alpha_2_to_1,
                alpha_2_to_1_se=existing.alpha_2_to_1_se,
                alpha_1_to_2=existing.alpha_1_to_2,
                alpha_1_to_2_se=existing.alpha_1_to_2_se,
                calibration_version=existing.calibration_version + 1,
                updated_at=_utc_now_iso(),
                provenance=kept,
            )
        entry.recompute_from_provenance()
        entry.updated_at = _utc_now_iso()
        self._entries[key] = entry
        return entry

    def asset_index(self) -> list[dict[str, Any]]:
        """Return a deduplicated index of all calibration assets referenced in the registry.

        Returns
        -------
        list of dict
            One entry per ``(session_id, instrument_id)`` with open-data URI,
            Code Ocean asset ID, directions measured, and QC status.
        """
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for entry in self.entries:
            iid = entry.key.instrument_id
            for m in entry.provenance:
                k = (m.session_id, iid)
                rec = by_key.get(k)
                if rec is None:
                    rec = {
                        "session_id": m.session_id,
                        "instrument_id": iid,
                        "asset_uri": m.asset_uri,
                        "codeocean_asset_id": m.codeocean_asset_id,
                        "directions": [],
                        "qc_pass": m.qc_pass,
                    }
                    by_key[k] = rec
                else:
                    if not rec["asset_uri"] and m.asset_uri:
                        rec["asset_uri"] = m.asset_uri
                    if not rec["codeocean_asset_id"] and m.codeocean_asset_id:
                        rec["codeocean_asset_id"] = m.codeocean_asset_id
                    rec["qc_pass"] = rec["qc_pass"] or m.qc_pass
                if m.direction not in rec["directions"]:
                    rec["directions"].append(m.direction)
        return [by_key[k] for k in sorted(by_key)]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the registry to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Registry document with format header, asset index, and entries.
        """
        return {
            "format": REGISTRY_FORMAT,
            "format_version": REGISTRY_VERSION,
            "assets": self.asset_index(),
            "entries": [e.to_dict() for e in self.entries],
        }

    def save(self, path: str | Path) -> Path:
        """Write the registry to ``path`` atomically via a unique temporary file.

        Parameters
        ----------
        path : str or Path
            Destination JSON file path.

        Returns
        -------
        Path
            Written file path.
        """
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, sort_keys=False)
                f.write("\n")
            os.replace(tmp_name, dst)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return dst

    @classmethod
    def atomic_update(
        cls,
        path: str | Path,
        key: CalibrationKey,
        measurement: SessionMeasurement,
        *,
        seed_path: str | Path | None = None,
        legacy_optical_signature: str | None = None,
        lock_timeout_s: float = 30.0,
    ) -> MixingCalibration:
        """Serialize a load-update-save transaction across concurrent writers.

        Acquires an exclusive lock file beside ``path`` before reading,
        updating, and atomically replacing the registry so concurrent
        calibration jobs cannot lose updates.

        Parameters
        ----------
        path : str or Path
            Destination registry JSON path.
        key : CalibrationKey
            Rig + optics + indicator key to update.
        measurement : SessionMeasurement
            New session calibration measurement.
        seed_path : str or Path, optional
            Optional seed registry (e.g., bundled defaults) loaded when
            ``path`` does not yet exist.
        legacy_optical_signature : str, optional
            Optional legacy laser-inclusive optical signature to migrate onto
            ``key.optical_signature`` inside the lock before updating.
        lock_timeout_s : float
            Maximum seconds to wait for the lock file (default 30.0).

        Returns
        -------
        MixingCalibration
            The updated calibration entry.

        Raises
        ------
        TimeoutError
            If the lock cannot be acquired within ``lock_timeout_s``.
        """  # noqa: DOC502
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        lock_path = dst.with_name(f".{dst.name}.lock")
        deadline = time.monotonic() + float(lock_timeout_s)
        with open(lock_path, "a+b") as lock_f:
            _acquire_advisory_lock(lock_f, deadline)
            try:
                if dst.exists():
                    reg = cls.load(dst)
                elif seed_path is not None and Path(seed_path).exists():
                    reg = cls.load(seed_path)
                else:
                    reg = cls()
                if legacy_optical_signature and legacy_optical_signature != key.optical_signature:
                    reg.migrate_optical_signature(
                        key.instrument_id,
                        (legacy_optical_signature,),
                        key.optical_signature,
                    )
                entry = reg.update(key, measurement)
                reg.save(dst)
                return entry
            finally:
                _release_advisory_lock(lock_f)

    @classmethod
    def load(cls, path: str | Path) -> UnmixingRegistry:
        """Load a registry from ``path`` (returning an empty registry if missing).

        Parameters
        ----------
        path : str or Path
            Registry JSON file path.

        Returns
        -------
        UnmixingRegistry
            Loaded registry.

        Raises
        ------
        ValueError
            If the file format header is unrecognized.
        """
        src = Path(path)
        if not src.exists():
            return cls()
        with open(src, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != REGISTRY_FORMAT:
            raise ValueError(
                f"Expected format {REGISTRY_FORMAT!r} in {src}, got {data.get('format')!r}"
            )
        entries = [MixingCalibration.from_dict(e) for e in (data.get("entries") or [])]
        return cls(entries)


def resolve_session_unmixing(
    session_dir: str | Path,
    *,
    activity_channel: int = 1,
    secondary_role: str | None = None,
    registry_path: str | Path | None = None,
    instrument_json: str | Path | None = None,
    acquisition_json: str | Path | None = None,
    instrument_id: str | None = None,
    ch1_indicator: str | None = None,
    ch2_indicator: str | None = None,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Resolve an analysis-order 2x2 ``unmixing_matrix`` for a SLAP2 session.

    Discovers ``instrument.json`` and ``acquisition.json`` under
    ``session_dir`` (or its parent when ``session_dir`` is a
    ``motion_correction`` subdirectory), queries the unmixing registry (falling
    back to the bundled registry), and returns the effective mixing matrix in
    analysis order ``[activity, secondary]`` ready for
    :class:`~giant_python.models.params.SiloParams`.

    Parameters
    ----------
    session_dir : str or Path
        Session root or ``motion_correction`` directory.
    activity_channel : int
        1-based physical channel holding the primary activity indicator
        (default 1; pass 2 for channel-flipped rigs).
    secondary_role : str, optional
        Override for the secondary channel role (``'none'``, ``'structural'``,
        ``'calcium'``, ``'voltage'``); inferred from the secondary indicator
        when omitted.
    registry_path : str or Path, optional
        Explicit registry JSON path; defaults to :func:`load_default_registry`.
    instrument_json, acquisition_json : str or Path, optional
        Explicit AIND metadata JSON paths.
    instrument_id : str, optional
        Explicit rig identifier override.
    ch1_indicator, ch2_indicator : str, optional
        Explicit physical channel 1 and 2 indicator overrides.

    Returns
    -------
    tuple of ((float, float), (float, float)) or None
        2x2 mixing matrix in analysis order, or ``None`` if no matching
        non-identity calibration exists in the registry.
    """
    root = Path(session_dir).resolve()
    search_dirs = [root] + (
        [root.parent] if root.name == "motion_correction" and root.parent != root else []
    )

    def _locate(explicit: str | Path | None, name: str) -> Path | None:
        """Locate ``explicit`` or the first ``name`` file in ``search_dirs``.

        Returns
        -------
        Path or None
            Located metadata file path, or ``None`` if absent.
        """
        if explicit is not None:
            return Path(explicit)
        for d in search_dirs:
            cand = d / name
            if cand.is_file():
                return cand
        return None

    inst_p = _locate(instrument_json, "instrument.json")
    acq_p = _locate(acquisition_json, "acquisition.json")
    optics = parse_instrument_json(inst_p) if inst_p is not None else None
    meta = parse_acquisition_json(acq_p, optics=optics) if acq_p is not None else None

    iid = (
        instrument_id
        or (meta.instrument_id if meta else "")
        or (optics.instrument_id if optics else "")
    )
    if not iid:
        return None

    c1 = normalize_indicator(ch1_indicator or (meta.green_indicator if meta else "none"))
    c2 = normalize_indicator(ch2_indicator or (meta.red_indicator if meta else "none"))
    if c1 == "none" and c2 == "none":
        return None

    reg = (
        UnmixingRegistry.load(registry_path)
        if registry_path is not None
        else load_default_registry()
    )
    sig = optics.optical_signature if optics is not None else None
    leg_sig = optics.legacy_optical_signature if optics is not None else None
    entry = reg.lookup_by_rig(
        iid,
        c1,
        c2,
        optical_signature=sig,
        legacy_optical_signature=leg_sig,
    )
    if entry is None:
        return None

    mat = entry.effective_matrix(activity_channel=activity_channel, secondary_role=secondary_role)
    if abs(float(mat[0, 1])) == 0.0 and abs(float(mat[1, 0])) == 0.0:
        return None
    return (
        (float(mat[0, 0]), float(mat[0, 1])),
        (float(mat[1, 0]), float(mat[1, 1])),
    )
