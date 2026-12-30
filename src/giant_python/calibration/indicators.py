"""Indicator kinetics: the decay time constant SILo uses for each indicator.

:data:`INDICATOR_KINETICS` is the single table of indicator decay time
constants. ``giant silo`` takes SILo's activity-channel decay
(:attr:`~giant_python.models.params.SiloParams.tau_s`) from the
recording's green-channel indicator (``acquisition.json``) through
:func:`resolve_tau_s`, unless tau_s is set explicitly (``--set tau_s=...``
or ``--params``):

* iGluSnFR4f: 24 ms (SILo's default, unchanged);
* iGluSnFR4s: 153 ms.

Channel 2 indicators (RCaMP3, jRGECO1a) are listed with the 150 ms that
SILo's ``tau2_s`` uses for every recording; the table does not change
``tau2_s``. A missing or unknown green indicator gives the default 24 ms
with a warning; a structural green indicator without events (GFP, as in
the GFP control sessions) gives the default without one.

Indicator names are canonicalized as the unmixing registry does
(:func:`~giant_python.calibration.unmixing.normalize_indicator`), so
``iglusnfr4s``, ``iGluSnFR4s)`` or `` iGluSnFR 4s `` all match.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .unmixing import normalize_indicator, parse_acquisition_json

DEFAULT_TAU_S = 0.024
"""SILo's activity-channel decay (s) without indicator metadata: iGluSnFR4f's.

It equals the default of
:attr:`~giant_python.models.params.SiloParams.tau_s`."""


@dataclass(frozen=True)
class IndicatorKinetics:
    """Kinetics of one indicator.

    Attributes
    ----------
    name : str
        Canonical indicator name.
    tau_s : float
        Decay time constant (s) of a single event.
    channel : int
        1 for a green activity indicator (SILo's tau_s), 2 for a red one
        (listed for reference: SILo's tau2_s stays 0.15 s for every
        recording).
    """

    name: str
    tau_s: float
    channel: int


INDICATOR_KINETICS: dict[str, IndicatorKinetics] = {
    k.name: k
    for k in (
        IndicatorKinetics("iGluSnFR4f", 0.024, 1),
        IndicatorKinetics("iGluSnFR4s", 0.153, 1),
        IndicatorKinetics("RCaMP3", 0.15, 2),
        IndicatorKinetics("jRGECO1a", 0.15, 2),
    )
}
"""Decay time constants by canonical indicator name (the single source of truth)."""

NO_EVENT_INDICATORS = frozenset({"GFP", "EGFP"})
"""Structural green indicators: no events, so any decay fits (default, no warning)."""

RELEASED_F0_INDICATOR = "iGluSnFR4f"
"""The indicator of baselines and checkpoints without an indicator record (s8_ft, s7_ft, s6_ft)."""


def indicator_kinetics(name: str | None) -> IndicatorKinetics | None:
    """Return an indicator's kinetics, or None if the table does not list it.

    Parameters
    ----------
    name : str or None
        Indicator name in any spelling that
        :func:`~giant_python.calibration.unmixing.normalize_indicator` accepts.

    Returns
    -------
    IndicatorKinetics or None
        The table's entry for the canonical name.
    """
    return INDICATOR_KINETICS.get(normalize_indicator(name))


def _parts(name: str | None) -> list[str]:
    """Split a green indicator such as 'A/B' (several in one session) into canonical names.

    Returns
    -------
    list of str
        The canonical names, without 'none'.
    """
    norm = normalize_indicator(name)
    if norm == "none":
        return []
    return [p for p in (normalize_indicator(x) for x in norm.split("/")) if p != "none"]


def tau_for_indicator(name: str | None) -> tuple[float, str | None]:
    """Return SILo's activity-channel decay for a green indicator, and a warning if defaulted.

    Parameters
    ----------
    name : str or None
        The green-channel indicator ('A/B' for several).

    Returns
    -------
    tuple of (float, str or None)
        The decay time constant (s), and a warning when the default had to be used
        because the indicator is missing, unknown or ambiguous (None otherwise,
        also for indicators without events such as GFP).
    """
    parts = _parts(name)
    if not parts:
        return DEFAULT_TAU_S, (
            f"no green-channel indicator recorded; SILo uses the default decay "
            f"tau_s {DEFAULT_TAU_S} s (iGluSnFR4f)"
        )
    taus = set()
    unknown = []
    for p in parts:
        if p in NO_EVENT_INDICATORS:
            continue
        k = INDICATOR_KINETICS.get(p)
        if k is None or k.channel != 1:
            unknown.append(p)
        else:
            taus.add(k.tau_s)
    if unknown:
        return DEFAULT_TAU_S, (
            f"green-channel indicator {'/'.join(unknown)} has no decay in the "
            f"indicator table; SILo uses the default tau_s {DEFAULT_TAU_S} s "
            "(iGluSnFR4f; set it with --set tau_s=...)"
        )
    if len(taus) > 1:
        return DEFAULT_TAU_S, (
            f"green-channel indicators {'/'.join(parts)} have different decays; "
            f"SILo uses the default tau_s {DEFAULT_TAU_S} s (set it with --set tau_s=...)"
        )
    return (taus.pop() if taus else DEFAULT_TAU_S), None


def is_no_event_indicator(name: str | None) -> bool:
    """Return whether every part of a green indicator is structural (no events, e.g. GFP).

    Returns
    -------
    bool
        True for GFP-like indicators, False otherwise (also for none).
    """
    parts = _parts(name)
    return bool(parts) and all(p in NO_EVENT_INDICATORS for p in parts)


def find_acquisition_json(candidates: Iterable[str | Path]) -> Path | None:
    """Return the first acquisition.json in candidates (or their parent for motion_correction).

    Parameters
    ----------
    candidates : iterable of str or Path
        Folders to search, in order.

    Returns
    -------
    Path or None
        The file, or None if no candidate holds one.
    """
    for cand in candidates:
        try:
            root = Path(cand).resolve()
        except OSError:
            continue
        dirs = [root] + ([root.parent] if root.name == "motion_correction" else [])
        for d in dirs:
            f = d / "acquisition.json"
            try:
                if f.is_file():
                    return f
            except OSError:
                continue
    return None


@dataclass(frozen=True)
class TauResolution:
    """SILo's activity-channel decay as taken from a recording's metadata.

    Attributes
    ----------
    tau_s : float
        The decay time constant (s).
    indicator : str
        The canonical green-channel indicator ('none' if not recorded).
    source : Path or None
        The acquisition.json it was read from (None if none was found).
    warning : str or None
        Why the default was used, if it was.
    """

    tau_s: float
    indicator: str
    source: Path | None
    warning: str | None

    def describe(self) -> str:
        """Return a one-line account of the decay and where it came from.

        Returns
        -------
        str
            For the log.
        """
        where = f" ({self.source})" if self.source is not None else ""
        return f"indicator {self.indicator}{where}: SILo tau_s {self.tau_s:g} s"


def resolve_tau_s(candidates: Iterable[str | Path]) -> TauResolution:
    """Take SILo's activity-channel decay from the green indicator of a session's acquisition.json.

    Parameters
    ----------
    candidates : iterable of str or Path
        Folders that may hold the session's acquisition.json (or be the
        motion_correction folder beside it), in order.

    Returns
    -------
    TauResolution
        The decay, its indicator and source, and a warning when the default
        (24 ms) was used because the metadata is missing, unreadable or names
        an indicator the table does not list.
    """
    acq = find_acquisition_json(candidates)
    if acq is None:
        return TauResolution(
            DEFAULT_TAU_S,
            "none",
            None,
            f"no acquisition.json found for this recording; SILo uses the default "
            f"decay tau_s {DEFAULT_TAU_S} s (iGluSnFR4f; set it with --set tau_s=...)",
        )
    try:
        meta = parse_acquisition_json(acq)
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as err:
        # unreadable, not JSON, or JSON without the expected structure (null, [], ...)
        return TauResolution(
            DEFAULT_TAU_S,
            "none",
            acq,
            f"{acq} could not be read ({err}); SILo uses the default decay "
            f"tau_s {DEFAULT_TAU_S} s (iGluSnFR4f)",
        )
    tau, warning = tau_for_indicator(meta.green_indicator)
    return TauResolution(tau, meta.green_indicator, acq, warning)


def baseline_indicator_mismatch(baseline: str | None, recording: str | None) -> bool:
    """Return whether an F0 baseline was made for another indicator than the recording's.

    A baseline (or checkpoint) without an indicator was made by one of the first
    released checkpoints, which are all iGluSnFR4f's; a recording without a green
    indicator is taken as iGluSnFR4f, as SILo's default decay is. Recordings
    of a structural indicator (GFP) have no events, so any baseline fits them.

    Parameters
    ----------
    baseline : str or None
        The baseline's or checkpoint's indicator (None if not recorded).
    recording : str or None
        The recording's green-channel indicator (None or 'none' if not recorded;
        'A/B' for several, compared by their canonical names with events, each once).

    Returns
    -------
    bool
        True if they differ.
    """
    if is_no_event_indicator(recording):
        return False
    b = normalize_indicator(baseline)
    b = RELEASED_F0_INDICATOR if b == "none" else b
    # the recording's indicators with events, each once (GFP beside an indicator adds none)
    events = {p for p in _parts(recording) if p not in NO_EVENT_INDICATORS}
    return (events or {RELEASED_F0_INDICATOR}) != {b}
