"""Unit and synthetic end-to-end tests for Phase 1 unmixing calibration."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.calibration import (
    CalibrationKey,
    MixingCalibration,
    SessionMeasurement,
    SingleIndicatorParams,
    SomaCalibrationParams,
    UnmixingRegistry,
    bundled_registry_path,
    estimate_single_indicator_bleedthrough,
    estimate_soma_bleedthrough,
    infer_secondary_role,
    load_default_registry,
    normalize_indicator,
    parse_acquisition_json,
    parse_instrument_json,
)
from giant_python.cli import main
from giant_python.models.params import SiloParams


def _sample_instrument_dict(cut_on_red: float = 585.0) -> dict:
    """Return a minimal AIND v2 SLAP2 instrument.json dictionary.

    Returns
    -------
    dict
        Sample instrument metadata dictionary.
    """
    return {
        "instrument_id": "SLAP2_1_VCO_1",
        "modification_date": "2025-03-14",
        "components": [
            {
                "object_type": "Detector",
                "name": "SiPM Green",
                "detector_type": "Silicon Photomultiplier",
                "model": "C13366-5286",
                "serial_number": "16D-001",
            },
            {
                "object_type": "Detector",
                "name": "SiPM Red",
                "detector_type": "Silicon Photomultiplier",
                "model": "C13366-1960",
                "serial_number": "22C-002",
            },
            {
                "object_type": "Filter",
                "name": "Green Emission Filters",
                "cut_on_wavelength": 500,
                "center_wavelength": 540,
                "cut_off_wavelength": 580,
                "filter_type": "Band pass",
                "notes": "Includes 585 dichroic mirror and 540/80 filter",
            },
            {
                "object_type": "Filter",
                "name": "Red Emission Filters",
                "cut_on_wavelength": cut_on_red,
                "center_wavelength": 655,
                "cut_off_wavelength": 725,
                "filter_type": "Band pass",
                "notes": "Includes 585 dichroic mirror and 650/150 filter",
            },
            {
                "object_type": "Laser",
                "name": "Monaco 150",
                "model": "Monaco 150",
                "wavelength": 1035,
            },
        ],
    }


def _sample_acquisition_dict(green: str = "iGluSnFR4f", red: str | None = "RCaMP3)") -> dict:
    """Return a minimal AIND v2 SLAP2 acquisition.json dictionary.

    Returns
    -------
    dict
        Sample acquisition metadata dictionary.
    """
    return {
        "instrument_id": "SLAP2_1_VCO_1",
        "subject_id": "803121",
        "acquisition_type": "multi-roi raster",
        "data_streams": [
            {
                "configurations": [
                    {
                        "channels": [
                            {
                                "channel_name": "Path 1 Green channel",
                                "detector": {"device_name": "SiPM Green"},
                                "intended_measurement": green,
                            },
                            {
                                "channel_name": "Path 1 Red channel",
                                "detector": {"device_name": "SiPM Red"},
                                "intended_measurement": red,
                            },
                        ]
                    }
                ]
            }
        ],
    }


def test_instrument_and_acquisition_parsing() -> None:
    """Optical signature changes when filter passbands change, and indicators normalize."""
    opt1 = parse_instrument_json(_sample_instrument_dict(cut_on_red=585.0))
    opt2 = parse_instrument_json(_sample_instrument_dict(cut_on_red=600.0))
    assert opt1.instrument_id == "SLAP2_1_VCO_1"
    assert len(opt1.detectors) == 2
    assert len(opt1.filters) == 2
    assert opt1.excitation_nm == (1035,)
    assert opt1.optical_signature.startswith("sha256:")
    assert opt1.optical_signature != opt2.optical_signature

    meta = parse_acquisition_json(_sample_acquisition_dict("iGluSnFR4f", "RCaMP3)"), optics=opt1)
    assert meta.green_indicator == "iGluSnFR4f"
    assert meta.red_indicator == "RCaMP3"
    assert normalize_indicator(None) == "none"
    assert normalize_indicator("  jRGECO1a) ") == "jRGECO1a"
    assert infer_secondary_role("none") == "none"
    assert infer_secondary_role("mCherry") == "structural"
    assert infer_secondary_role("RCaMP3") == "calcium"


def test_channel_permutation_and_secondary_roles() -> None:
    """Flipped rigs (activity_channel=2) permute M cleanly, and role='none' zeroes sec->act."""
    key = CalibrationKey("WISC2", "sha256:abc", "none", "iGluSnFR4f", (1035,))
    cal = MixingCalibration(key=key, alpha_2_to_1=0.07, alpha_1_to_2=0.03)

    m_file = cal.matrix_file_order()
    np.testing.assert_allclose(m_file, [[1.0, 0.07], [0.03, 1.0]])

    # Flipped rig: activity_channel=2 -> analysis order [ch2, ch1]
    m_wisc = cal.matrix_analysis_order(activity_channel=2)
    np.testing.assert_allclose(m_wisc, [[1.0, 0.03], [0.07, 1.0]])

    # Secondary indicator is 'none' on ch1 -> sec->act (m[0, 1]) is zeroed
    m_eff = cal.effective_matrix(activity_channel=2)
    np.testing.assert_allclose(m_eff, [[1.0, 0.0], [0.07, 1.0]])

    # Explicit calcium role keeps both off-diagonals
    m_ca = cal.effective_matrix(activity_channel=2, secondary_role="calcium")
    np.testing.assert_allclose(m_ca, [[1.0, 0.03], [0.07, 1.0]])


def test_registry_pooling_update_and_persistence(tmp_path: Path) -> None:
    """Registry pools sessions by inverse variance, replaces duplicates, and round-trips."""
    key = CalibrationKey("SLAP2_1_VCO_1", "sha256:1111", "iGluSnFR4f", "jRGECO1a", (1035,))
    reg = UnmixingRegistry()
    m1 = SessionMeasurement("s1", "ch2_to_ch1", "soma_decay_tail", 0.040, 0.004, 40, 10)
    m2 = SessionMeasurement("s2", "ch2_to_ch1", "soma_decay_tail", 0.050, 0.004, 40, 10)
    m3 = SessionMeasurement("s3", "ch1_to_ch2", "single_indicator_decay", 0.065, 0.005, 80, 10)

    reg.update(key, m1)
    entry = reg.update(key, m2)
    assert entry.calibration_version == 2
    assert entry.alpha_2_to_1 == pytest.approx(0.045, abs=1e-4)

    # Updating the same session replaces rather than duplicating
    m2_new = SessionMeasurement("s2", "ch2_to_ch1", "soma_decay_tail", 0.044, 0.004, 50, 12)
    reg.update(key, m2_new)
    entry = reg.update(key, m3)
    assert len(entry.provenance) == 3
    assert entry.alpha_2_to_1 == pytest.approx(0.042, abs=1e-4)
    assert entry.alpha_1_to_2 == pytest.approx(0.065, abs=1e-4)

    p = tmp_path / "reg.json"
    reg.save(p)
    loaded = UnmixingRegistry.load(p)
    got = loaded.lookup_by_rig("SLAP2_1_VCO_1", "iGluSnFR4f", "jRGECO1a", "sha256:1111")
    assert got is not None
    assert got.alpha_2_to_1 == pytest.approx(entry.alpha_2_to_1)
    assert got.alpha_1_to_2 == pytest.approx(entry.alpha_1_to_2)


def test_soma_bleedthrough_recovers_alpha_with_lipofuscin_and_onset_glutamate() -> None:
    """Decay-tail soma estimator recovers true R->G despite lipofuscin and onset glutamate."""
    rng = np.random.default_rng(42)
    hz = 80.0
    n_f, h, w = 2400, 32, 32
    true_alpha = 0.08

    yy, xx = np.ogrid[:h, :w]
    soma = ((yy - 16) ** 2 + (xx - 16) ** 2) <= 6**2

    # Calcium spikes with tau = 0.35 s
    t = np.arange(n_f) / hz
    ca = np.zeros(n_f, dtype=np.float64)
    glu_onset = np.zeros(n_f, dtype=np.float64)
    for t_spk in np.linspace(2.0, 26.0, 12):
        dt = t - t_spk
        pos = dt >= 0
        ca[pos] += 400.0 * np.exp(-dt[pos] / 0.35)
        # Fast glutamate transient at spike onset (tau = 0.02 s) on the soma
        glu_onset[pos] += 120.0 * np.exp(-dt[pos] / 0.02)

    red = np.full((n_f, h, w), 50.0, dtype=np.float32)
    green = np.full((n_f, h, w), 80.0, dtype=np.float32)
    red[:, soma] += ca[:, None].astype(np.float32)
    green[:, soma] += (true_alpha * ca + glu_onset)[:, None].astype(np.float32)

    # Add static lipofuscin granule inside soma (very bright in red, static)
    red[:, 15:17, 15:17] += 5000.0
    green[:, 15:17, 15:17] += 3000.0

    # Add photon-like noise
    red += rng.normal(0.0, 12.0, size=red.shape).astype(np.float32)
    green += rng.normal(0.0, 10.0, size=green.shape).astype(np.float32)

    bad = np.zeros(n_f, dtype=bool)
    res = estimate_soma_bleedthrough(
        red, green, [soma], bad, align_hz=hz, params=SomaCalibrationParams(n_bootstrap=100)
    )
    assert res.n_events >= 10
    assert res.estimate == pytest.approx(true_alpha, abs=0.01)
    # Rising phase should be substantially higher due to fast onset glutamate
    assert res.rising_estimate > true_alpha + 0.05
    assert res.lipofuscin_fraction > 0.0


def test_single_indicator_bleedthrough_and_zero_control() -> None:
    """Decay-frame estimator recovers true G->R without selection bias and ~0 when none."""
    rng = np.random.default_rng(7)
    hz = 80.0
    n_f, h, w = 1600, 28, 28
    true_alpha = 0.065

    src = np.full((n_f, h, w), 60.0, dtype=np.float32)
    tgt = np.full((n_f, h, w), 25.0, dtype=np.float32)
    tgt_zero = tgt.copy()

    spots = [(8, 8), (8, 20), (20, 8), (20, 20)]
    t = np.arange(n_f) / hz
    for r0, c0 in spots:
        sig = np.zeros(n_f, dtype=np.float64)
        for t_ev in np.linspace(1.0, 18.0, 20):
            dt = t - t_ev
            pos = dt >= 0
            sig[pos] += 350.0 * np.exp(-dt[pos] / 0.035)
        src[:, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] += sig[:, None, None].astype(np.float32)
        tgt[:, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] += (true_alpha * sig)[:, None, None].astype(
            np.float32
        )

    src += rng.normal(0.0, 10.0, size=src.shape).astype(np.float32)
    tgt += rng.normal(0.0, 6.0, size=tgt.shape).astype(np.float32)
    tgt_zero += rng.normal(0.0, 6.0, size=tgt_zero.shape).astype(np.float32)

    bad = np.zeros(n_f, dtype=bool)
    p = SingleIndicatorParams(n_bootstrap=100, decay_frames=(1, 2, 3))
    res = estimate_single_indicator_bleedthrough(src, tgt, bad, align_hz=hz, params=p)
    assert res.n_events >= 30
    assert res.estimate == pytest.approx(true_alpha, abs=0.01)

    res0 = estimate_single_indicator_bleedthrough(src, tgt_zero, bad, align_hz=hz, params=p)
    assert res0.n_events >= 30
    assert abs(res0.estimate) < 0.015


def test_cli_calibrate_unmixing_end_to_end(tmp_path: Path) -> None:
    """CLI calibrates a synthetic 2-DMD session and updates the rig registry."""
    rng = np.random.default_rng(123)
    moco = tmp_path / "session_x" / "motion_correction"
    moco.mkdir(parents=True)
    inst_path = tmp_path / "instrument.json"
    acq_path = tmp_path / "acquisition.json"
    inst_path.write_text(json.dumps(_sample_instrument_dict()), encoding="utf-8")
    acq_path.write_text(json.dumps(_sample_acquisition_dict("iGluSnFR4f", None)), encoding="utf-8")

    hz = 80.0
    n_f, h, w = 800, 20, 20
    true_alpha = 0.075
    t = np.arange(n_f) / hz
    for dmd in (1, 2):
        ch1 = np.full((n_f, h, w), 50.0, dtype=np.float32)
        ch2 = np.full((n_f, h, w), 20.0, dtype=np.float32)
        for r0, c0 in ((6, 6), (14, 14)):
            sig = np.zeros(n_f, dtype=np.float64)
            for t_ev in np.linspace(0.5, 9.0, 12):
                dt = t - t_ev
                pos = dt >= 0
                sig[pos] += 300.0 * np.exp(-dt[pos] / 0.035)
            ch1[:, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] += sig[:, None, None].astype(np.float32)
            ch2[:, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] += (true_alpha * sig)[:, None, None].astype(
                np.float32
            )
        ch1 += rng.normal(0.0, 8.0, size=ch1.shape).astype(np.float32)
        ch2 += rng.normal(0.0, 5.0, size=ch2.shape).astype(np.float32)

        # Store interleaved (frames * 2, cols, rows) matching GIAnT-Python HDF5 layout
        stacked = np.stack([ch1, ch2], axis=1).transpose(0, 1, 3, 2).reshape(n_f * 2, w, h)
        stem = f"E1T1DMD{dmd}"
        with h5py.File(moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", "w") as f:
            f.create_dataset("data", data=stacked)
        with h5py.File(moco / f"{stem}_ALIGNMENTDATA.h5", "w") as f:
            f.create_dataset("alignHz", data=np.array([hz]))
            f.create_dataset("numChannels", data=np.array([2]))
            f.create_dataset("recNegErr", data=np.zeros(n_f))
            f.create_dataset("motionDSr", data=np.zeros(n_f))
            f.create_dataset("motionDSc", data=np.zeros(n_f))

    reg_path = tmp_path / "registry.json"
    out_path = tmp_path / "qc_report.json"
    rc = main([
        "calibrate-unmixing",
        str(moco),
        "--mode",
        "single-indicator",
        "--activity-channel",
        "1",
        "--instrument-json",
        str(inst_path),
        "--acquisition-json",
        str(acq_path),
        "--registry",
        str(reg_path),
        "--out",
        str(out_path),
    ])
    assert rc == 0
    reg = UnmixingRegistry.load(reg_path)
    assert len(reg) == 1
    entry = reg.entries[0]
    assert entry.alpha_1_to_2 == pytest.approx(true_alpha, abs=0.015)
    assert set(entry.provenance[0].dmd_estimates) == {"DMD1", "DMD2"}
    assert out_path.exists()


def test_bundled_registry_and_asset_index() -> None:
    """Bundled registry loads cleanly and exposes the top-level asset index."""
    path = bundled_registry_path()
    assert path.exists()
    reg = load_default_registry()
    assert len(reg) >= 1
    doc = reg.to_dict()
    assert doc["assets"]
    assert any(a["session_id"] == "WISC_TEST_REC" for a in doc["assets"])


def test_single_indicator_surround_rejects_global_defocus() -> None:
    """Surround subtraction rejects global shared Z-defocus spikes in pure-noise/GFP movies."""
    rng = np.random.default_rng(99)
    hz = 80.0
    n_f, h, w = 800, 28, 28
    t = np.arange(n_f) / hz

    # Global defocus pulses shared across the entire FOV (no local synaptic events)
    defocus = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(1.0, 8.5, 10):
        dt = t - t_ev
        pos = dt >= 0
        defocus[pos] += 0.4 * np.exp(-dt[pos] / 0.04)

    src = (100.0 * (1.0 + defocus)[:, None, None] + rng.normal(0.0, 3.0, (n_f, h, w))).astype(
        np.float32
    )
    tgt = (50.0 * (1.0 + defocus)[:, None, None] + rng.normal(0.0, 2.0, (n_f, h, w))).astype(
        np.float32
    )
    bad = np.zeros(n_f, dtype=bool)
    p = SingleIndicatorParams(subtract_surround=True, n_bootstrap=50)
    res = estimate_single_indicator_bleedthrough(
        src, tgt, bad, align_hz=hz, params=p, spot_centers=[(14, 14)]
    )
    assert res.n_events == 0
    assert res.diagnostics["n_indep_tgt_events"] == 0

    # High-contrast (10x brighter) static spot under shared multiplicative defocus
    src_hc = src.copy()
    tgt_hc = tgt.copy()
    src_hc[:, 13:16, 13:16] = (
        1000.0 * (1.0 + defocus)[:, None, None] + rng.normal(0.0, 10.0, (n_f, 3, 3))
    ).astype(np.float32)
    tgt_hc[:, 13:16, 13:16] = (
        500.0 * (1.0 + defocus)[:, None, None] + rng.normal(0.0, 6.0, (n_f, 3, 3))
    ).astype(np.float32)
    res_hc = estimate_single_indicator_bleedthrough(
        src_hc, tgt_hc, bad, align_hz=hz, params=p, spot_centers=[(14, 14)]
    )
    assert res_hc.n_events == 0
    assert res_hc.diagnostics["n_indep_tgt_events"] == 0


def test_dichroic_change_and_empty_pool_reset() -> None:
    """Changing dichroic notes changes optical_signature; failing replacement resets alpha/SE."""
    d1 = _sample_instrument_dict()
    d2 = _sample_instrument_dict()
    d2["components"][2]["notes"] = "Includes 560 dichroic mirror and 540/80 filter"
    assert (
        parse_instrument_json(d1).optical_signature != parse_instrument_json(d2).optical_signature
    )

    key = CalibrationKey("SLAP2_1_VCO_1", "sha256:2222", "iGluSnFR4f", "RCaMP3", (1035,))
    reg = UnmixingRegistry()
    m_ok = SessionMeasurement(
        "s1", "ch2_to_ch1", "soma_decay_tail", 0.05, 0.004, 30, 5, qc_pass=True
    )
    m_fail = SessionMeasurement(
        "s1", "ch2_to_ch1", "soma_decay_tail", 0.99, 0.2, 1, 5, qc_pass=False
    )
    entry = reg.update(key, m_ok)
    assert entry.alpha_2_to_1 == pytest.approx(0.05)
    entry = reg.update(key, m_fail)
    assert entry.alpha_2_to_1 == 0.0
    assert np.isnan(entry.alpha_2_to_1_se)


def test_soma_zero_bleedthrough_and_close_spikes_unbiased() -> None:
    """Zero-bleedthrough soma with closely spaced spikes + onset glutamate stays near 0."""
    rng = np.random.default_rng(11)
    hz = 80.0
    n_f, h, w = 2000, 32, 32
    yy, xx = np.ogrid[:h, :w]
    soma = ((yy - 16) ** 2 + (xx - 16) ** 2) <= 6**2

    t = np.arange(n_f) / hz
    ca = np.zeros(n_f, dtype=np.float64)
    glu = np.zeros(n_f, dtype=np.float64)
    # Closely spaced pairs (0.55 s apart, shorter than 2*tau=0.7 s)
    for t_spk in (2.0, 2.55, 6.0, 6.55, 10.0, 10.55, 14.0, 14.55, 18.0, 18.55):
        dt = t - t_spk
        pos = dt >= 0
        ca[pos] += 350.0 * np.exp(-dt[pos] / 0.35)
        glu[pos] += 150.0 * np.exp(-dt[pos] / 0.02)

    red = np.full((n_f, h, w), 50.0, dtype=np.float32)
    green = np.full((n_f, h, w), 80.0, dtype=np.float32)
    red[:, soma] += ca[:, None].astype(np.float32)
    green[:, soma] += glu[:, None].astype(np.float32)  # zero true R->G bleedthrough
    red += rng.normal(0.0, 10.0, size=red.shape).astype(np.float32)
    green += rng.normal(0.0, 10.0, size=green.shape).astype(np.float32)

    res = estimate_soma_bleedthrough(
        red, green, [soma], np.zeros(n_f, dtype=bool), align_hz=hz, params=SomaCalibrationParams()
    )
    # Each pair's first spike has a clean pre-event baseline and truncated tail;
    # the second spike (0.55 s later) is skipped for lacking a quiet pre-event window.
    assert res.n_events == 5
    assert abs(res.estimate) < 0.015


def test_resolve_key_keeps_physical_wiring_independent_of_activity_channel(tmp_path: Path) -> None:
    """Setting --activity-channel 2 on a standard rig does not swap ch1/ch2 indicators."""
    from giant_python.cli import build_parser
    from giant_python.cli_unmixing import _resolve_key

    inst_path = tmp_path / "instrument.json"
    acq_path = tmp_path / "acquisition.json"
    inst_path.write_text(json.dumps(_sample_instrument_dict()), encoding="utf-8")
    acq_path.write_text(json.dumps(_sample_acquisition_dict("none", "RCaMP3")), encoding="utf-8")

    args = build_parser().parse_args([
        "calibrate-unmixing",
        str(tmp_path),
        "--mode",
        "single-indicator",
        "--activity-channel",
        "2",
        "--instrument-json",
        str(inst_path),
        "--acquisition-json",
        str(acq_path),
    ])
    key = _resolve_key(args)
    assert key is not None
    assert key.ch1_indicator == "none"
    assert key.ch2_indicator == "RCaMP3"


def test_rigid_shift_aligns_shifted_soma_mask() -> None:
    """Phase cross-correlation aligns a soma mask across shifted trial frames."""
    from giant_python.calibration.estimate import _estimate_rigid_shift, _shift_mask

    h, w = 40, 40
    yy, xx = np.ogrid[:h, :w]
    soma_ref = ((yy - 16) ** 2 + (xx - 18) ** 2) <= 5**2
    ref_im = np.zeros((h, w), dtype=np.float64)
    ref_im[soma_ref] = 200.0
    mov_im = np.zeros((h, w), dtype=np.float64)
    soma_shifted = ((yy - 20) ** 2 + (xx - 15) ** 2) <= 5**2  # shift = (+4, -3)
    mov_im[soma_shifted] = 200.0

    dr, dc = _estimate_rigid_shift(ref_im, mov_im)
    assert (dr, dc) == (4, -3)
    aligned = _shift_mask(soma_ref, dr, dc, (h, w))
    assert np.array_equal(aligned, soma_shifted)


def test_correlated_noise_var_and_isolated_spot_fallback() -> None:
    """Lag-separated noise var handles correlated frames; isolated spot is not self-subtracted."""
    from scipy.ndimage import convolve1d

    from giant_python.calibration.estimate import _quiet_noise_var

    rng = np.random.default_rng(31)
    # Exponential-kernel correlated noise (like 80 Hz SLAP2 frames)
    k = np.exp(-np.abs(np.arange(-3, 4)) / 1.0)
    k /= np.linalg.norm(k)
    raw = rng.normal(0.0, 10.0, size=6000)
    corr = convolve1d(raw, k, mode="reflect")
    true_var = float(np.var(corr))
    est_var = _quiet_noise_var(corr, lag=4)
    assert est_var == pytest.approx(true_var, rel=0.15)

    # Isolated 3x3 imaged spot surrounded entirely by NaNs (no independent surround)
    hz = 80.0
    n_f, h, w = 800, 12, 12
    true_alpha = 0.08
    src = np.full((n_f, h, w), np.nan, dtype=np.float32)
    tgt = np.full((n_f, h, w), np.nan, dtype=np.float32)
    t = np.arange(n_f) / hz
    sig = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(0.5, 9.0, 14):
        dt = t - t_ev
        pos = dt >= 0
        sig[pos] += 250.0 * np.exp(-dt[pos] / 0.035)
    src[:, 5:8, 5:8] = (60.0 + sig[:, None, None] + rng.normal(0.0, 8.0, (n_f, 3, 3))).astype(
        np.float32
    )
    tgt[:, 5:8, 5:8] = (
        20.0 + true_alpha * sig[:, None, None] + rng.normal(0.0, 4.0, (n_f, 3, 3))
    ).astype(np.float32)

    res = estimate_single_indicator_bleedthrough(
        src,
        tgt,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=True, decay_frames=(1, 2, 3)),
        spot_centers=[(6, 6)],
    )
    assert res.n_events >= 10
    assert res.estimate == pytest.approx(true_alpha, abs=0.015)


def test_soma_bleedthrough_finite_rise_excludes_onset_glutamate() -> None:
    """Finite-rise calcium transients refine the peak before excluding onset glutamate."""
    rng = np.random.default_rng(77)
    hz = 80.0
    n_f, h, w = 3200, 24, 24
    yy, xx = np.ogrid[:h, :w]
    soma_mask = ((yy - 12) ** 2 + (xx - 12) ** 2) <= 6**2

    t = np.arange(n_f, dtype=np.float64) / hz
    ca = np.zeros(n_f, dtype=np.float64)
    glu = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(2.0, 36.0, 10):
        dt = t - t_ev
        pos = dt >= 0.0
        # 100 ms rise + 350 ms decay calcium transient (peak at ~175 ms = 14 frames)
        ca_ev = (1.0 - np.exp(-dt[pos] / 0.10)) * np.exp(-dt[pos] / 0.35)
        ca[pos] += 400.0 * ca_ev / max(float(ca_ev.max()), 1e-6)
        # Fast glutamate transient locked to onset (peaks during the calcium rise)
        glu[pos] += 300.0 * np.exp(-dt[pos] / 0.035)

    true_alpha = 0.03
    src = np.full((n_f, h, w), 80.0, dtype=np.float32)
    tgt = np.full((n_f, h, w), 40.0, dtype=np.float32)
    src[:, soma_mask] += ca[:, None].astype(np.float32)
    tgt[:, soma_mask] += (true_alpha * ca + glu)[:, None].astype(np.float32)
    src += rng.normal(0.0, 6.0, src.shape).astype(np.float32)
    tgt += rng.normal(0.0, 4.0, tgt.shape).astype(np.float32)

    res = estimate_soma_bleedthrough(
        src,
        tgt,
        [soma_mask],
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
    )
    assert res.n_events >= 10
    assert res.estimate == pytest.approx(true_alpha, abs=0.015)


def test_single_indicator_detects_undeclared_target_indicator() -> None:
    """Detect independent or slow locked target-channel events in single-indicator mode."""
    rng = np.random.default_rng(109)
    hz = 80.0
    n_f, h, w = 1600, 20, 20
    t = np.arange(n_f, dtype=np.float64) / hz
    glu = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(1.0, 18.0, 12):
        dt = t - t_ev
        pos = dt >= 0.0
        glu[pos] += 300.0 * np.exp(-dt[pos] / 0.035)

    # Case A: clean green-only recording (no undeclared red indicator)
    src = np.full((n_f, h, w), 60.0, dtype=np.float32) + rng.normal(0.0, 5.0, (n_f, h, w)).astype(
        np.float32
    )
    tgt_clean = np.full((n_f, h, w), 25.0, dtype=np.float32) + rng.normal(
        0.0, 4.0, (n_f, h, w)
    ).astype(np.float32)
    src[:, 9:12, 9:12] += glu[:, None, None].astype(np.float32)
    tgt_clean[:, 9:12, 9:12] += (0.06 * glu)[:, None, None].astype(np.float32)

    res_clean = estimate_single_indicator_bleedthrough(
        src,
        tgt_clean,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=False, decay_frames=(1, 2, 3)),
        spot_centers=[(10, 10)],
    )
    assert res_clean.diagnostics["n_indep_tgt_events"] == 0
    assert (
        res_clean.diagnostics["tgt_slow_tail_z"] is None
        or res_clean.diagnostics["tgt_slow_tail_z"] < 3.5
    )

    # Case B: undeclared red calcium events independent of green events
    ca_indep = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(1.8, 17.5, 8):
        dt = t - t_ev
        pos = dt >= 0.0
        ca_indep[pos] += 250.0 * np.exp(-dt[pos] / 0.35)
    tgt_indep = tgt_clean.copy()
    tgt_indep[:, 9:12, 9:12] += ca_indep[:, None, None].astype(np.float32)
    res_indep = estimate_single_indicator_bleedthrough(
        src,
        tgt_indep,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=False, decay_frames=(1, 2, 3)),
        spot_centers=[(10, 10)],
    )
    assert res_indep.diagnostics["n_indep_tgt_events"] >= 5

    # Case C: undeclared slow red calcium locked to every green glutamate event
    ca_locked = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(1.0, 18.0, 12):
        dt = t - t_ev
        pos = dt >= 0.0
        ca_locked[pos] += 180.0 * np.exp(-dt[pos] / 0.35)
    tgt_locked = tgt_clean.copy()
    tgt_locked[:, 9:12, 9:12] += ca_locked[:, None, None].astype(np.float32)
    res_locked = estimate_single_indicator_bleedthrough(
        src,
        tgt_locked,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=False, decay_frames=(1, 2, 3)),
        spot_centers=[(10, 10)],
    )
    assert res_locked.diagnostics["tgt_slow_tail_z"] is not None
    assert res_locked.diagnostics["tgt_slow_tail_z"] > 5.0

    # Case D: spatially separated target-only soma elsewhere in the FOV
    tgt_sep = tgt_clean.copy()
    tgt_sep[:, 2:6, 2:6] += ca_indep[:, None, None].astype(np.float32)
    res_sep = estimate_single_indicator_bleedthrough(
        src,
        tgt_sep,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=False, decay_frames=(1, 2, 3)),
        spot_centers=[(10, 10)],
    )
    assert res_sep.diagnostics["n_indep_tgt_events"] >= 5


def test_cli_validates_metadata_against_mode_and_supports_force(tmp_path: Path) -> None:
    """CLI rejects indicator/mode conflicts unless --force is passed."""
    from giant_python.cli import build_parser
    from giant_python.cli_unmixing import _resolve_key, _validate_mode_against_metadata

    inst_path = tmp_path / "instrument.json"
    acq_dual = tmp_path / "acq_dual.json"
    acq_green = tmp_path / "acq_green.json"
    inst_path.write_text(json.dumps(_sample_instrument_dict()), encoding="utf-8")
    acq_dual.write_text(
        json.dumps(_sample_acquisition_dict("iGluSnFR4f", "jRGECO1a")), encoding="utf-8"
    )
    acq_green.write_text(
        json.dumps(_sample_acquisition_dict("iGluSnFR4f", "none")), encoding="utf-8"
    )

    # single-indicator mode with declared red indicator should fail without --force
    args_bad_si = build_parser().parse_args([
        "calibrate-unmixing",
        str(tmp_path),
        "--mode",
        "single-indicator",
        "--instrument-json",
        str(inst_path),
        "--acquisition-json",
        str(acq_dual),
    ])
    with pytest.raises(ValueError, match="expects no indicator on the target channel"):
        _validate_mode_against_metadata(args_bad_si, _resolve_key(args_bad_si))

    args_forced = build_parser().parse_args([
        "calibrate-unmixing",
        str(tmp_path),
        "--mode",
        "single-indicator",
        "--instrument-json",
        str(inst_path),
        "--acquisition-json",
        str(acq_dual),
        "--force",
    ])
    _validate_mode_against_metadata(args_forced, _resolve_key(args_forced))

    # soma mode with no declared secondary indicator should fail without --force
    args_bad_soma = build_parser().parse_args([
        "calibrate-unmixing",
        str(tmp_path),
        "--mode",
        "soma",
        "--instrument-json",
        str(inst_path),
        "--acquisition-json",
        str(acq_green),
    ])
    with pytest.raises(ValueError, match="expects a declared secondary-channel indicator"):
        _validate_mode_against_metadata(args_bad_soma, _resolve_key(args_bad_soma))


def test_soma_bleedthrough_partial_imaged_support() -> None:
    """Drawn soma masks covering unimaged DMD NaN margins still recover alpha cleanly."""
    rng = np.random.default_rng(211)
    hz = 80.0
    n_f, h, w = 2400, 28, 28
    yy, xx = np.ogrid[:h, :w]
    soma_mask = ((yy - 14) ** 2 + (xx - 14) ** 2) <= 7**2
    # Only rows 10..14 inside the drawn soma are consistently imaged; rows 15..20
    # form a thick low-occupancy halo that survives 2-px erosion and would drop
    # per-frame coverage below 75% without the occupancy filter.
    imaged_strip = soma_mask & (yy >= 10) & (yy <= 14)
    halo_rows = soma_mask & (yy >= 15) & (yy <= 20)

    t = np.arange(n_f, dtype=np.float64) / hz
    ca = np.zeros(n_f, dtype=np.float64)
    for t_ev in np.linspace(1.5, 26.0, 10):
        dt = t - t_ev
        pos = dt >= 0.0
        ca[pos] += 350.0 * np.exp(-dt[pos] / 0.35)

    true_alpha = 0.04
    src = np.full((n_f, h, w), np.nan, dtype=np.float32)
    tgt = np.full((n_f, h, w), np.nan, dtype=np.float32)
    n_strip = int(imaged_strip.sum())
    src[:, imaged_strip] = (80.0 + ca[:, None] + rng.normal(0.0, 5.0, (n_f, n_strip))).astype(
        np.float32
    )
    tgt[:, imaged_strip] = (
        30.0 + true_alpha * ca[:, None] + rng.normal(0.0, 3.0, (n_f, n_strip))
    ).astype(np.float32)
    # Motion-swept halo rows finite on only 15% of frames
    n_halo = int(halo_rows.sum())
    src[: n_f // 7, halo_rows] = 80.0
    tgt[: n_f // 7, halo_rows] = 30.0
    assert n_halo >= n_strip

    res = estimate_soma_bleedthrough(
        src,
        tgt,
        [soma_mask],
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
    )
    assert res.n_events >= 8
    assert res.estimate == pytest.approx(true_alpha, abs=0.01)


def test_excitation_wavelength_variation_shares_calibration_key() -> None:
    """Small excitation wavelength differences (~1030 vs 1035 nm) share one rig key."""
    d1 = _sample_instrument_dict()
    d2 = _sample_instrument_dict()
    d2["components"][4]["wavelength"] = 1030
    opt1 = parse_instrument_json(d1)
    opt2 = parse_instrument_json(d2)
    assert opt1.optical_signature == opt2.optical_signature

    k1 = CalibrationKey("SLAP2_1_VCO_1", opt1.optical_signature, "iGluSnFR4f", "RCaMP3", (1030,))
    k2 = CalibrationKey("SLAP2_1_VCO_1", opt2.optical_signature, "iGluSnFR4f", "RCaMP3", (1035,))
    assert k1 == k2
    assert hash(k1) == hash(k2)
    reg = UnmixingRegistry()
    reg.update(
        k1,
        SessionMeasurement("s1", "ch2_to_ch1", "soma_decay_tail", 0.24, 0.02, 10, 5),
    )
    reg.update(
        k2,
        SessionMeasurement("s2", "ch2_to_ch1", "soma_decay_tail", 0.22, 0.02, 10, 5),
    )
    assert len(reg.entries) == 1
    assert (
        reg.lookup_by_rig("SLAP2_1_VCO_1", "iGluSnFR4f", "RCaMP3", opt1.optical_signature)
        is not None
    )

    # Colliding entries loaded from a legacy registry merge provenance instead of dropping one
    e1 = MixingCalibration(
        key=k1,
        provenance=[SessionMeasurement("s1", "ch2_to_ch1", "soma_decay_tail", 0.24, 0.02, 10, 5)],
    )
    e1.recompute_from_provenance()
    e2 = MixingCalibration(
        key=k2,
        provenance=[SessionMeasurement("s2", "ch2_to_ch1", "soma_decay_tail", 0.20, 0.02, 10, 5)],
    )
    e2.recompute_from_provenance()
    merged_reg = UnmixingRegistry([e1, e2])
    assert len(merged_reg.entries) == 1
    assert len(merged_reg.entries[0].provenance) == 2
    assert merged_reg.entries[0].alpha_2_to_1 == pytest.approx(0.22, abs=1e-3)

    # Legacy laser-inclusive optical signature fallback finds pre-migration entries
    k_leg = CalibrationKey(
        "SLAP2_1_VCO_1", opt1.legacy_optical_signature, "iGluSnFR4f", "RCaMP3", (1035,)
    )
    leg_reg = UnmixingRegistry()
    leg_reg.update(
        k_leg, SessionMeasurement("s3", "ch2_to_ch1", "soma_decay_tail", 0.23, 0.02, 10, 5)
    )
    found = leg_reg.lookup_by_rig(
        "SLAP2_1_VCO_1",
        "iGluSnFR4f",
        "RCaMP3",
        opt1.optical_signature,
        legacy_optical_signature=opt1.legacy_optical_signature,
    )
    assert found is not None
    assert found.alpha_2_to_1 == pytest.approx(0.23, abs=1e-3)


def test_resolve_session_unmixing_from_bundled_registry(tmp_path: Path) -> None:
    """resolve_session_unmixing finds rig calibrations from session metadata and respects role."""
    from giant_python.calibration import resolve_session_unmixing

    moco = tmp_path / "motion_correction"
    moco.mkdir()
    (tmp_path / "instrument.json").write_text(
        json.dumps(_sample_instrument_dict()), encoding="utf-8"
    )
    (tmp_path / "acquisition.json").write_text(
        json.dumps(_sample_acquisition_dict("iGluSnFR4f", "RCaMP3")), encoding="utf-8"
    )
    optics = parse_instrument_json(tmp_path / "instrument.json")
    reg_path = tmp_path / "reg.json"
    reg = UnmixingRegistry()
    reg.update(
        CalibrationKey("SLAP2_1_VCO_1", optics.optical_signature, "iGluSnFR4f", "RCaMP3"),
        SessionMeasurement("s1", "ch2_to_ch1", "soma_decay_tail", 0.22, 0.01, 20, 10),
    )
    reg.save(reg_path)

    mat = resolve_session_unmixing(moco, activity_channel=1, registry_path=reg_path)
    assert mat is not None
    assert mat[0][1] == pytest.approx(0.22, abs=1e-6)
    assert mat[1][0] == pytest.approx(0.0, abs=1e-6)

    # Structural secondary role zeroes out dynamic R->G bleedthrough -> identity -> None
    assert (
        resolve_session_unmixing(
            moco, activity_channel=1, secondary_role="structural", registry_path=reg_path
        )
        is None
    )

    # giant silo --unmixing-registry wires the resolved matrix into SiloParams
    from giant_python.cli import build_parser
    from giant_python.cli_silo import params_from_args

    silo_args = build_parser().parse_args([
        "silo",
        str(tmp_path / "trial_table.h5"),
        "--baseline",
        "network",
        "--unmixing-registry",
        str(reg_path),
    ])
    sp = params_from_args(silo_args)
    assert sp.unmixing_matrix is not None
    assert sp.unmixing_matrix[0][1] == pytest.approx(0.22, abs=1e-6)


def test_single_indicator_sparse_zero_inflated_channels() -> None:
    """Zero-inflated background and dark empty red channel recover alpha without false QC flags."""
    rng = np.random.default_rng(314)
    hz = 80.0
    n_f, h, w = 1600, 24, 24
    t = np.arange(n_f, dtype=np.float64) / hz
    # Mostly zero-count dark background in both channels (like sparse SiPM photons)
    src = rng.poisson(0.3, size=(n_f, h, w)).astype(np.float32) * 5.0
    tgt = rng.poisson(0.2, size=(n_f, h, w)).astype(np.float32) * 4.0

    # Two bright active green spines with true 5.5% bleedthrough into dark red
    true_alpha = 0.055
    for r0, c0 in ((7, 7), (16, 16)):
        sig = np.zeros(n_f, dtype=np.float64)
        for t_ev in np.linspace(1.0, 18.0, 14):
            dt = t - t_ev
            pos = dt >= 0.0
            sig[pos] += 260.0 * np.exp(-dt[pos] / 0.035)
        src[:, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] += (
            30.0 + sig[:, None, None] + rng.normal(0.0, 6.0, (n_f, 3, 3))
        ).astype(np.float32)
        tgt[:, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] += (
            true_alpha * sig[:, None, None] + rng.normal(0.0, 2.0, (n_f, 3, 3))
        ).astype(np.float32)

    res = estimate_single_indicator_bleedthrough(
        src,
        tgt,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=True, decay_frames=(1, 2, 3)),
    )
    assert res.n_events >= 15
    assert res.estimate == pytest.approx(true_alpha, abs=0.015)
    assert res.diagnostics["n_indep_tgt_events"] <= 2

    # Pure photon-only dark red channel (no added Gaussian noise -> MAD of diffs == 0)
    tgt_photon = rng.poisson(0.15, size=(n_f, h, w)).astype(np.float32) * 4.0
    res_ph = estimate_single_indicator_bleedthrough(
        src,
        tgt_photon,
        np.zeros(n_f, dtype=bool),
        align_hz=hz,
        params=SingleIndicatorParams(subtract_surround=True, decay_frames=(1, 2, 3)),
    )
    assert res_ph.n_events >= 15
    assert res_ph.diagnostics["n_indep_tgt_events"] <= 2


# ---- giant silo unmixes by default when the registry has the rig's calibration


def _session(tmp_path: Path) -> tuple[Path, Path, UnmixingRegistry]:
    """Build a session whose metadata sits above its raw files, registered elsewhere.

    Returns
    -------
    tuple of (Path, Path, UnmixingRegistry)
        The raw-data folder, the registration folder and a registry holding the rig's calibration.
    """
    root = tmp_path / "885233_2026-10-02_14-34-25"
    data = root / "slap2" / "dynamic_data"
    data.mkdir(parents=True)
    (root / "instrument.json").write_text(json.dumps(_sample_instrument_dict()), encoding="utf-8")
    (root / "acquisition.json").write_text(
        json.dumps(_sample_acquisition_dict("iGluSnFR4f", "RCaMP3")), encoding="utf-8"
    )
    moco = tmp_path / "work" / "registration"
    moco.mkdir(parents=True)
    optics = parse_instrument_json(root / "instrument.json")
    reg = UnmixingRegistry()
    reg.update(
        CalibrationKey("SLAP2_1_VCO_1", optics.optical_signature, "iGluSnFR4f", "RCaMP3"),
        SessionMeasurement("s1", "ch2_to_ch1", "soma_decay_tail", 0.22, 0.01, 20, 10),
    )
    return data, moco, reg


def _params(argv: list[str]) -> SiloParams:
    """Parse a giant silo command line into its SiloParams.

    Returns
    -------
    SiloParams
        The parameters the command would run with.
    """
    from giant_python.cli import build_parser
    from giant_python.cli_silo import params_from_args

    return params_from_args(build_parser().parse_args(argv))


def test_auto_unmix_is_the_default_and_finds_metadata_above_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a flag the rig's matrix is applied; the metadata is found above --data-dir."""
    import giant_python.calibration.unmixing as U

    data, moco, reg = _session(tmp_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    base = [
        "silo",
        str(tmp_path / "work" / "trial_table.h5"),
        "--baseline",
        "network",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
    ]
    p = _params(base)
    assert p.unmixing_matrix is not None
    assert p.unmixing_matrix[0][1] == pytest.approx(0.22, abs=1e-6)
    assert _params(base + ["--no-auto-unmix"]).unmixing_matrix is None
    # an explicit --auto-unmix still works (old command lines)
    assert _params(base + ["--auto-unmix"]).unmixing_matrix is not None


def test_no_calibration_means_no_unmixing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rig the registry does not know runs unmixed, without an error."""
    import giant_python.calibration.unmixing as U

    data, moco, _ = _session(tmp_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: UnmixingRegistry())
    p = _params([
        "silo",
        str(tmp_path / "work" / "trial_table.h5"),
        "--baseline",
        "network",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
    ])
    assert p.unmixing_matrix is None


def test_default_unmixing_is_skipped_where_the_solver_cannot_unmix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the median baseline (model variance) unmixed with a warning; --auto-unmix errs."""
    import giant_python.calibration.unmixing as U

    data, moco, reg = _session(tmp_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    base = [
        "silo",
        str(tmp_path / "work" / "trial_table.h5"),
        "--baseline",
        "median",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
    ]
    with pytest.warns(UserWarning, match="running without unmixing"):
        assert _params(base).unmixing_matrix is None
    with pytest.raises(ValueError, match="fixed variance"):
        _params(base + ["--auto-unmix"])


def test_no_auto_unmix_wins_and_relative_data_dir_is_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Let --no-auto-unmix beat --unmixing-registry; search above a relative --data-dir."""
    import giant_python.calibration.unmixing as U

    data, moco, reg = _session(tmp_path)
    reg_path = tmp_path / "reg.json"
    reg.save(reg_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    tt = str(tmp_path / "work" / "trial_table.h5")
    off = ["silo", tt, "--baseline", "network", "--moco-dir", str(moco), "--data-dir", str(data)]
    assert (
        _params(off + ["--no-auto-unmix", "--unmixing-registry", str(reg_path)]).unmixing_matrix
        is None
    )
    monkeypatch.chdir(data)
    rel = ["silo", tt, "--baseline", "network", "--moco-dir", str(moco), "--data-dir", "."]
    assert _params(rel).unmixing_matrix is not None


def test_default_unmixing_skips_legacy_ols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed variances but OLS with the legacy variance model: no unmixing, a warning, no error."""
    import giant_python.calibration.unmixing as U

    data, moco, reg = _session(tmp_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    argv = [
        "silo",
        str(tmp_path / "work" / "trial_table.h5"),
        "--baseline",
        "median",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
        "--set",
        "activity_variance=fixed",
        "--set",
        "ls_mode=ols",
        "--set",
        "variance_model=legacy",
    ]
    with pytest.warns(UserWarning, match="running without unmixing"):
        assert _params(argv).unmixing_matrix is None


def test_stages_share_the_resolved_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Record the matrix where a stage resolves it; apply the record where one cannot."""
    import giant_python.calibration.unmixing as U
    from giant_python.cli import build_parser
    from giant_python.cli_silo import (
        AUTO_UNMIXING_FILE,
        _publish_auto_unmixing,
        _share_auto_unmixing,
        params_from_args,
    )

    data, moco, reg = _session(tmp_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    work = tmp_path / "work" / "silo"
    tt = str(tmp_path / "work" / "trial_table.h5")

    def stage(argv: list[str]) -> SiloParams:
        """Set up one stage against the shared work folder, as run_silo_command does.

        Returns
        -------
        SiloParams
            The stage's parameters.
        """
        args = build_parser().parse_args(argv)
        params = _share_auto_unmixing(args, params_from_args(args), work_dir=work)
        _publish_auto_unmixing(args, params, work_dir=work)
        return params

    prep = stage([
        "silo-prepare",
        tt,
        "--baseline",
        "network",
        "--moco-dir",
        str(moco),
        "--data-dir",
        str(data),
    ])
    assert prep.unmixing_matrix is not None
    assert (work / AUTO_UNMIXING_FILE).is_file()
    collect = stage(["silo-collect", tt, "--baseline", "network"])
    assert collect.unmixing_matrix == prep.unmixing_matrix
    assert (
        stage(["silo-collect", tt, "--baseline", "network", "--no-auto-unmix"]).unmixing_matrix
        is None
    )


def test_shared_record_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only finished preparations write the record; one finding no calibration replaces it."""
    import giant_python.calibration.unmixing as U
    from giant_python.cli import build_parser
    from giant_python.cli_silo import (
        AUTO_UNMIXING_FILE,
        _publish_auto_unmixing,
        _share_auto_unmixing,
        params_from_args,
    )

    data, moco, reg = _session(tmp_path)
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    work = tmp_path / "work" / "silo"
    tt = str(tmp_path / "work" / "trial_table.h5")

    def stage(argv: list[str]) -> SiloParams:
        """Set up one stage against the shared work folder, as run_silo_command does.

        Returns
        -------
        SiloParams
            The stage's parameters.
        """
        args = build_parser().parse_args(argv)
        params = _share_auto_unmixing(args, params_from_args(args), work_dir=work)
        _publish_auto_unmixing(args, params, work_dir=work)
        return params

    with_meta = ["--baseline", "network", "--moco-dir", str(moco), "--data-dir", str(data)]
    assert stage(["silo-prepare", tt, *with_meta]).unmixing_matrix is not None
    rec = json.loads((work / AUTO_UNMIXING_FILE).read_text(encoding="utf-8"))
    assert rec["activity_channel"] == 1
    collect = ["silo-collect", tt, "--baseline", "network"]
    # the metadata is there but the registry has nothing: an answer that replaces the record,
    # so a rawless collect on the same channel does not bring back the old matrix
    monkeypatch.setattr(U, "load_default_registry", lambda: UnmixingRegistry())
    assert stage(["silo-prepare", tt, *with_meta]).unmixing_matrix is None
    assert json.loads((work / AUTO_UNMIXING_FILE).read_text(encoding="utf-8")) == {
        "activity_channel": 1,
        "unmixing_matrix": None,
    }
    assert stage(collect).unmixing_matrix is None
    # so does --no-auto-unmix
    monkeypatch.setattr(U, "load_default_registry", lambda: reg)
    assert stage(["silo-prepare", tt, *with_meta]).unmixing_matrix is not None
    assert stage(["silo-prepare", tt, *with_meta, "--no-auto-unmix"]).unmixing_matrix is None
    assert stage(collect).unmixing_matrix is None
    assert stage(["silo-prepare", tt, *with_meta]).unmixing_matrix is not None
    # later stages only read it: a rawless collect that opts out, or silo-spots with the
    # metadata and settings that cannot unmix, leave the record for the next collect
    assert stage([*collect, "--no-auto-unmix"]).unmixing_matrix is None
    with pytest.warns(UserWarning, match="running without unmixing"):
        spots = stage([
            "silo-spots",
            tt,
            "--baseline",
            "median",
            "--moco-dir",
            str(moco),
            "--data-dir",
            str(data),
        ])
    assert spots.unmixing_matrix is None
    assert stage(collect).unmixing_matrix is not None
    # no metadata, another activity channel: not used
    with pytest.warns(UserWarning, match="activity channel"):
        p = stage(["silo-collect", tt, "--baseline", "network", "--set", "activity_channel=2"])
    assert p.unmixing_matrix is None
    # no metadata, settings that cannot unmix: an explicit request is an error, the default warns
    legacy = [
        "--set",
        "activity_variance=fixed",
        "--set",
        "ls_mode=ols",
        "--set",
        "variance_model=legacy",
    ]
    with pytest.raises(ValueError):
        stage(["silo-collect", tt, "--baseline", "median", *legacy, "--auto-unmix"])
    with pytest.warns(UserWarning, match="does not suit"):
        assert stage(["silo-collect", tt, "--baseline", "median", *legacy]).unmixing_matrix is None
