"""Tests for all missing-modality combinations in Simulated Reconstruction — Presentation Demonstration."""

from __future__ import annotations

import numpy as np

from src.demo_reconstruction import DEMO_LABEL, run_demo_reconstruction_scenario
from src.preprocessing import SynchronisedWindow


def _sample_window() -> SynchronisedWindow:
    t_e = np.arange(7000) / 700.0
    t_p = np.arange(640) / 64.0
    t_a = np.arange(320) / 32.0
    return SynchronisedWindow(
        subject_id="S2",
        window_idx=0,
        start_sec=0.0,
        end_sec=10.0,
        ecg=np.sin(2 * np.pi * 1.2 * t_e),
        ppg=40.0 * np.sin(2 * np.pi * 1.2 * t_p - 0.3),
        acc=np.column_stack([
            0.2 * np.cos(2 * np.pi * 0.5 * t_a),
            0.2 * np.sin(2 * np.pi * 0.5 * t_a),
            np.ones_like(t_a) * 63.0 + 0.1 * np.sin(2 * np.pi * 0.3 * t_a),
        ]),
        fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0},
        label=1,
    )


def test_all_three_available_shows_genuine_only() -> None:
    res = run_demo_reconstruction_scenario(_sample_window(), {"ecg": True, "ppg": True, "acc": True})
    assert not res.cannot_predict_all
    assert len(res.available_valid) == 3
    for m in ("ecg", "ppg", "acc"):
        assert res.outputs[m].status == "GENUINE"
        assert res.outputs[m].signal is not None


def test_one_modality_missing_all_combinations() -> None:
    w = _sample_window()
    for missing in ("ecg", "ppg", "acc"):
        cfg = {m: (m != missing) for m in ("ecg", "ppg", "acc")}
        res = run_demo_reconstruction_scenario(w, cfg, high_similarity=0.90)
        assert not res.cannot_predict_all
        assert res.outputs[missing].status == "SIMULATED_HIGH"
        assert DEMO_LABEL in res.outputs[missing].label
        assert res.outputs[missing].signal is not None
        for avail in ("ecg", "ppg", "acc"):
            if avail != missing:
                assert res.outputs[avail].status == "GENUINE"


def test_two_modalities_missing_all_combinations() -> None:
    w = _sample_window()
    for kept in ("ecg", "ppg", "acc"):
        cfg = {m: (m == kept) for m in ("ecg", "ppg", "acc")}
        res = run_demo_reconstruction_scenario(w, cfg, moderate_similarity=0.62)
        assert not res.cannot_predict_all
        assert res.outputs[kept].status == "GENUINE"
        for missing in ("ecg", "ppg", "acc"):
            if missing != kept:
                assert res.outputs[missing].status == "SIMULATED_MODERATE"
                assert "Reduced confidence" in res.outputs[missing].confidence_note
                assert res.outputs[missing].signal is not None


def test_all_three_missing_cannot_predict_no_waveform() -> None:
    res = run_demo_reconstruction_scenario(_sample_window(), {"ecg": False, "ppg": False, "acc": False})
    assert res.cannot_predict_all is True
    assert res.message == "Cannot Predict — No Physiological Input Available."
    for m in ("ecg", "ppg", "acc"):
        assert res.outputs[m].status == "CANNOT_PREDICT"
        assert res.outputs[m].signal is None


def test_invalid_flatline_or_nan_input_triggers_warning() -> None:
    w = _sample_window()
    w_bad = SynchronisedWindow(
        subject_id="S2",
        window_idx=0,
        start_sec=0.0,
        end_sec=10.0,
        ecg=np.full(7000, np.nan),
        ppg=w.ppg,
        acc=w.acc,
        fs=dict(w.fs),
    )
    res = run_demo_reconstruction_scenario(w, {"ecg": True, "ppg": True, "acc": True}, observed_window=w_bad)
    assert "ecg" in res.missing_or_invalid
    assert len(res.invalid_warnings) == 1
    assert res.outputs["ecg"].status == "SIMULATED_HIGH"
