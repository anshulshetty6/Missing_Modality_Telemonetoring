"""Tests for fresh-case cross-modal inference without genuine target modality."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fresh_inference import (
    build_fresh_window_from_arrays,
    parse_fresh_csv,
    run_fresh_case_inference,
)
from src.reconstruction import load_reconstruction_bundle
from src.reliability import ReliabilityOutcome


def test_fresh_inference_rejects_target_leakage() -> None:
    with pytest.raises(ValueError, match="Target leakage prevented"):
        build_fresh_window_from_arrays(
            session_id="FRESH-TEST",
            input_arrays={
                "ecg": np.zeros(7000),
                "ppg": np.zeros(640),
                "acc": np.zeros((320, 3)),
            },
            input_fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0},
            target_modality="ecg",
        )


def test_fresh_case_csv_parsing_and_ecg_reconstruction_without_ecg() -> None:
    bundle = load_reconstruction_bundle("ecg", "corr_loss_temporal_fir", calibration_subject=None)
    assert bundle is not None, "Expected reusable cross-subject ECG model on disk."

    t_ppg = np.arange(640) / 64.0
    t_acc = np.arange(320) / 32.0
    df_ppg = pd.DataFrame({"ppg": 40.0 * np.sin(2 * np.pi * 1.1 * t_ppg)})
    df_acc = pd.DataFrame({
        "acc_x": 0.1 * np.cos(2 * np.pi * 0.5 * t_acc),
        "acc_y": 0.1 * np.sin(2 * np.pi * 0.5 * t_acc),
        "acc_z": np.ones_like(t_acc) * 63.5,
    })

    inputs = {
        "ppg": parse_fresh_csv(df_ppg, "ppg"),
        "acc": parse_fresh_csv(df_acc, "acc"),
    }
    res = run_fresh_case_inference(
        session_id="EXTERNAL-001",
        input_arrays=inputs,
        input_fs={"ppg": 64.0, "acc": 32.0},
        bundle=bundle,
    )
    assert not res.errors
    assert res.data_role == "FRESH_INFERENCE_DATA"
    assert res.reconstruction is not None
    assert res.reconstruction.provenance == "reconstructed"
    assert len(res.reconstruction.reconstructed_signal) == 7000
    assert res.shift_report is not None
    assert res.reliability is not None
    assert res.reliability.outcome != ReliabilityOutcome.RELIABLE_ANALYSIS


def test_fresh_inference_detects_sampling_rate_and_amplitude_shift() -> None:
    bundle = load_reconstruction_bundle("ecg", "corr_loss_temporal_fir", calibration_subject=None)
    assert bundle is not None

    t = np.arange(200) / 20.0  # 20 Hz < 32 Hz grid -> should flag shift
    res = run_fresh_case_inference(
        session_id="SHIFT-TEST",
        input_arrays={
            "ppg": 0.2 * np.sin(2 * np.pi * 1.0 * t),  # tiny amplitude vs WESAD BVP
            "acc": np.ones((200, 3)) * 0.1,
        },
        input_fs={"ppg": 20.0, "acc": 20.0},
        bundle=bundle,
    )
    assert res.shift_report is not None
    assert res.shift_report.shift_risk == "HIGH"
    assert len(res.shift_report.shift_warnings) >= 2
