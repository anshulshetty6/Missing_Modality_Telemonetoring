"""Tests for the Unified Multimodal Physiological Reconstruction Engine."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.preprocessing import SynchronisedWindow
from src.unified_engine import (
    evaluate_unified_on_window,
    load_unified_engine,
    reconstruct_with_unified_engine,
    train_unified_engine,
)


def _synth_multimodal_windows(subjects=("SA", "SB", "SC"), n_per_subj=3):
    wins = []
    t_ecg = np.arange(7000) / 700.0
    t_ppg = np.arange(640) / 64.0
    t_acc = np.arange(320) / 32.0
    for sid in subjects:
        for idx in range(n_per_subj):
            phase = idx * 0.25
            ecg = np.sin(2 * np.pi * 1.1 * t_ecg + phase)
            ppg = np.sin(2 * np.pi * 1.1 * t_ppg + phase - 0.3)
            acc = np.column_stack([
                0.1 * np.cos(2 * np.pi * 0.5 * t_acc),
                0.1 * np.sin(2 * np.pi * 0.5 * t_acc),
                np.ones_like(t_acc) * 0.98,
            ])
            wins.append(
                SynchronisedWindow(
                    subject_id=sid,
                    window_idx=idx,
                    start_sec=idx * 10.0,
                    end_sec=(idx + 1) * 10.0,
                    ecg=ecg,
                    ppg=ppg,
                    acc=acc,
                    fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0},
                    label=1,
                )
            )
    return wins


def test_unified_engine_train_save_reload_all_three_targets(tmp_path: Path) -> None:
    wins = _synth_multimodal_windows()
    bundle = train_unified_engine(
        wins,
        val_subjects=["SC"],
        common_fs=32.0,
        context_sec=0.3,
        lag_step=4,
        hidden_dim=24,
        epochs=4,
        batch_size=256,
        lr=5e-3,
        patience=3,
        seed=42,
        save_dir=tmp_path,
    )
    assert len(bundle.loss_history["train"]) >= 1
    assert len(bundle.loss_history["val"]) == len(bundle.loss_history["train"])

    reloaded = load_unified_engine(tmp_path)
    assert reloaded is not None
    assert reloaded.engine_id == bundle.engine_id

    test_w = wins[-1]
    expected_lengths = {"ecg": 7000, "ppg": 640, "acc": 320}
    for tgt in ("ecg", "ppg", "acc"):
        recon, ref, metrics = evaluate_unified_on_window(test_w, tgt, reloaded)
        assert recon.provenance == "reconstructed"
        assert tgt not in recon.input_modalities
        assert len(recon.reconstructed_signal) == expected_lengths[tgt]
        assert len(ref) == expected_lengths[tgt]
        assert np.isfinite(metrics.mae)
        assert np.isfinite(metrics.rmse)


def test_unified_engine_inference_with_missing_target_only() -> None:
    wins = _synth_multimodal_windows(subjects=("SA", "SB"), n_per_subj=2)
    bundle = train_unified_engine(
        wins,
        val_subjects=["SB"],
        common_fs=32.0,
        context_sec=0.2,
        lag_step=4,
        hidden_dim=16,
        epochs=2,
        batch_size=256,
        seed=1,
        save_dir=None,
    )
    w = wins[0]
    w_no_ecg = SynchronisedWindow(
        subject_id="UNSEEN",
        window_idx=0,
        start_sec=0.0,
        end_sec=10.0,
        ecg=None,
        ppg=w.ppg,
        acc=w.acc,
        fs=dict(w.fs),
    )
    res = reconstruct_with_unified_engine(w_no_ecg, "ecg", bundle)
    assert res.input_modalities == ["ppg", "acc"]
    assert len(res.reconstructed_signal) == 7000
