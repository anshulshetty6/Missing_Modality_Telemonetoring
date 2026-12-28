"""Tests for cross-modal physiological signal reconstruction and provenance-aware reliability."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.preprocessing import SynchronisedWindow
from src.reconstruction import (
    compute_reconstruction_metrics,
    evaluate_window_reconstruction,
    list_trained_models,
    load_reconstruction_bundle,
    reconstruct_window,
    train_calibrated_subject_model,
    train_reconstruction_model,
)
from src.reliability import (
    ModalityProvenance,
    ReliabilityOutcome,
    ReliabilityPolicy,
    assess_reliability,
)
from src.signal_quality import ModalityQualityReport, QualityStatus


def _synthetic_windows(n_per_subj: int = 2, subjects=("SA", "SB")):
    wins = []
    t_ecg = np.arange(7000) / 700.0
    t_ppg = np.arange(640) / 64.0
    t_acc = np.arange(320) / 32.0
    for sid in subjects:
        for idx in range(n_per_subj):
            base = np.sin(2 * np.pi * 1.1 * t_ppg + idx * 0.2)
            ecg = np.sin(2 * np.pi * 1.1 * t_ecg + idx * 0.2)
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
                    ppg=base,
                    acc=acc,
                    fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0},
                    label=1,
                )
            )
    return wins


def test_target_leakage_prevented() -> None:
    wins = _synthetic_windows()
    with pytest.raises(ValueError, match="Target leakage prevented"):
        train_reconstruction_model(
            wins,
            target_modality="ecg",
            input_modalities=["ecg", "ppg"],
            save_dir=None,
        )


def test_train_save_reload_and_masked_inference(tmp_path: Path) -> None:
    wins = _synthetic_windows()
    bundle = train_reconstruction_model(
        wins,
        target_modality="ecg",
        model_type="ridge_temporal_conv",
        common_fs=32.0,
        context_sec=0.3,
        lag_step=2,
        cv_mode="loso",
        seed=42,
        save_dir=tmp_path,
    )
    reloaded = load_reconstruction_bundle("ecg", "ridge_temporal_conv", models_dir=tmp_path)
    assert reloaded is not None
    assert reloaded.model_id == bundle.model_id
    assert len(list_trained_models(tmp_path)) == 1

    # Inference with target explicitly set to None must succeed and match native length (7000)
    w = wins[0]
    w_masked = SynchronisedWindow(
        subject_id=w.subject_id, window_idx=w.window_idx,
        start_sec=w.start_sec, end_sec=w.end_sec,
        ecg=None, ppg=w.ppg, acc=w.acc, fs=dict(w.fs), label=w.label,
    )
    res = reconstruct_window(w_masked, reloaded)
    assert res.provenance == "reconstructed"
    assert len(res.reconstructed_signal) == 7000

    # Evaluation helper masks target internally and compares against separate genuine reference
    _, ref_sig, metrics = evaluate_window_reconstruction(w, reloaded)
    assert len(ref_sig) == 7000
    assert np.isfinite(metrics.mae)
    assert np.isfinite(metrics.rmse)
    assert -1.0 <= metrics.pearson_r <= 1.0


def test_trained_wesad_models_exist_and_run() -> None:
    for tgt in ("ecg", "ppg", "acc"):
        b = load_reconstruction_bundle(tgt, "ridge_temporal_conv")
        assert b is not None, f"Expected trained {tgt.upper()} reconstruction model in experiments/models/"
        assert tgt not in b.input_modalities


def test_reliability_distinguishes_reconstructed_from_genuine() -> None:
    sqa = {
        "ecg": ModalityQualityReport("ecg", QualityStatus.UNAVAILABLE, 0.0, 1.0, ["Missing"]),
        "ppg": ModalityQualityReport("ppg", QualityStatus.GOOD, 0.9, 0.0, ["OK"]),
        "acc": ModalityQualityReport("acc", QualityStatus.GOOD, 0.9, 0.0, ["OK"]),
    }
    rel_good_recon = assess_reliability(
        quality_reports=sqa,
        policy=ReliabilityPolicy(min_reconstruction_r=0.20, allow_reconstructed_for_analysis=True),
        provenance_map={"ecg": "reconstructed"},
        reconstruction_metrics={"ecg": {"pearson_r": 0.55, "mae": 0.08}},
    )
    assert rel_good_recon.modality_provenance["ecg"] == ModalityProvenance.RECONSTRUCTED.value
    assert rel_good_recon.modality_provenance["ppg"] == ModalityProvenance.GENUINE.value
    assert rel_good_recon.outcome == ReliabilityOutcome.DEGRADED_ANALYSIS  # NEVER RELIABLE_ANALYSIS!
    assert rel_good_recon.reconstruction_suitable is True

    rel_poor_recon = assess_reliability(
        quality_reports=sqa,
        policy=ReliabilityPolicy(min_reconstruction_r=0.50, allow_reconstructed_for_analysis=True),
        provenance_map={"ecg": "reconstructed"},
        reconstruction_metrics={"ecg": {"pearson_r": 0.05, "mae": 0.25}},
    )
    assert rel_poor_recon.reconstruction_suitable is False


def test_simulator_module_importable() -> None:
    import dashboard.simulator  # noqa: F401


def test_corr_loss_and_calibrated_subject_model(tmp_path: Path) -> None:
    wins = _synthetic_windows(n_per_subj=6, subjects=("SA",))
    bundle = train_calibrated_subject_model(
        wins,
        target_modality="ecg",
        model_type="corr_loss_temporal_fir",
        train_fraction=0.70,
        gap_windows=1,
        common_fs=32.0,
        context_sec=0.3,
        lag_step=2,
        seed=42,
        save_dir=tmp_path,
    )
    assert bundle.cv_mode == "within_subject_calibration"
    assert bundle.train_subjects == ["SA"]
    assert "pearson_r" in bundle.overall_metrics
    reloaded = load_reconstruction_bundle(
        "ecg", "corr_loss_temporal_fir", models_dir=tmp_path, calibration_subject="SA"
    )
    assert reloaded is not None
    assert reloaded.model_id == bundle.model_id
    # On identical periodic synthetic ECG/PPG, correlation-loss model should reconstruct strongly
    assert bundle.overall_metrics["pearson_r"] > 0.5

