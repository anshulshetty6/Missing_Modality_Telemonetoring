"""Comprehensive tests for the PULSE research platform (data, ML, uncertainty, DB, dashboard)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.data_loader import (
    WESAD_SAMPLING_RATES,
    WESAD_SUBJECTS,
    discover_wesad_subjects,
    get_dataset_status,
    load_wesad_subject,
)
from src.evaluation import run_subject_independent_benchmark
from src.history_db import clear_history, fetch_history, log_event
from src.missing_modality import (
    DegradationType,
    ModalitySimulationConfig,
    SimulationConfig,
    simulate_missing_and_degradation,
)
from src.preprocessing import SynchronisedWindow, segment_multimodal_recording
from src.reliability import ReliabilityOutcome, ReliabilityPolicy, assess_reliability
from src.selective_prediction import (
    calibrate_abstention_threshold,
    evaluate_coverage_risk,
    selective_predict_window,
)
from src.signal_quality import ModalityQualityReport, QualityStatus, assess_window_quality
from src.uncertainty import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    predictive_entropy,
)


WESAD_ROOT = Path("data/raw/WESAD")


@pytest.mark.skipif(not WESAD_ROOT.exists(), reason="WESAD dataset not present")
def test_wesad_discovery_and_s2_loading() -> None:
    subjects = discover_wesad_subjects(WESAD_ROOT)
    assert subjects == WESAD_SUBJECTS
    assert len(subjects) == 15

    status = get_dataset_status("data/raw")
    assert status["wesad_available"] is True
    assert status["wesad_subject_count"] == 15

    rec = load_wesad_subject(WESAD_ROOT / "S2", acc_source="wrist", max_duration_sec=30.0)
    assert rec.subject_id == "S2"
    assert rec.fs["ecg"] == WESAD_SAMPLING_RATES["ecg"] == 700.0
    assert rec.fs["ppg"] == WESAD_SAMPLING_RATES["ppg"] == 64.0
    assert rec.fs["acc"] == WESAD_SAMPLING_RATES["acc_wrist"] == 32.0
    assert rec.fs["label"] == WESAD_SAMPLING_RATES["label"] == 700.0

    assert rec.ecg is not None and len(rec.ecg) == 30 * 700
    assert rec.ppg is not None and len(rec.ppg) == 30 * 64
    assert rec.acc is not None and rec.acc.shape == (30 * 32, 3)
    assert rec.labels is not None and len(rec.labels) == 30 * 700

    wins = segment_multimodal_recording(rec, window_sec=10.0, overlap=0.5, valid_labels=(0, 1, 2, 3, 4))
    assert len(wins) > 0


def test_simulation_reproducibility_and_immutability() -> None:
    t_ecg = np.arange(7000) / 700.0
    t_ppg = np.arange(640) / 64.0
    win = SynchronisedWindow(
        subject_id="S_TEST",
        window_idx=0,
        start_sec=0.0,
        end_sec=10.0,
        ecg=np.sin(2 * np.pi * 1.2 * t_ecg),
        ppg=np.sin(2 * np.pi * 1.2 * t_ppg),
        acc=np.ones((320, 3)) * 0.1,
        fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0},
        label=1,
    )
    ecg_orig_copy = win.ecg.copy()

    cfg = SimulationConfig(
        ecg=ModalitySimulationConfig(enabled=True, degradation=DegradationType.GAUSSIAN_NOISE, severity=0.6),
        ppg=ModalitySimulationConfig(enabled=False),
        acc=ModalitySimulationConfig(enabled=True, degradation=DegradationType.RANDOM_MISSING_SEGMENTS, severity=0.5),
        seed=123,
    )
    res1 = simulate_missing_and_degradation(win, cfg)
    res2 = simulate_missing_and_degradation(win, cfg)

    assert np.array_equal(win.ecg, ecg_orig_copy)  # original never mutated
    assert res1.window.ppg is None
    assert np.allclose(res1.window.ecg, res2.window.ecg, equal_nan=True)
    assert np.allclose(res1.window.acc, res2.window.acc, equal_nan=True)


def test_high_confidence_cannot_override_insufficient_evidence() -> None:
    sqa = {
        "ecg": ModalityQualityReport("ecg", QualityStatus.UNAVAILABLE, 0.0, 1.0, ["Missing"]),
        "ppg": ModalityQualityReport("ppg", QualityStatus.UNAVAILABLE, 0.0, 1.0, ["Missing"]),
        "acc": ModalityQualityReport("acc", QualityStatus.GOOD, 0.9, 0.0, ["OK"]),
    }
    high_conf_probs = np.array([0.99, 0.005, 0.005])
    decision = selective_predict_window(
        quality_reports=sqa,
        probabilities=high_conf_probs,
        classes=[1, 2, 3],
        policy=ReliabilityPolicy(require_cardiac_modality=True),
    )
    assert decision.abstained is True
    assert decision.predicted_label is None
    assert decision.reliability.outcome == ReliabilityOutcome.INSUFFICIENT_INFORMATION
    assert decision.reliability.prediction_permitted is False


def test_loso_benchmark_reproducibility_and_metrics() -> None:
    rng = np.random.default_rng(7)
    n_per_subj = 18
    subjects = ["S2", "S3", "S4"]
    X = rng.normal(size=(n_per_subj * len(subjects), 31))
    y = np.tile([1, 2, 3], n_per_subj * len(subjects) // 3)
    # Add weak class signal
    X[y == 2, :5] += 1.5
    X[y == 3, 10:15] -= 1.5
    groups = np.repeat(subjects, n_per_subj)

    b1 = run_subject_independent_benchmark(X, y, groups, backbone="random_forest", cv_mode="loso", seed=42)
    b2 = run_subject_independent_benchmark(X, y, groups, backbone="random_forest", cv_mode="loso", seed=42)

    assert b1["n_subjects"] == 3
    assert b1["n_samples"] == len(y)
    assert len(b1["subject_results"]) > 0
    m1 = b1["results"]["CompleteBaseline"]["Complete (ECG+PPG+ACC)"]
    m2 = b2["results"]["CompleteBaseline"]["Complete (ECG+PPG+ACC)"]
    assert m1["macro_f1"] == m2["macro_f1"]
    assert "per_class" in m1 and "1" in m1["per_class"]


def test_uncertainty_calibration_and_selective_risk() -> None:
    rng = np.random.default_rng(99)
    y = rng.choice([1, 2, 3], size=60)
    probs = rng.dirichlet([2.0, 2.0, 2.0], size=60)

    cal = compute_calibration_metrics(y, probs, [1, 2, 3])
    assert 0.0 <= cal.ece <= 1.0
    assert cal.brier_score >= 0.0

    temp = fit_temperature_scaler(y[:30], probs[:30], [1, 2, 3])
    assert 0.2 <= temp <= 5.0
    scaled = apply_temperature_scaling(probs[30:], temp)
    assert np.allclose(np.sum(scaled, axis=1), 1.0)

    ent = predictive_entropy(probs, normalise=True)
    assert np.all((ent >= 0.0) & (ent <= 1.0))

    curve = evaluate_coverage_risk(y, probs, [1, 2, 3])
    assert len(curve) == 14
    cal_thr = calibrate_abstention_threshold(y, probs, [1, 2, 3], target_risk=0.5)
    assert 0.30 <= cal_thr["threshold"] <= 0.95


def test_history_db_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "test_history.db"
    log_event(
        event_type="simulation",
        dataset_source="WESAD",
        subject_id="S2",
        missing_config={"scenario": "ECG completely missing"},
        quality_summary={"ecg": {"status": "UNAVAILABLE", "score": 0.0}},
        model_used="SQA + Reliability Engine",
        outcome="DEGRADED ANALYSIS",
        prediction="PERMITTED",
        metrics={"completeness": 0.667},
        db_path=db,
    )
    rows = fetch_history(limit=10, db_path=db)
    assert len(rows) == 1
    assert rows[0]["subject_id"] == "S2"
    clear_history(db_path=db)
    assert fetch_history(limit=10, db_path=db) == []


def test_dashboard_modules_and_presets_importable() -> None:
    import dashboard.components  # noqa: F401
    import dashboard.experiments  # noqa: F401
    import dashboard.history  # noqa: F401
    import dashboard.monitoring  # noqa: F401
    import dashboard.overview  # noqa: F401
    import dashboard.reliability_page  # noqa: F401
    import dashboard.simulator as sim_mod
    import dashboard.state  # noqa: F401
    import dashboard.theme  # noqa: F401
    import dashboard.uncertainty_page  # noqa: F401

    assert len(sim_mod.SIMULATOR_PRESETS) == 13
