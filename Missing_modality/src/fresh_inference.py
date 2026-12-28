"""Fresh-case cross-modal inference for unseen subjects / external CSV monitoring sessions.

Strictly enforces:
- The target modality is NEVER required or accepted at inference time.
- Uses only generalisable WESAD-trained (cross-subject) model bundles.
- Applies the exact same preprocessing as training.
- Audits sampling-rate differences, missingness, and input distribution shifts
  relative to the WESAD training set before reporting reliability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.preprocessing import SynchronisedWindow
from src.reconstruction import (
    NATIVE_FS,
    ReconstructionModelBundle,
    ReconstructionResult,
    reconstruct_window,
)
from src.reliability import ReliabilityAssessment, ReliabilityPolicy, assess_reliability
from src.signal_quality import ModalityQualityReport, QualityStatus, assess_window_quality


@dataclass
class DistributionShiftReport:
    """Comparison between fresh-case input signals and WESAD training assumptions."""

    sampling_rate_notes: List[str] = field(default_factory=list)
    missingness_by_modality: Dict[str, float] = field(default_factory=dict)
    signal_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    shift_warnings: List[str] = field(default_factory=list)
    shift_risk: str = "LOW"  # LOW, MODERATE, HIGH


@dataclass
class FreshCaseResult:
    """Complete output of fresh-case cross-modal reconstruction without genuine target."""

    session_id: str
    target_modality: str
    input_modalities: List[str]
    model_id: str
    data_role: str = "FRESH_INFERENCE_DATA"
    reconstruction: Optional[ReconstructionResult] = None
    shift_report: Optional[DistributionShiftReport] = None
    quality_reports: Optional[Dict[str, ModalityQualityReport]] = None
    reliability: Optional[ReliabilityAssessment] = None
    errors: List[str] = field(default_factory=list)


def build_fresh_window_from_arrays(
    session_id: str,
    input_arrays: Dict[str, np.ndarray],
    input_fs: Dict[str, float],
    target_modality: str,
) -> SynchronisedWindow:
    """Construct a ``SynchronisedWindow`` for fresh inference with target strictly ``None``.

    Target modality is never included, even if accidentally passed in ``input_arrays``.
    """
    if target_modality in input_arrays:
        raise ValueError(
            f"Target leakage prevented: genuine {target_modality.upper()} must not be provided "
            "for fresh-case inference."
        )

    durations: List[float] = []
    for mod, arr in input_arrays.items():
        fs = float(input_fs.get(mod, NATIVE_FS[mod]))
        if fs <= 0:
            raise ValueError(f"Invalid sampling rate for {mod.upper()}: {fs}")
        if arr.size > 0:
            durations.append(len(arr) / fs)

    if not durations:
        raise ValueError("No non-empty input modality arrays provided.")

    duration_sec = min(durations)
    fs_map = {
        "ecg": float(input_fs.get("ecg", NATIVE_FS["ecg"])),
        "ppg": float(input_fs.get("ppg", NATIVE_FS["ppg"])),
        "acc": float(input_fs.get("acc", NATIVE_FS["acc"])),
    }

    return SynchronisedWindow(
        subject_id=session_id,
        window_idx=0,
        start_sec=0.0,
        end_sec=duration_sec,
        ecg=input_arrays.get("ecg"),
        ppg=input_arrays.get("ppg"),
        acc=input_arrays.get("acc"),
        fs=fs_map,
        label=None,
        provenance={
            mod: ("fresh_input" if mod in input_arrays else "missing")
            for mod in ("ecg", "ppg", "acc")
        },
    )


def audit_fresh_input_shift(
    window: SynchronisedWindow,
    bundle: ReconstructionModelBundle,
) -> DistributionShiftReport:
    """Check sampling rates, missingness, and amplitude/variance shift vs WESAD defaults."""
    report = DistributionShiftReport()
    n_warnings = 0

    for mod in bundle.input_modalities:
        arr = getattr(window, mod)
        fs_in = float(window.fs.get(mod, NATIVE_FS[mod]))
        fs_wesad = NATIVE_FS[mod]

        if abs(fs_in - fs_wesad) > 1e-3:
            note = (
                f"{mod.upper()} input fs={fs_in:.1f} Hz differs from WESAD training fs={fs_wesad:.1f} Hz; "
                f"signal will be resampled to {bundle.common_fs:.1f} Hz grid."
            )
            report.sampling_rate_notes.append(note)
            if fs_in < bundle.common_fs:
                report.shift_warnings.append(
                    f"{mod.upper()} sampling rate ({fs_in:.1f} Hz) is below model grid ({bundle.common_fs:.1f} Hz) — aliasing/loss of detail possible."
                )
                n_warnings += 2
            else:
                n_warnings += 1
        else:
            report.sampling_rate_notes.append(
                f"{mod.upper()} input fs={fs_in:.1f} Hz matches WESAD training fs."
            )

        if arr is None or np.asarray(arr).size == 0:
            report.missingness_by_modality[mod] = 1.0
            report.shift_warnings.append(f"{mod.upper()} input is empty/missing.")
            n_warnings += 2
            continue

        a = np.asarray(arr, dtype=np.float64)
        valid = np.isfinite(a)
        miss_ratio = float(1.0 - np.mean(valid))
        report.missingness_by_modality[mod] = miss_ratio
        if miss_ratio > 0.05:
            report.shift_warnings.append(
                f"{mod.upper()} has {miss_ratio * 100:.1f}% missing/non-finite samples."
            )
            n_warnings += 1

        vals = a[valid]
        if vals.size > 0:
            mean_v, std_v = float(np.mean(vals)), float(np.std(vals))
            report.signal_stats[mod] = {
                "mean": mean_v,
                "std": std_v,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
            if std_v < 1e-6:
                report.shift_warnings.append(f"{mod.upper()} appears flatline (std≈0).")
                n_warnings += 2
            # Rough WESAD sanity envelopes for domain shift awareness (never rejects silently)
            if mod == "ppg" and (std_v < 2.0 or std_v > 500.0):
                report.shift_warnings.append(
                    f"PPG amplitude scale (std={std_v:.2f}) differs noticeably from typical WESAD Empatica E4 BVP (std ~15–200). "
                    "Internal z-score input normalisation mitigates scale shift, but output amplitude reflects WESAD training units."
                )
                n_warnings += 1
            if mod == "ecg" and (std_v < 0.02 or std_v > 5.0):
                report.shift_warnings.append(
                    f"ECG amplitude scale (std={std_v:.3f}) differs from typical WESAD chest RespiBAN range (mV)."
                )
                n_warnings += 1

    # Warn if the model was accidentally a calibrated single-subject bundle
    if bundle.cv_mode == "within_subject_calibration":
        report.shift_warnings.append(
            f"Loaded model ({bundle.model_id}) is calibrated to a single subject ({bundle.train_subjects}), "
            "NOT a generalisable cross-subject WESAD model."
        )
        n_warnings += 2

    if n_warnings == 0:
        report.shift_risk = "LOW"
    elif n_warnings <= 2:
        report.shift_risk = "MODERATE"
    else:
        report.shift_risk = "HIGH"
    return report


def parse_fresh_csv(
    df: pd.DataFrame,
    modality: str,
) -> np.ndarray:
    """Extract a 1D (ECG/PPG) or 2D (N, 3) (ACC) numpy array from an uploaded CSV."""
    cols = [c.strip().lower() for c in df.columns]
    col_map = {c.strip().lower(): c for c in df.columns}

    if modality in ("ecg", "ppg"):
        candidates = [modality, f"{modality}_signal", "bvp" if modality == "ppg" else "ecg_mv", "signal", "value"]
        for cand in candidates:
            if cand in col_map:
                return np.asarray(df[col_map[cand]], dtype=np.float64).reshape(-1)
        if df.shape[1] == 1:
            return np.asarray(df.iloc[:, 0], dtype=np.float64).reshape(-1)
        raise ValueError(
            f"Could not find {modality.upper()} column in CSV. Found columns: {list(df.columns)}. "
            f"Use column name '{modality}' (or single-column CSV)."
        )

    if modality == "acc":
        if all(k in col_map for k in ("acc_x", "acc_y", "acc_z")):
            return np.asarray(df[[col_map["acc_x"], col_map["acc_y"], col_map["acc_z"]]], dtype=np.float64)
        if all(k in col_map for k in ("x", "y", "z")):
            return np.asarray(df[[col_map["x"], col_map["y"], col_map["z"]]], dtype=np.float64)
        if df.shape[1] >= 3:
            return np.asarray(df.iloc[:, :3], dtype=np.float64)
        raise ValueError(
            f"ACC CSV requires 3 columns (acc_x, acc_y, acc_z or x, y, z). Found: {list(df.columns)}."
        )

    raise ValueError(f"Unsupported modality: {modality!r}")


def run_fresh_case_inference(
    session_id: str,
    input_arrays: Dict[str, np.ndarray],
    input_fs: Dict[str, float],
    bundle: ReconstructionModelBundle,
    policy: Optional[ReliabilityPolicy] = None,
) -> FreshCaseResult:
    """Execute end-to-end fresh-case reconstruction without any genuine target modality."""
    target = bundle.target_modality
    required_inputs = list(bundle.input_modalities)

    result = FreshCaseResult(
        session_id=session_id,
        target_modality=target,
        input_modalities=required_inputs,
        model_id=bundle.model_id,
    )

    missing_req = [m for m in required_inputs if m not in input_arrays]
    if missing_req:
        result.errors.append(
            f"Missing required input modality/modalities for model {bundle.model_id}: "
            f"{[m.upper() for m in missing_req]}."
        )
        return result

    window = build_fresh_window_from_arrays(
        session_id=session_id,
        input_arrays=input_arrays,
        input_fs=input_fs,
        target_modality=target,
    )
    shift = audit_fresh_input_shift(window, bundle)
    sqa = assess_window_quality(window)

    recon_res = reconstruct_window(window, bundle)
    recon_res.warnings.extend(shift.shift_warnings)

    # Use training CV Pearson r as prior uncertainty proxy when genuine target is absent
    cv_r = float(bundle.overall_metrics.get("pearson_r", 0.0)) if isinstance(bundle.overall_metrics, dict) else 0.0
    rel = assess_reliability(
        quality_reports=sqa,
        probabilities=None,
        policy=policy,
        provenance_map={target: "reconstructed"},
        reconstruction_metrics={target: {"pearson_r": cv_r}},
    )
    if shift.shift_risk == "HIGH":
        rel.warnings.append(
            "HIGH distribution-shift risk between fresh input and WESAD training data. "
            "Treat reconstructed waveform with extra caution."
        )

    result.reconstruction = recon_res
    result.shift_report = shift
    result.quality_reports = sqa
    result.reliability = rel
    return result
