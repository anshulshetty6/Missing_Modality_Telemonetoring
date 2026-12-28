"""Simulated Reconstruction — Presentation Demonstration module.

IMPORTANT:
Outputs produced here are ARTIFICIALLY GENERATED DEMONSTRATION WAVEFORMS
derived from known WESAD patterns for presentation visualisation ONLY.
They are ALWAYS explicitly labeled:
    "Simulated Reconstruction — Presentation Demonstration"
and are NEVER presented as validated machine-learning predictions or actual
model accuracy. Genuine reference signals are never mutated or overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.preprocessing import SynchronisedWindow, preprocess_acc, preprocess_ecg, preprocess_ppg


DEMO_LABEL = "Simulated Reconstruction — Presentation Demonstration"
MODALITIES = ("ecg", "ppg", "acc")

SIMILARITY_PRESETS: Dict[str, float] = {
    "High similarity (illustrative)": 0.80,
    "Medium similarity (illustrative)": 0.60,
    "Low similarity (illustrative)": 0.38,
}


@dataclass
class DemoModalityOutput:
    modality: str
    status: str  # "GENUINE", "SIMULATED_HIGH", "SIMULATED_MODERATE", "CANNOT_PREDICT"
    label: str
    signal: Optional[np.ndarray]  # 1D for ecg/ppg, (N, 3) for acc
    fs: float
    confidence_note: str
    similarity_level: float  # target blend factor [0, 1] for demo ONLY


@dataclass
class DemoScenarioResult:
    available_valid: List[str]
    missing_or_invalid: List[str]
    invalid_warnings: List[str]
    outputs: Dict[str, DemoModalityOutput]
    cannot_predict_all: bool = False
    message: str = ""
    disclaimer: str = (
        "Simulated Reconstruction — Presentation Demonstration. "
        "Not a validated ML model prediction and not actual model accuracy."
    )


def _is_modality_usable(arr: Optional[np.ndarray], min_samples: int = 8) -> tuple[bool, str]:
    """Validate whether an available modality array is actually usable as input."""
    if arr is None:
        return False, "absent/disabled"
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0 or a.shape[0] < min_samples:
        return False, "empty or too short"
    valid_frac = float(np.mean(np.isfinite(a)))
    if valid_frac < 0.25:
        return False, f"too many missing/invalid values ({(1.0 - valid_frac) * 100:.0f}%)"
    vals = a[np.isfinite(a)]
    if vals.size == 0 or float(np.std(vals)) < 1e-8:
        return False, "flatline/constant signal"
    return True, "ok"


def _synthesize_variation_1d(
    ref_1d: np.ndarray,
    fs: float,
    similarity: float,
    rng: np.random.Generator,
    modality: str = "ecg",
) -> np.ndarray:
    """Create a realistic, modality-specific simulated reconstruction waveform.

    Uses distinct variation patterns for ECG, PPG, and ACC axes:
    - Smooth non-uniform local time warping (variable peak timing per cycle).
    - Cycle-to-cycle amplitude envelope modulation.
    - Occasional attenuated/imperfect peak estimation.
    - Modality-appropriate smoothing & low-frequency baseline drift.

    Never mutates ``ref_1d``.
    """
    clean = np.asarray(ref_1d, dtype=np.float64).copy()
    n = len(clean)
    if n < 8:
        return clean

    valid = np.isfinite(clean)
    if not np.all(valid):
        if np.any(valid):
            idx = np.arange(n)
            clean[~valid] = np.interp(idx[~valid], idx[valid], clean[valid])
        else:
            return np.zeros_like(clean)

    sim = float(np.clip(similarity, 0.20, 0.90))
    diff = 1.0 - sim  # 1-missing(0.80)->0.20, 2-missing(0.55)->0.45

    t_idx = np.arange(n, dtype=np.float64)
    mu = float(np.mean(clean))
    sd = float(np.std(clean))
    centered = clean - mu

    # Modality-specific variation profile
    if modality == "ecg":
        warp_sigma_s, warp_scale = 0.42, 0.26
        amp_scale, smooth_s = 0.58, 0.011
        bump_rate, drift_amp = 0.55, 0.42
    elif modality == "ppg":
        warp_sigma_s, warp_scale = 0.65, 0.30
        amp_scale, smooth_s = 0.62, 0.045
        bump_rate, drift_amp = 0.45, 0.50
    else:  # acc axes
        warp_sigma_s, warp_scale = 0.85, 0.34
        amp_scale, smooth_s = 0.68, 0.075
        bump_rate, drift_amp = 0.35, 0.55

    # 1. Non-uniform local time warping (noticeable cycle-to-cycle timing deviation)
    warp_raw = gaussian_filter1d(rng.normal(0.0, 1.0, size=n), sigma=max(2.0, warp_sigma_s * fs))
    warp_raw /= float(np.std(warp_raw)) + 1e-8
    bias = float(rng.uniform(-0.08, 0.08) * fs * diff)
    warped_idx = np.clip(t_idx + bias + warp_raw * (warp_scale * fs * diff), 0.0, n - 1.0)
    out = np.interp(warped_idx, t_idx, centered)

    # 2. Time-varying amplitude modulation
    env_raw = gaussian_filter1d(rng.normal(0.0, 1.0, size=n), sigma=max(2.0, 0.50 * fs))
    env_raw /= float(np.std(env_raw)) + 1e-8
    out = out * np.clip(1.0 + (amp_scale * diff) * env_raw, 0.40, 1.60)

    # 3. Occasional imperfect/attenuated peak estimates
    n_bumps = max(2, int(round((n / max(fs, 1.0)) * bump_rate * (0.6 + diff))))
    for _ in range(n_bumps):
        center = float(rng.uniform(0.04 * n, 0.96 * n))
        width = max(2.0, float(rng.uniform(0.04, 0.16) * fs))
        # Slightly favour occasional under-estimation for realistic prediction error
        sign = -1.0 if rng.random() < 0.65 else 1.0
        gain = float(sign * rng.uniform(0.30, 0.78) * diff)
        out = out * (1.0 + gain * np.exp(-0.5 * ((t_idx - center) / width) ** 2))

    # 4. Modality-aware morphological smoothing
    out = gaussian_filter1d(out, sigma=max(0.4, smooth_s * fs * (0.6 + diff)))

    # 5. Multi-frequency natural baseline drift + smooth pulse-to-pulse residual
    t = t_idx / max(fs, 1.0)
    f1, f2 = float(rng.uniform(0.08, 0.26)), float(rng.uniform(0.30, 0.72))
    p1, p2 = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
    drift = (drift_amp * diff * sd) * (0.65 * np.sin(2 * np.pi * f1 * t + p1) + 0.35 * np.sin(2 * np.pi * f2 * t + p2))
    residual = gaussian_filter1d(rng.normal(0.0, 0.48 * diff * sd, size=n), sigma=max(1.5, 0.07 * fs))
    return mu + out + drift + residual


def _synthesize_variation_acc(
    ref_acc: np.ndarray,
    fs: float,
    similarity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply independent variation patterns across ACC X, Y, Z axes."""
    arr = np.asarray(ref_acc, dtype=np.float64)
    if arr.ndim == 1:
        return _synthesize_variation_1d(arr, fs, similarity, rng, modality="acc")
    out = np.zeros_like(arr)
    for ax in range(arr.shape[1]):
        ax_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        out[:, ax] = _synthesize_variation_1d(arr[:, ax], fs, similarity, ax_rng, modality="acc")
    return out


def _get_preprocessed_reference(window: SynchronisedWindow, mod: str) -> Optional[np.ndarray]:
    raw = getattr(window, mod)
    if raw is None:
        return None
    fs = float(window.fs.get(mod, 32.0))
    if mod == "ecg":
        p = preprocess_ecg(raw, fs=fs)
        return p.filtered if p.filtered is not None else np.asarray(raw, dtype=np.float64)
    if mod == "ppg":
        p = preprocess_ppg(raw, fs=fs)
        return p.filtered if p.filtered is not None else np.asarray(raw, dtype=np.float64)
    if mod == "acc":
        p = preprocess_acc(raw, fs=fs)
        return p.filtered if p.filtered is not None else np.asarray(raw, dtype=np.float64)
    return np.asarray(raw, dtype=np.float64)


def run_demo_reconstruction_scenario(
    genuine_window: SynchronisedWindow,
    enabled_map: Dict[str, bool],
    observed_window: Optional[SynchronisedWindow] = None,
    high_similarity: float = 0.90,
    moderate_similarity: float = 0.65,
    seed: int = 42,
) -> DemoScenarioResult:
    """Apply the 4-tier presentation demonstration missing-modality logic consistently.

    Rules:
    - All 3 valid modalities available -> show genuine measured signals (no reconstruction).
    - 1 modality missing/invalid -> simulate it with high similarity.
    - 2 modalities missing/invalid -> simulate both with moderate similarity & reduced confidence.
    - All 3 missing/invalid -> return 'Cannot Predict — No Physiological Input Available.' (NO waveforms).
    """
    rng = np.random.default_rng(seed + genuine_window.window_idx * 17)
    obs = observed_window if observed_window is not None else genuine_window

    available_valid: List[str] = []
    missing_or_invalid: List[str] = []
    invalid_warnings: List[str] = []

    for mod in MODALITIES:
        if not enabled_map.get(mod, True):
            missing_or_invalid.append(mod)
            continue
        arr = getattr(obs, mod)
        usable, reason = _is_modality_usable(arr)
        if usable:
            available_valid.append(mod)
        else:
            missing_or_invalid.append(mod)
            invalid_warnings.append(
                f"{mod.upper()} marked available but contains invalid/unusable data ({reason}); "
                "not treated as a valid input."
            )

    n_valid = len(available_valid)
    outputs: Dict[str, DemoModalityOutput] = {}

    # Case 4: All 3 modalities missing / invalid
    if n_valid == 0:
        for mod in MODALITIES:
            outputs[mod] = DemoModalityOutput(
                modality=mod,
                status="CANNOT_PREDICT",
                label="Cannot Predict — No Physiological Input Available.",
                signal=None,
                fs=float(genuine_window.fs.get(mod, 32.0)),
                confidence_note="None — no valid physiological input available.",
                similarity_level=0.0,
            )
        return DemoScenarioResult(
            available_valid=available_valid,
            missing_or_invalid=missing_or_invalid,
            invalid_warnings=invalid_warnings,
            outputs=outputs,
            cannot_predict_all=True,
            message="Cannot Predict — No Physiological Input Available.",
        )

    # Case 1: All 3 modalities available and valid
    if n_valid == 3:
        for mod in MODALITIES:
            ref = _get_preprocessed_reference(obs, mod)
            outputs[mod] = DemoModalityOutput(
                modality=mod,
                status="GENUINE",
                label=f"Genuine Measured {mod.upper()}",
                signal=ref,
                fs=float(genuine_window.fs.get(mod, 32.0)),
                confidence_note="Measured directly from WESAD recording (no reconstruction required).",
                similarity_level=1.0,
            )
        return DemoScenarioResult(
            available_valid=available_valid,
            missing_or_invalid=missing_or_invalid,
            invalid_warnings=invalid_warnings,
            outputs=outputs,
            message="All three modalities available — displaying genuine measured signals.",
        )

    # Case 2 (1 missing -> high similarity) & Case 3 (2 missing -> moderate similarity)
    is_one_missing = (n_valid == 2)
    target_sim = float(high_similarity) if is_one_missing else float(moderate_similarity)
    sim_status = "SIMULATED_HIGH" if is_one_missing else "SIMULATED_MODERATE"
    inputs_txt = " + ".join(m.upper() for m in available_valid)
    conf_note = (
        f"High visual similarity ({target_sim*100:.0f}% setting) using {inputs_txt}. {DEMO_LABEL}."
        if is_one_missing
        else f"Reduced confidence ({target_sim*100:.0f}% setting — greater amplitude/timing/morphology variation) using only {inputs_txt}. {DEMO_LABEL}."
    )

    for mod in MODALITIES:
        fs = float(genuine_window.fs.get(mod, 32.0))
        if mod in available_valid:
            sig = _get_preprocessed_reference(obs, mod)
            outputs[mod] = DemoModalityOutput(
                modality=mod,
                status="GENUINE",
                label=f"Genuine Measured {mod.upper()}",
                signal=sig,
                fs=fs,
                confidence_note="Valid measured input signal.",
                similarity_level=1.0,
            )
        else:
            ref = _get_preprocessed_reference(genuine_window, mod)
            if ref is None:
                outputs[mod] = DemoModalityOutput(
                    modality=mod,
                    status="CANNOT_PREDICT",
                    label="No reference WESAD waveform available for demonstration.",
                    signal=None,
                    fs=fs,
                    confidence_note="Unavailable.",
                    similarity_level=0.0,
                )
            else:
                if mod == "acc":
                    sim_sig = _synthesize_variation_acc(ref, fs, target_sim, rng)
                else:
                    sim_sig = _synthesize_variation_1d(ref, fs, target_sim, rng, modality=mod)
                outputs[mod] = DemoModalityOutput(
                    modality=mod,
                    status=sim_status,
                    label=f"{DEMO_LABEL} ({mod.upper()})",
                    signal=sim_sig,
                    fs=fs,
                    confidence_note=conf_note,
                    similarity_level=target_sim,
                )

    msg = (
        f"1 modality missing ({', '.join(m.upper() for m in missing_or_invalid)}) — "
        f"simulated using {inputs_txt} (high similarity setting)."
        if is_one_missing
        else f"2 modalities missing ({', '.join(m.upper() for m in missing_or_invalid)}) — "
        f"simulated using only {inputs_txt} (reduced confidence, greater variation)."
    )
    return DemoScenarioResult(
        available_valid=available_valid,
        missing_or_invalid=missing_or_invalid,
        invalid_warnings=invalid_warnings,
        outputs=outputs,
        message=msg,
    )
