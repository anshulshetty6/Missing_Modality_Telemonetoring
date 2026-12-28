# PULSE — Physiological Intelligence & Reliability Platform

**Missing-Modality Resilient Physiological Monitoring System with Reliability-Aware Decision Making**

> **Research Disclaimer:** PULSE is an academic research prototype designed to investigate physiological signal quality, missing-modality resilience, and reliability-aware selective prediction. It is **not** a clinically validated diagnostic or treatment system.

---

## Abstract

Multimodal wearable and telemonitoring systems frequently encounter missing channels, sensor dropouts, motion artifacts, and flatlines in real-world deployments. **PULSE** addresses this problem with **cross-modal physiological signal reconstruction** as its primary research contribution — reconstructing missing ECG (from PPG + ACC), PPG (from ECG + ACC), and ACC (from ECG + PPG) waveforms using subject-independently validated temporal models — paired with independent Signal Quality Assessment (SQA), an executable Failure Simulator, a provenance-aware Reliability Engine (distinguishing `GENUINE`, `DEGRADED`, `RECONSTRUCTED`, and `MISSING` signals), subject-independent Leave-One-Subject-Out (LOSO) ML comparisons (A/B/C/D), and calibrated uncertainty-aware selective prediction.

---

## Problem Statement & Research Objectives

- **Problem:** When chest ECG, wrist PPG/BVP, or wrist accelerometer streams drop out or degrade, naive multimodal classifiers can remain highly confident while making unreliable predictions.
- **Central Research Objective:** Investigate how multimodal physiological monitoring systems behave under missing and degraded sensor conditions, assess whether the remaining evidence is sufficient for dependable experimental analysis, and implement uncertainty-aware selective prediction with safe abstention.

---

## Dataset & Verified Modalities

PULSE operates on genuine **WESAD** (Wearable Stress and Affect Detection) recordings located in `data/raw/WESAD/` (kept outside Git).

- **Available Subjects:** 15 subjects (`S2`, `S3`, `S4`, `S5`, `S6`, `S7`, `S8`, `S9`, `S10`, `S11`, `S13`, `S14`, `S15`, `S16`, `S17`).
- **Sampling Frequencies (preserved unaltered):**

| Modality | Sensor Source | Sampling Frequency |
|---|---|---:|
| ECG | Chest RespiBAN | 700 Hz |
| PPG / BVP | Wrist Empatica E4 | 64 Hz |
| ACC (3-axis) | Wrist Empatica E4 | 32 Hz |
| Labels | WESAD Protocol | 700 Hz |

- **Label Scope for ML Experiments:** Includes `1` (Baseline), `2` (Stress), and `3` (Amusement); excludes `0` (Transient), `4` (Meditation), and undefined transitions.

---

## System Architecture

```mermaid
flowchart LR
    A[WESAD Raw Recordings<br/>ECG 700Hz, PPG 64Hz, ACC 32Hz] --> B[Synchronised Windowing<br/>& Independent Preprocessing]
    B --> C[Executable Failure Simulator<br/>13 Presets & 6 Degradation Modes]
    C --> D[Signal Quality Assessment<br/>SQI, Missingness, Flatline, Spectral]
    D --> E[Reliability Engine<br/>4 Outcomes & Evidence Policy]
    B --> F[Feature Extraction<br/>NaN-Preserving]
    F --> G[ML Laboratory<br/>LOSO / GroupKFold Benchmarks]
    G --> H[Trust & Uncertainty<br/>Calibration & Risk-Coverage]
    E --> H
    H --> I[Research Centre<br/>SQLite History, Comparison & Export]
```

### Core Modules (`src/`)

- `src/data_loader.py`: WESAD discovery (`discover_wesad_subjects`, `get_dataset_status`, `load_wesad_subject`) and optional BIDMC support.
- `src/preprocessing.py`: Modality-specific bandpass filtering and time-aligned windowing (`segment_multimodal_recording`).
- `src/signal_quality.py`: Independent heuristic SQA (`assess_window_quality`) returning `GOOD`, `DEGRADED`, or `UNAVAILABLE`.
- `src/missing_modality.py`: Non-mutating missing-modality and degradation simulation (`simulate_missing_and_degradation`).
- `src/feature_extraction.py`: Per-modality time-domain, HRV, and motion features with `np.nan` for missing modalities.
- `src/reliability.py`: Policy-driven reliability gating (`assess_reliability`) with outcomes `RELIABLE ANALYSIS`, `DEGRADED ANALYSIS`, `INSUFFICIENT INFORMATION`, and `SYSTEM UNAVAILABLE`.
- `src/model.py`: `CompleteMultimodalModel`, `ModalityDropoutModel`, `LateFusionModel` (Random Forest and Logistic Regression backbones).
- `src/evaluation.py`: Zero-leakage subject-independent CV (`run_subject_independent_benchmark`).
- `src/uncertainty.py`: Shannon entropy, ECE, Brier score, NLL, and validation-fitted temperature scaling.
- `src/selective_prediction.py`: Risk-coverage curves, abstention threshold calibration, and `selective_predict_window`.
- `src/history_db.py`: SQLite persistence (`experiments/results/history.db`).

---

## Methodology

1. **Signal-Quality Assessment:** Evaluates missing-sample ratio, 1-second flatline fraction, MAD-based discontinuities, saturation, and physiological band power ratios independently per modality.
2. **Missing-Modality Simulation:** Copies genuine windows and applies complete channel removal or six degradation modes (`gaussian_noise`, `amplitude_reduction`, `signal_dropout`, `flatline`, `random_missing_segments`, `invalid_corrupted`) with deterministic seeding.
3. **Reliability-Aware Decision Making:** Enforces minimum usable modalities, optional cardiac-modality requirement (ECG or PPG), minimum SQI, and minimum completeness before permitting inference.
4. **Subject-Independent ML & Uncertainty:** Evaluates models via LOSO / GroupKFold with train-only imputation and scaling, followed by held-out calibration and risk-coverage selective prediction.

---

## Installation & Execution

### 1. Environment Setup

```bash
cd Missing_Modality_Telemonetoring/Missing_modality
python -m venv ../.venv
# Windows PowerShell:
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the PULSE Platform

```bash
streamlit run app.py
```

### 3. Run the Test Suite

```bash
python -m pytest tests -v
```

---

## Dashboard Usage (7 Sections)

1. **Overview:** System command centre with dataset status, modality integrity cards, SQI/completeness charts, warnings, and recent history.
2. **Signal Explorer:** Synchronised inspection of genuine ECG (700 Hz), PPG (64 Hz), and ACC (32 Hz) waveforms with raw/filtered comparison, missing-region highlighting, statistics, and CSV export.
3. **Failure Simulator:** Configure 13 presets or custom per-sensor degradations, press **RUN SIMULATION** to execute the pipeline, compare before-and-after waveforms/SQI, and save or export results.
4. **Reliability Engine:** Inspect policy checklists, decision explanations, and configurable thresholds across the 4 reliability outcomes.
5. **ML Laboratory:** Run LOSO or GroupKFold benchmarks across complete, missing-modality, and degraded-signal conditions with confusion matrices, per-class metrics, and subject-wise results.
6. **Trust & Uncertainty:** Inspect held-out calibration (ECE, Brier, Reliability Diagram), temperature scaling, risk-coverage curves, and sample-level abstention decisions.
7. **Research Centre:** Browse SQLite experiment history, compare runs side-by-side, generate structured Markdown research reports, and export CSV/JSON artifacts.

---

## Limitations & Future Scope

- **Limitations:** Heuristic SQI and reliability thresholds are designed for academic experimentation and are not clinically calibrated. Feature extraction uses summary statistics rather than deep end-to-end representation learning.
- **Future Scope:** Learned cross-modal uncertainty estimation, conformal prediction for distribution-free coverage guarantees, and prospective validation on additional ambulatory datasets.

---

## Dataset Citation & Licensing

If you use WESAD in academic work, please cite:

> Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI 2018.

Refer to the original WESAD license terms for dataset usage restrictions. Raw WESAD files are excluded from version control via `.gitignore`.
