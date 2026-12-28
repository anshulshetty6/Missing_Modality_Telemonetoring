# Literature Review & Unified Reconstruction Architecture

This document summarises the four published cross-modal physiological reconstruction references studied for **PULSE** and explains which techniques are adopted in the **Unified Multimodal Physiological Reconstruction Engine** (`src/unified_engine.py`).

## 1. Published References

| # | Reference | Core Architecture | Key Loss / Alignment Technique | Relevance to PULSE |
|---|---|---|---|---|
| 1 | **PPG2ECGps** (*PMC10295332*) | 1D W-Net (stacked double U-Net) | Long windows (~8.2 s) eliminate explicit PAT/PTT alignment; composite loss `L = MAE + MSE + (1 - |r|)` | Directly motivates PULSE's **10 s windows** and **composite MSE + Huber + Pearson correlation loss** to prevent mean-prediction collapse. |
| 2 | **UNet-BiLSTM** (*Electronics 2024, 13(10), 1869*) | 1D U-Net + Bidirectional LSTM | Multi-scale local morphology combined with bidirectional long-range temporal context | Motivates PULSE's **symmetric temporal context window (±0.8 s)** covering both past and future beats around each sample. |
| 3 | **Transformed Attentional Neural Networks** (*IEEE Sensors Journal 2020, 10.1109/JSEN.2020.3000344*) | Sequence Transformer + Attention encoder-decoder | Offset/alignment handling + QRS-enhanced derivative loss focusing on sharp deflections | Motivates PULSE's **native-rate QRS energy envelope, instantaneous phase `(sin φ, cos φ)`, and derivative-loss term `MSE(Δŷ, Δy)`**. |
| 4 | **P2E-WGAN** (*ACM SAC 2021, khuongav*) | 1D U-Net generator + PatchGAN discriminator | Conditional adversarial + L1 waveform fidelity penalty | Motivates preserving sharp waveform boundaries and explicit **standard-deviation ratio (`std_pred / std_ref`)** auditing to catch blurry/collapsed outputs. |

## 2. Why a Unified Shared-Encoder Engine?

Rather than training three isolated pipelines, PULSE's `UnifiedReconstructionEngine` (`src/unified_engine.py`) uses:

- **Unified Masked-Modality Input:** All three modalities (`ECG: 6ch`, `PPG: 6ch`, `ACC: 5ch`) projected onto a common `32 Hz` grid with lagged context (`±0.8 s`), gated by an explicit **3-bit availability mask** `[m_ecg, m_ppg, m_acc]`. When a modality is missing, its channels are strictly zeroed and its mask bit is set to `0`.
- **Shared Latent Encoder:** A two-layer residual-free `tanh` bottleneck encoder learns a single physiological representation shared across all missing-modality tasks (`PPG+ACC → ECG`, `ECG+ACC → PPG`, `ECG+PPG → ACC`).
- **Modality-Aware Reconstruction Heads:** Three lightweight output heads (`ecg`, `ppg`, `acc`) map the shared latent vector back to each target modality at its native sampling frequency (`700 Hz`, `64 Hz`, `32 Hz`).
- **Composite Loss:**
  $$\mathcal{L} = 0.40 \cdot \text{MSE} + 0.25 \cdot \text{Huber}_\delta + 0.30 \cdot (1 - r) + 0.15 \cdot \text{MSE}(\Delta \hat{y}, \Delta y)$$
- **Strict Evaluation Discipline:** No target leakage (target modality is masked before the encoder ever sees input), subject-independent train/validation/test splits (`S2–S11` train/val, `S13–S17` strictly held-out test), and zero artificial post-hoc amplitude scaling.

## 3. Limitations vs. Published GPU Deep-Learning Models

Published results on MIMIC-III/clinical datasets often use GPU-trained deep 1D CNN/GAN/BiLSTM architectures or **subject-specific** training (`PPG2ECGps`). PULSE runs reproducibly on CPU with **zero-shot cross-subject generalisation** on ambulatory WESAD recordings (chest RespiBAN vs. wrist Empatica E4 with subject-varying PTT and motion artifacts). Therefore, published clinical correlation values are **not** assumed or claimed here; all PULSE metrics are measured directly on held-out WESAD subjects.
