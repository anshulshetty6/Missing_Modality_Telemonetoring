"""Unified Intelligent Physiological Reconstruction Engine (PULSE).

Implements a single shared multimodal masked-modality encoder with three
modality-aware reconstruction heads (ECG, PPG, ACC), trained jointly on WESAD
using a literature-inspired composite waveform loss:

    L = w_mse * MSE + w_huber * Huber(delta) + w_corr * (1 - Pearson_r)
        + w_deriv * MSE(diff(y_hat), diff(y))

References informing this design (see docs/literature_review.md):
- PPG2ECGps (PMC10295332): long windows + MAE/MSE/(1-|r|) composite loss.
- UNet-BiLSTM (Electronics 2024): symmetric past/future temporal context.
- Transformed Attentional NN (IEEE Sensors J. 2020): QRS-enhanced derivative loss.
- P2E-WGAN (ACM SAC 2021): L1 fidelity & anti-collapse variance monitoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.preprocessing import SynchronisedWindow, preprocess_acc, preprocess_ecg, preprocess_ppg
from src.reconstruction import (
    DEFAULT_INPUTS,
    DEFAULT_MODELS_DIR,
    MODALITIES,
    NATIVE_FS,
    ReconstructionMetrics,
    ReconstructionResult,
    _build_temporal_design_matrix,
    _extract_modality_channels_on_grid,
    _extract_target_on_grid,
    _resample_1d,
    _safe_interp_1d,
    compute_reconstruction_metrics,
)


UNIFIED_MODEL_FILENAME = "pulse_unified_engine.joblib"
UNIFIED_META_FILENAME = "pulse_unified_engine.json"

MODALITY_ORDER = ("ecg", "ppg", "acc")


@dataclass
class UnifiedEngineBundle:
    """Persisted artifact for the Unified Multimodal Reconstruction Engine."""

    engine_id: str
    common_fs: float
    context_sec: float
    lag_step: int
    hidden_dim: int
    mod_dims: Dict[str, int]  # lagged feature width per modality
    scalers_x: Dict[str, StandardScaler]
    y_means: Dict[str, float]
    y_stds: Dict[str, float]
    # Shared encoder weights: (in_dim, hidden_dim) + (hidden_dim,)
    w_enc1: np.ndarray
    b_enc1: np.ndarray
    w_enc2: np.ndarray
    b_enc2: np.ndarray
    # Modality-aware reconstruction heads: (hidden_dim, 1) + (1,)
    head_w: Dict[str, np.ndarray]
    head_b: Dict[str, float]
    # Provenance & training diagnostics
    train_subjects: List[str]
    val_subjects: List[str]
    seed: int
    timestamp_utc: str
    loss_history: Dict[str, List[float]]
    val_metrics_by_target: Dict[str, Dict[str, Any]]
    config: Dict[str, Any] = field(default_factory=dict)


def _huber_loss_and_grad(resid: np.ndarray, delta: float = 1.0) -> Tuple[float, np.ndarray]:
    abs_r = np.abs(resid)
    quad = abs_r <= delta
    loss_arr = np.where(quad, 0.5 * (resid ** 2), delta * (abs_r - 0.5 * delta))
    grad = np.where(quad, resid, delta * np.sign(resid)) / max(len(resid), 1)
    return float(np.mean(loss_arr)), grad


def _composite_loss_and_grad(
    y_hat: np.ndarray,
    y_true: np.ndarray,
    w_mse: float = 0.40,
    w_huber: float = 0.25,
    w_corr: float = 0.30,
    w_deriv: float = 0.15,
) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Compute composite waveform loss and exact gradient dL/dy_hat."""
    n = len(y_true)
    yh = y_hat.reshape(-1)
    yt = y_true.reshape(-1)
    resid = yh - yt

    # 1. MSE
    mse = float(np.mean(resid ** 2))
    g_mse = (2.0 / n) * resid

    # 2. Huber
    hub, g_hub = _huber_loss_and_grad(resid, delta=1.0)

    # 3. Pearson correlation loss: 1 - r
    yt_c = yt - float(np.mean(yt))
    yh_c = yh - float(np.mean(yh))
    yt_norm = float(np.sqrt(np.sum(yt_c ** 2)) + 1e-12)
    yh_norm = float(np.sqrt(np.sum(yh_c ** 2) + 1e-8))
    r = float(np.sum(yh_c * yt_c) / (yh_norm * yt_norm))
    corr_loss = 1.0 - r
    g_corr = -((yt_c / (yh_norm * yt_norm)) - (r * yh_c / (yh_norm ** 2)))

    # 4. Derivative loss: MSE(diff(yh), diff(yt))
    deriv_loss = 0.0
    g_deriv = np.zeros_like(yh)
    if n >= 3:
        dyh = np.diff(yh)
        dyt = np.diff(yt)
        dres = dyh - dyt
        deriv_loss = float(np.mean(dres ** 2))
        coeff = 2.0 / (n - 1)
        g_deriv[:-1] -= coeff * dres
        g_deriv[1:] += coeff * dres

    total = w_mse * mse + w_huber * hub + w_corr * corr_loss + w_deriv * deriv_loss
    grad = w_mse * g_mse + w_huber * g_hub + w_corr * g_corr + w_deriv * g_deriv
    parts = {"mse": mse, "huber": hub, "corr": corr_loss, "deriv": deriv_loss, "r": r}
    return float(total), grad.reshape(-1, 1), parts


def _window_to_all_modality_matrices(
    window: SynchronisedWindow,
    common_fs: float,
    context_sec: float,
    lag_step: int,
    include_target: Optional[str] = None,
) -> Tuple[Dict[str, Optional[np.ndarray]], int]:
    """Extract lagged feature matrices per available modality."""
    dur_sec = max(0.1, float(window.end_sec - window.start_sec))
    target_len = max(8, int(round(dur_sec * common_fs)))
    half_win = max(1, int(round(context_sec * common_fs)))

    out: Dict[str, Optional[np.ndarray]] = {}
    for mod in MODALITY_ORDER:
        if include_target is not None and mod == include_target:
            out[mod] = None
            continue
        ch = _extract_modality_channels_on_grid(window, mod, common_fs, target_len)
        if ch is None:
            out[mod] = None
        else:
            out[mod] = _build_temporal_design_matrix(ch, half_win=half_win, lag_step=lag_step)
    return out, target_len


def _assemble_masked_input(
    mod_feats_scaled: Dict[str, Optional[np.ndarray]],
    mod_dims: Dict[str, int],
    masked_mod: str,
    n_rows: int,
) -> np.ndarray:
    """Concatenate [ecg, ppg, acc, mask_bits] with ``masked_mod`` strictly zeroed and mask=0."""
    blocks = []
    mask_vec = np.zeros((n_rows, len(MODALITY_ORDER)), dtype=np.float64)
    for idx, mod in enumerate(MODALITY_ORDER):
        arr = mod_feats_scaled.get(mod)
        if mod == masked_mod or arr is None:
            blocks.append(np.zeros((n_rows, mod_dims[mod]), dtype=np.float64))
            mask_vec[:, idx] = 0.0
        else:
            blocks.append(arr)
            mask_vec[:, idx] = 1.0
    blocks.append(mask_vec)
    return np.hstack(blocks)


def _forward(
    X: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    hw: np.ndarray,
    hb: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z1 = X @ w1 + b1
    h1 = np.tanh(z1)
    z2 = h1 @ w2 + b2
    h2 = np.tanh(z2)
    y_hat = h2 @ hw + hb
    return h1, h2, y_hat


def save_unified_engine(
    bundle: UnifiedEngineBundle,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> Path:
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / UNIFIED_MODEL_FILENAME
    joblib.dump(bundle, path)
    meta = {
        "engine_id": bundle.engine_id,
        "common_fs": bundle.common_fs,
        "context_sec": bundle.context_sec,
        "lag_step": bundle.lag_step,
        "hidden_dim": bundle.hidden_dim,
        "train_subjects": bundle.train_subjects,
        "val_subjects": bundle.val_subjects,
        "seed": bundle.seed,
        "timestamp_utc": bundle.timestamp_utc,
        "val_metrics_by_target": bundle.val_metrics_by_target,
        "config": bundle.config,
    }
    (out_dir / UNIFIED_META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_unified_engine(
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> Optional[UnifiedEngineBundle]:
    path = Path(models_dir) / UNIFIED_MODEL_FILENAME
    if not path.is_file():
        return None
    return joblib.load(path)


def train_unified_engine(
    windows: Sequence[SynchronisedWindow],
    val_subjects: Sequence[str],
    common_fs: float = 32.0,
    context_sec: float = 0.8,
    lag_step: int = 4,
    hidden_dim: int = 96,
    epochs: int = 18,
    batch_size: int = 1024,
    lr: float = 3e-3,
    l2_reg: float = 1e-4,
    patience: int = 5,
    seed: int = 42,
    max_train_samples: int = 48000,
    save_dir: Optional[Path | str] = DEFAULT_MODELS_DIR,
) -> UnifiedEngineBundle:
    """Train the unified shared-encoder masked-modality reconstruction engine.

    Uses strict subject-level train/val separation and fits all scalers on
    training subjects only. Every epoch trains jointly across all three
    masked-modality tasks:
      - PPG + ACC -> ECG
      - ECG + ACC -> PPG
      - ECG + PPG -> ACC
    """
    rng = np.random.default_rng(seed)
    val_set = set(str(s) for s in val_subjects)

    tr_mods: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITY_ORDER}
    tr_tgts: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITY_ORDER}
    va_mods: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITY_ORDER}
    va_tgts: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITY_ORDER}
    train_subjs_seen = set()
    val_subjs_seen = set()

    for w in windows:
        if w.ecg is None or w.ppg is None or w.acc is None:
            continue
        mats, t_len = _window_to_all_modality_matrices(w, common_fs, context_sec, lag_step)
        if any(mats[m] is None for m in MODALITY_ORDER):
            continue
        ys = {m: _extract_target_on_grid(w, m, common_fs, t_len) for m in MODALITY_ORDER}
        if any(ys[m] is None or len(ys[m]) != t_len for m in MODALITY_ORDER):
            continue
        is_val = str(w.subject_id) in val_set
        for m in MODALITY_ORDER:
            ym = _safe_interp_1d(ys[m])  # type: ignore[arg-type]
            if is_val:
                va_mods[m].append(mats[m])  # type: ignore[arg-type]
                va_tgts[m].append(ym)
            else:
                tr_mods[m].append(mats[m])  # type: ignore[arg-type]
                tr_tgts[m].append(ym)
        if is_val:
            val_subjs_seen.add(str(w.subject_id))
        else:
            train_subjs_seen.add(str(w.subject_id))

    if not tr_mods["ecg"] or not va_mods["ecg"]:
        raise ValueError("Both training and validation subject splits must contain complete multimodal windows.")

    X_tr_raw = {m: np.vstack(tr_mods[m]) for m in MODALITY_ORDER}
    y_tr_raw = {m: np.concatenate(tr_tgts[m]) for m in MODALITY_ORDER}
    X_va_raw = {m: np.vstack(va_mods[m]) for m in MODALITY_ORDER}
    y_va_raw = {m: np.concatenate(va_tgts[m]) for m in MODALITY_ORDER}

    # Subsample deterministically if huge (keeping contiguous temporal blocks for derivative loss)
    n_tr_total = len(y_tr_raw["ecg"])
    if n_tr_total > max_train_samples:
        keep_n = max_train_samples
        X_tr_raw = {m: X_tr_raw[m][:keep_n] for m in MODALITY_ORDER}
        y_tr_raw = {m: y_tr_raw[m][:keep_n] for m in MODALITY_ORDER}
        n_tr_total = keep_n

    # Fit scalers strictly on training subjects
    scalers_x: Dict[str, StandardScaler] = {}
    X_tr_s: Dict[str, np.ndarray] = {}
    X_va_s: Dict[str, np.ndarray] = {}
    y_means: Dict[str, float] = {}
    y_stds: Dict[str, float] = {}
    y_tr_s: Dict[str, np.ndarray] = {}
    y_va_s: Dict[str, np.ndarray] = {}
    mod_dims: Dict[str, int] = {}

    for m in MODALITY_ORDER:
        sc = StandardScaler()
        X_tr_s[m] = sc.fit_transform(X_tr_raw[m])
        X_va_s[m] = sc.transform(X_va_raw[m])
        scalers_x[m] = sc
        mod_dims[m] = int(X_tr_s[m].shape[1])

        ym = float(np.mean(y_tr_raw[m]))
        ysd = float(np.std(y_tr_raw[m]) + 1e-8)
        y_means[m] = ym
        y_stds[m] = ysd
        y_tr_s[m] = (y_tr_raw[m] - ym) / ysd
        y_va_s[m] = (y_va_raw[m] - ym) / ysd

    in_dim = sum(mod_dims.values()) + len(MODALITY_ORDER)
    n_va_total = len(y_va_raw["ecg"])

    # Xavier initialisation
    w1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim))
    b2 = np.zeros(hidden_dim, dtype=np.float64)
    head_w = {m: rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 1)) for m in MODALITY_ORDER}
    head_b = {m: 0.0 for m in MODALITY_ORDER}

    # Adam state
    params: List[np.ndarray] = [w1, b1, w2, b2]
    for m in MODALITY_ORDER:
        params.append(head_w[m])
        params.append(np.array([head_b[m]], dtype=np.float64))
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step_t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-assemble validation masked inputs for fast per-epoch checks
    X_va_masked = {
        m: _assemble_masked_input(X_va_s, mod_dims, m, n_va_total) for m in MODALITY_ORDER
    }

    best_val_loss = float("inf")
    best_snapshot: Optional[Dict[str, Any]] = None
    no_improve = 0
    loss_history: Dict[str, List[float]] = {"train": [], "val": []}

    # Build contiguous block starts so derivative loss inside each batch is physically valid
    block_starts = list(range(0, n_tr_total - batch_size + 1, batch_size))
    if not block_starts:
        block_starts = [0]

    for epoch in range(epochs):
        rng.shuffle(block_starts)
        ep_tr_losses: List[float] = []

        for bs in block_starts:
            be = min(n_tr_total, bs + batch_size)
            bn = be - bs
            if bn < 16:
                continue

            slice_tr = {m: X_tr_s[m][bs:be] for m in MODALITY_ORDER}
            grads = [np.zeros_like(p) for p in params]
            batch_loss = 0.0

            # Jointly accumulate gradients across all 3 masked-modality tasks
            for t_idx, tgt in enumerate(MODALITY_ORDER):
                Xm = _assemble_masked_input(slice_tr, mod_dims, tgt, bn)
                yt = y_tr_s[tgt][bs:be]
                hw = params[4 + 2 * t_idx]
                hb = float(params[4 + 2 * t_idx + 1][0])

                h1, h2, yh = _forward(Xm, params[0], params[1], params[2], params[3], hw, hb)
                task_loss, dyh, _ = _composite_loss_and_grad(yh, yt)
                batch_loss += task_loss / len(MODALITY_ORDER)

                scale_task = 1.0 / len(MODALITY_ORDER)
                dyh_s = dyh * scale_task

                # Head grads
                grads[4 + 2 * t_idx] += h2.T @ dyh_s + l2_reg * hw
                grads[4 + 2 * t_idx + 1][0] += float(np.sum(dyh_s))

                # Shared encoder layer 2
                dh2 = dyh_s @ hw.T
                dz2 = dh2 * (1.0 - h2 ** 2)
                grads[2] += h1.T @ dz2 + l2_reg * params[2]
                grads[3] += np.sum(dz2, axis=0)

                # Shared encoder layer 1
                dh1 = dz2 @ params[2].T
                dz1 = dh1 * (1.0 - h1 ** 2)
                grads[0] += Xm.T @ dz1 + l2_reg * params[0]
                grads[1] += np.sum(dz1, axis=0)

            # Gradient clipping for stability
            for g in grads:
                np.clip(g, -5.0, 5.0, out=g)

            step_t += 1
            for pi in range(len(params)):
                m_adam[pi] = beta1 * m_adam[pi] + (1.0 - beta1) * grads[pi]
                v_adam[pi] = beta2 * v_adam[pi] + (1.0 - beta2) * (grads[pi] ** 2)
                m_hat = m_adam[pi] / (1.0 - beta1 ** step_t)
                v_hat = v_adam[pi] / (1.0 - beta2 ** step_t)
                params[pi] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            ep_tr_losses.append(batch_loss)

        # Validation pass across all 3 tasks
        val_task_losses = []
        for t_idx, tgt in enumerate(MODALITY_ORDER):
            hw = params[4 + 2 * t_idx]
            hb = float(params[4 + 2 * t_idx + 1][0])
            _, _, yh_v = _forward(X_va_masked[tgt], params[0], params[1], params[2], params[3], hw, hb)
            vl, _, _ = _composite_loss_and_grad(yh_v, y_va_s[tgt])
            val_task_losses.append(vl)

        ep_tr = float(np.mean(ep_tr_losses)) if ep_tr_losses else float("nan")
        ep_va = float(np.mean(val_task_losses))
        loss_history["train"].append(round(ep_tr, 5))
        loss_history["val"].append(round(ep_va, 5))

        if ep_va < best_val_loss - 1e-4:
            best_val_loss = ep_va
            no_improve = 0
            best_snapshot = {
                "w1": params[0].copy(),
                "b1": params[1].copy(),
                "w2": params[2].copy(),
                "b2": params[3].copy(),
                "head_w": {m: params[4 + 2 * i].copy() for i, m in enumerate(MODALITY_ORDER)},
                "head_b": {m: float(params[4 + 2 * i + 1][0]) for i, m in enumerate(MODALITY_ORDER)},
            }
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_snapshot is None:
        best_snapshot = {
            "w1": params[0].copy(),
            "b1": params[1].copy(),
            "w2": params[2].copy(),
            "b2": params[3].copy(),
            "head_w": {m: params[4 + 2 * i].copy() for i, m in enumerate(MODALITY_ORDER)},
            "head_b": {m: float(params[4 + 2 * i + 1][0]) for i, m in enumerate(MODALITY_ORDER)},
        }

    # Evaluate best checkpoint on validation split
    val_metrics_by_target: Dict[str, Dict[str, Any]] = {}
    for tgt in MODALITY_ORDER:
        _, _, yh_v_s = _forward(
            X_va_masked[tgt],
            best_snapshot["w1"],
            best_snapshot["b1"],
            best_snapshot["w2"],
            best_snapshot["b2"],
            best_snapshot["head_w"][tgt],
            best_snapshot["head_b"][tgt],
        )
        yh_v = yh_v_s.reshape(-1) * y_stds[tgt] + y_means[tgt]
        val_metrics_by_target[tgt] = asdict(
            compute_reconstruction_metrics(y_va_raw[tgt], yh_v, fs=common_fs)
        )

    ts = datetime.now(timezone.utc)
    engine_id = f"PULSE-UNIFIED-{ts.strftime('%Y%m%d-%H%M%S')}"
    bundle = UnifiedEngineBundle(
        engine_id=engine_id,
        common_fs=float(common_fs),
        context_sec=float(context_sec),
        lag_step=int(lag_step),
        hidden_dim=int(hidden_dim),
        mod_dims=mod_dims,
        scalers_x=scalers_x,
        y_means=y_means,
        y_stds=y_stds,
        w_enc1=best_snapshot["w1"],
        b_enc1=best_snapshot["b1"],
        w_enc2=best_snapshot["w2"],
        b_enc2=best_snapshot["b2"],
        head_w=best_snapshot["head_w"],
        head_b=best_snapshot["head_b"],
        train_subjects=sorted(train_subjs_seen),
        val_subjects=sorted(val_subjs_seen),
        seed=int(seed),
        timestamp_utc=ts.strftime("%Y-%m-%d %H:%M:%S UTC"),
        loss_history=loss_history,
        val_metrics_by_target=val_metrics_by_target,
        config={
            "epochs_run": len(loss_history["train"]),
            "best_val_loss": round(best_val_loss, 5),
            "batch_size": batch_size,
            "lr": lr,
            "loss": "0.40*MSE + 0.25*Huber + 0.30*(1-r) + 0.15*DerivMSE",
            "n_train_samples": int(n_tr_total),
            "n_val_samples": int(n_va_total),
            "in_dim": int(in_dim),
        },
    )
    if save_dir is not None:
        save_unified_engine(bundle, save_dir)
    return bundle


def reconstruct_with_unified_engine(
    window: SynchronisedWindow,
    target_modality: str,
    bundle: UnifiedEngineBundle,
) -> ReconstructionResult:
    """Reconstruct ``target_modality`` using ONLY remaining available modalities.

    The genuine ``target_modality`` on ``window`` is strictly ignored.
    """
    if target_modality not in MODALITY_ORDER:
        raise ValueError(f"Unsupported target_modality: {target_modality!r}")

    mats, t_len = _window_to_all_modality_matrices(
        window,
        common_fs=bundle.common_fs,
        context_sec=bundle.context_sec,
        lag_step=bundle.lag_step,
        include_target=target_modality,
    )
    available_inputs = [m for m in MODALITY_ORDER if m != target_modality and mats[m] is not None]
    if not available_inputs:
        raise ValueError(f"No available input modalities to reconstruct {target_modality.upper()}.")

    scaled_mats: Dict[str, Optional[np.ndarray]] = {}
    for m in MODALITY_ORDER:
        if m == target_modality or mats[m] is None:
            scaled_mats[m] = None
        else:
            scaled_mats[m] = bundle.scalers_x[m].transform(mats[m])  # type: ignore[arg-type]

    Xm = _assemble_masked_input(scaled_mats, bundle.mod_dims, target_modality, t_len)
    _, _, yh_s = _forward(
        Xm,
        bundle.w_enc1,
        bundle.b_enc1,
        bundle.w_enc2,
        bundle.b_enc2,
        bundle.head_w[target_modality],
        bundle.head_b[target_modality],
    )
    y_common = yh_s.reshape(-1) * bundle.y_stds[target_modality] + bundle.y_means[target_modality]

    native_fs = float(window.fs.get(target_modality, NATIVE_FS[target_modality]))
    dur_sec = max(0.1, float(window.end_sec - window.start_sec))
    native_len = max(1, int(round(dur_sec * native_fs)))
    y_native = _resample_1d(y_common, bundle.common_fs, native_fs, native_len)

    warnings: List[str] = []
    if bundle.common_fs < native_fs:
        warnings.append(
            f"Unified engine reconstructs at {bundle.common_fs:.0f} Hz and resamples to {native_fs:.0f} Hz."
        )
    if bundle.y_stds[target_modality] > 1e-8:
        sr = float(np.std(y_native)) / bundle.y_stds[target_modality]
        if sr < 0.20:
            warnings.append(
                f"Low predicted variance (pred_std / train_std = {sr:.3f}). "
                "Cross-subject phase shift may be reducing amplitude."
            )

    return ReconstructionResult(
        target_modality=target_modality,
        input_modalities=available_inputs,
        model_id=bundle.engine_id,
        model_type="unified_multimodal_engine",
        reconstructed_signal=y_native,
        native_fs=native_fs,
        common_fs=bundle.common_fs,
        provenance="reconstructed",
        warnings=warnings,
    )


def evaluate_unified_on_window(
    reference_window: SynchronisedWindow,
    target_modality: str,
    bundle: UnifiedEngineBundle,
) -> Tuple[ReconstructionResult, np.ndarray, ReconstructionMetrics]:
    """Mask target strictly before inference, then compare against genuine reference."""
    raw_ref = getattr(reference_window, target_modality)
    if raw_ref is None:
        raise ValueError(f"No genuine reference {target_modality.upper()} available.")

    masked_win = SynchronisedWindow(
        subject_id=reference_window.subject_id,
        window_idx=reference_window.window_idx,
        start_sec=reference_window.start_sec,
        end_sec=reference_window.end_sec,
        ecg=None if target_modality == "ecg" else reference_window.ecg,
        ppg=None if target_modality == "ppg" else reference_window.ppg,
        acc=None if target_modality == "acc" else reference_window.acc,
        fs=dict(reference_window.fs),
        label=reference_window.label,
        provenance=dict(reference_window.provenance),
    )
    recon = reconstruct_with_unified_engine(masked_win, target_modality, bundle)

    fs_ref = float(reference_window.fs.get(target_modality, NATIVE_FS[target_modality]))
    if target_modality == "ecg":
        prep = preprocess_ecg(raw_ref, fs=fs_ref)
        ref = prep.filtered if prep.filtered is not None else np.asarray(raw_ref, dtype=np.float64)
    elif target_modality == "ppg":
        prep = preprocess_ppg(raw_ref, fs=fs_ref)
        ref = prep.filtered if prep.filtered is not None else np.asarray(raw_ref, dtype=np.float64)
    else:
        arr = np.asarray(raw_ref, dtype=np.float64)
        ref = np.linalg.norm(arr, axis=1) if (arr.ndim == 2 and arr.shape[1] == 3) else arr.reshape(-1)

    metrics = compute_reconstruction_metrics(ref, recon.reconstructed_signal, fs=fs_ref)
    return recon, ref, metrics
