"""Cross-modal physiological signal reconstruction (ECG, PPG/BVP, ACC).

Strictly separates genuine target recordings from model inputs during both
training and inference:
- During training, inputs are built exclusively from remaining modalities; the
  target modality is placed only in ``y``.
- During inference, the target modality is NEVER inspected or passed to the model.
- Preprocessing parameters (scalers) are fitted strictly on training subjects only.
- Models are persisted with ``joblib`` under ``experiments/models/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, correlate, find_peaks, resample, sosfiltfilt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_wesad_subject
from src.missing_modality import (
    DegradationType,
    ModalitySimulationConfig,
    SimulationConfig,
    simulate_missing_and_degradation,
)
from src.preprocessing import (
    SynchronisedWindow,
    preprocess_acc,
    preprocess_ecg,
    preprocess_ppg,
    segment_multimodal_recording,
)


DEFAULT_MODELS_DIR = Path("experiments/models")

MODALITIES = ("ecg", "ppg", "acc")

MODEL_TYPE_LABELS: Dict[str, str] = {
    "corr_loss_temporal_fir": "Combined MSE + Correlation Loss (Temporal FIR)",
    "ridge_temporal_conv": "Multi-Branch Temporal FIR (RidgeCV)",
    "mlp_encoder_decoder": "Neural Encoder-Decoder (MLP)",
    "extra_trees_temporal": "Temporal Extra-Trees Ensemble",
}


class CorrelationLossRegressor(BaseEstimator, RegressorMixin):
    """Linear temporal FIR regressor trained with combined MSE + Pearson correlation loss.

    Loss(w, b) = mse_weight * mean((y_hat - y)^2)
               + corr_weight * (1 - Pearson_r(y_hat, y))
               + 0.5 * l2_alpha * ||w||^2 / n

    Exact analytical gradients are minimised via L-BFGS-B. The correlation term
    directly penalises flat / mean-prediction collapse.
    """

    def __init__(
        self,
        mse_weight: float = 0.5,
        corr_weight: float = 0.5,
        l2_alpha: float = 50.0,
        maxiter: int = 120,
    ) -> None:
        self.mse_weight = mse_weight
        self.corr_weight = corr_weight
        self.l2_alpha = l2_alpha
        self.maxiter = maxiter
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CorrelationLossRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = X_arr.shape
        y_centered = y_arr - float(np.mean(y_arr))
        y_norm = float(np.sqrt(np.sum(y_centered ** 2)) + 1e-12)
        eps = 1e-8

        self.loss_history_ = []

        # Initialise from gentle Ridge solution to ensure non-zero starting direction
        gram = X_arr.T @ X_arr + (self.l2_alpha + 10.0) * np.eye(d)
        rhs = X_arr.T @ y_centered
        w0 = np.linalg.solve(gram, rhs)
        b0 = float(np.mean(y_arr))
        theta0 = np.concatenate([w0, [b0]])

        def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w = theta[:-1]
            b = float(theta[-1])
            y_hat = X_arr @ w + b
            resid = y_hat - y_arr

            # MSE term
            mse = float(np.mean(resid ** 2))
            grad_mse_yhat = (2.0 / n) * resid

            # (1 - Pearson r) term
            yh_c = y_hat - float(np.mean(y_hat))
            yh_norm = float(np.sqrt(np.sum(yh_c ** 2) + eps))
            dot = float(np.sum(yh_c * y_centered))
            r = dot / (yh_norm * y_norm)
            corr_loss = 1.0 - r
            # d(1 - r)/d(y_hat)
            grad_r_yhat = (y_centered / (yh_norm * y_norm)) - (r * yh_c / (yh_norm ** 2))
            grad_corr_yhat = -grad_r_yhat

            # Combined loss & gradient
            l2 = 0.5 * (self.l2_alpha / n) * float(np.sum(w ** 2))
            total_loss = self.mse_weight * mse + self.corr_weight * corr_loss + l2

            grad_yhat = self.mse_weight * grad_mse_yhat + self.corr_weight * grad_corr_yhat
            grad_w = X_arr.T @ grad_yhat + (self.l2_alpha / n) * w
            grad_b = float(np.sum(grad_yhat))
            self.loss_history_.append(float(total_loss))
            return float(total_loss), np.concatenate([grad_w, [grad_b]])

        res = minimize(
            _loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.maxiter},
        )
        self.coef_ = res.x[:-1].copy()
        self.intercept_ = float(res.x[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("CorrelationLossRegressor must be fitted before predict().")
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_

DEFAULT_INPUTS: Dict[str, List[str]] = {
    "ecg": ["ppg", "acc"],
    "ppg": ["ecg", "acc"],
    "acc": ["ecg", "ppg"],
}

NATIVE_FS: Dict[str, float] = {
    "ecg": 700.0,
    "ppg": 64.0,
    "acc": 32.0,
}


@dataclass
class ReconstructionMetrics:
    mae: float
    rmse: float
    pearson_r: float
    r2: float
    snr_db: float
    n_samples: int
    std_ref: float = 0.0
    std_pred: float = 0.0
    std_ratio: float = 0.0
    std_diff: float = 0.0
    lag_sec: float = 0.0


@dataclass
class ReconstructionResult:
    target_modality: str
    input_modalities: List[str]
    model_id: str
    model_type: str
    reconstructed_signal: np.ndarray  # resampled to target's native sampling rate
    native_fs: float
    common_fs: float
    provenance: str = "reconstructed"
    warnings: List[str] = field(default_factory=list)


@dataclass
class ReconstructionModelBundle:
    """Persisted artifact combining trained estimator, scalers, and provenance metadata."""

    model_id: str
    target_modality: str
    input_modalities: List[str]
    model_type: str
    common_fs: float
    context_sec: float
    lag_step: int
    scaler_x: StandardScaler
    scaler_y_mean: float
    scaler_y_std: float
    estimator: Any
    train_subjects: List[str]
    cv_mode: str
    seed: int
    timestamp_utc: str
    overall_metrics: Dict[str, Any]
    subject_metrics: List[Dict[str, Any]]
    config: Dict[str, Any] = field(default_factory=dict)


def _safe_interp_1d(sig: np.ndarray) -> np.ndarray:
    """Replace non-finite values by linear interpolation for temporal filter input only."""
    arr = np.asarray(sig, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr)
    if np.all(valid):
        return arr.copy()
    idx = np.arange(len(arr))
    out = arr.copy()
    out[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
    return out


def _resample_1d(sig: np.ndarray, src_fs: float, dst_fs: float, target_len: int) -> np.ndarray:
    clean = _safe_interp_1d(sig)
    if clean.size == 0 or target_len <= 0:
        return np.zeros(max(0, target_len), dtype=np.float64)
    if len(clean) == target_len:
        return clean
    if clean.size < 4:
        return np.interp(
            np.linspace(0.0, 1.0, target_len),
            np.linspace(0.0, 1.0, len(clean)),
            clean,
        )
    return np.asarray(resample(clean, target_len), dtype=np.float64)


def _lowpass_env(sig: np.ndarray, fs: float, cutoff_hz: float = 4.0) -> np.ndarray:
    """Smooth an energy/derivative envelope using a zero-phase Butterworth low-pass filter."""
    nyq = 0.5 * fs
    wn = min(max(cutoff_hz / max(nyq, 1e-6), 1e-3), 0.95)
    if len(sig) < 20:
        return sig.copy()
    sos = butter(3, wn, btype="low", output="sos")
    return np.asarray(sosfiltfilt(sos, sig), dtype=np.float64)


def _instantaneous_phase_sincos(sig: np.ndarray, fs: float, min_dist_sec: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous cardiac/pulse phase (sin, cos) from detected peaks."""
    n = len(sig)
    if n < max(10, int(fs)):
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    std = float(np.std(sig))
    if std < 1e-8:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    min_dist = max(2, int(round(min_dist_sec * fs)))
    peaks, _ = find_peaks(sig, distance=min_dist, prominence=0.4 * std)
    if len(peaks) < 2:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    phase = np.zeros(n, dtype=np.float64)
    for i in range(len(peaks) - 1):
        p0, p1 = int(peaks[i]), int(peaks[i + 1])
        if p1 > p0:
            phase[p0:p1] = np.linspace(0.0, 2.0 * np.pi, p1 - p0, endpoint=False)
    # Extrapolate edges linearly with median RR/IBI period
    med_period = float(np.median(np.diff(peaks)))
    if med_period > 1.0:
        if peaks[0] > 0:
            phase[: peaks[0]] = (np.arange(-peaks[0], 0) / med_period) * 2.0 * np.pi
        if peaks[-1] < n:
            phase[peaks[-1] :] = (np.arange(0, n - peaks[-1]) / med_period) * 2.0 * np.pi
    return np.sin(phase), np.cos(phase)


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s + 1e-8)


def _extract_modality_channels_on_grid(
    window: SynchronisedWindow,
    mod: str,
    common_fs: float,
    target_len: int,
) -> Optional[np.ndarray]:
    """Return preprocessed (target_len, C) native-rate-informed channels for ``mod`` on the common time grid."""
    raw = getattr(window, mod)
    if raw is None or np.asarray(raw).size == 0:
        return None
    fs = float(window.fs.get(mod, NATIVE_FS[mod]))

    if mod == "ecg":
        prep = preprocess_ecg(raw, fs=fs)
        sig = _safe_interp_1d(prep.filtered if prep.filtered is not None else raw)
        # Native-rate Pan-Tompkins-style QRS energy envelope before downsampling
        diff_sq = np.diff(sig, prepend=sig[0]) ** 2
        qrs_env_native = _lowpass_env(diff_sq, fs, cutoff_hz=4.0)
        qrs_log_native = np.log1p(np.maximum(qrs_env_native, 0.0) / (np.median(qrs_env_native) + 1e-8))
        sin_ph_nat, cos_ph_nat = _instantaneous_phase_sincos(sig, fs, min_dist_sec=0.32)

        g_ecg = _zscore_1d(_resample_1d(sig, fs, common_fs, target_len))
        g_env = _zscore_1d(_resample_1d(qrs_env_native, fs, common_fs, target_len))
        g_log = _zscore_1d(_resample_1d(qrs_log_native, fs, common_fs, target_len))
        g_denv = _zscore_1d(np.gradient(g_env))
        g_sin = _resample_1d(sin_ph_nat, fs, common_fs, target_len)
        g_cos = _resample_1d(cos_ph_nat, fs, common_fs, target_len)
        return np.column_stack([g_ecg, g_env, g_log, g_denv, g_sin, g_cos])

    if mod == "ppg":
        prep = preprocess_ppg(raw, fs=fs)
        sig = _safe_interp_1d(prep.filtered if prep.filtered is not None else raw)
        d1_nat = np.gradient(sig)
        pulse_env_nat = _lowpass_env(np.abs(d1_nat), fs, cutoff_hz=4.0)
        sin_ph_nat, cos_ph_nat = _instantaneous_phase_sincos(sig, fs, min_dist_sec=0.35)

        g_ppg = _zscore_1d(_resample_1d(sig, fs, common_fs, target_len))
        g_d1 = _zscore_1d(np.gradient(g_ppg))
        g_d2 = _zscore_1d(np.gradient(g_d1))
        g_env = _zscore_1d(_resample_1d(pulse_env_nat, fs, common_fs, target_len))
        g_sin = _resample_1d(sin_ph_nat, fs, common_fs, target_len)
        g_cos = _resample_1d(cos_ph_nat, fs, common_fs, target_len)
        return np.column_stack([g_ppg, g_d1, g_d2, g_env, g_sin, g_cos])

    if mod == "acc":
        prep = preprocess_acc(raw, fs=fs)
        arr = prep.filtered if prep.filtered is not None else np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3:
            mag = np.linalg.norm(arr, axis=1)
            jerk = np.linalg.norm(np.diff(arr, axis=0, prepend=arr[:1]), axis=1)
            chans = [
                _resample_1d(arr[:, 0], fs, common_fs, target_len),
                _resample_1d(arr[:, 1], fs, common_fs, target_len),
                _resample_1d(arr[:, 2], fs, common_fs, target_len),
                _resample_1d(mag, fs, common_fs, target_len),
                _resample_1d(jerk, fs, common_fs, target_len),
            ]
        else:
            chans = [_resample_1d(arr.reshape(-1), fs, common_fs, target_len)]
        normed = [_zscore_1d(c) for c in chans]
        return np.column_stack(normed)

    raise ValueError(f"Unsupported modality: {mod!r}")


def _extract_target_on_grid(
    window: SynchronisedWindow,
    target_mod: str,
    common_fs: float,
    target_len: int,
) -> Optional[np.ndarray]:
    """Extract preprocessed 1D target waveform on the common reconstruction grid."""
    raw = getattr(window, target_mod)
    if raw is None or np.asarray(raw).size == 0:
        return None
    fs = float(window.fs.get(target_mod, NATIVE_FS[target_mod]))
    if target_mod == "ecg":
        prep = preprocess_ecg(raw, fs=fs)
        sig = prep.filtered if prep.filtered is not None else raw
        g = _resample_1d(sig, fs, common_fs, target_len)
        return g
    if target_mod == "ppg":
        prep = preprocess_ppg(raw, fs=fs)
        sig = prep.filtered if prep.filtered is not None else raw
        return _resample_1d(sig, fs, common_fs, target_len)
    if target_mod == "acc":
        arr = np.asarray(raw, dtype=np.float64)
        mag = np.linalg.norm(arr, axis=1) if (arr.ndim == 2 and arr.shape[1] == 3) else arr.reshape(-1)
        return _resample_1d(mag, fs, common_fs, target_len)
    raise ValueError(f"Unsupported target modality: {target_mod!r}")


def _build_temporal_design_matrix(
    channels: np.ndarray,
    half_win: int,
    lag_step: int,
) -> np.ndarray:
    """Build lagged temporal context matrix (T, C * n_lags) with edge padding."""
    t_len, n_ch = channels.shape
    lags = list(range(-half_win, half_win + 1, max(1, lag_step)))
    padded = np.pad(channels, ((half_win, half_win), (0, 0)), mode="edge")
    blocks = []
    for lag in lags:
        start = half_win + lag
        blocks.append(padded[start : start + t_len])
    return np.hstack(blocks)


def _window_to_input_features(
    window: SynchronisedWindow,
    input_modalities: Sequence[str],
    target_modality: str,
    common_fs: float,
    context_sec: float,
    lag_step: int,
) -> Tuple[np.ndarray, int]:
    """Build input matrix strictly from ``input_modalities`` (NEVER touches ``target_modality``)."""
    if target_modality in input_modalities:
        raise ValueError(
            f"Target leakage prevented: target_modality {target_modality!r} cannot be in input_modalities."
        )
    dur_sec = max(0.1, float(window.end_sec - window.start_sec))
    target_len = max(8, int(round(dur_sec * common_fs)))
    half_win = max(1, int(round(context_sec * common_fs)))

    chan_list = []
    for mod in input_modalities:
        ch = _extract_modality_channels_on_grid(window, mod, common_fs, target_len)
        if ch is None:
            raise ValueError(f"Required input modality {mod.upper()} is missing in window.")
        chan_list.append(ch)

    stacked = np.hstack(chan_list)
    X_win = _build_temporal_design_matrix(stacked, half_win=half_win, lag_step=lag_step)
    return X_win, target_len


def _make_regressor(model_type: str, seed: int) -> Any:
    if model_type == "corr_loss_temporal_fir":
        return CorrelationLossRegressor(mse_weight=0.45, corr_weight=0.55, l2_alpha=80.0, maxiter=120)
    if model_type == "ridge_temporal_conv":
        return RidgeCV(alphas=np.logspace(0, 4, 9))
    if model_type == "mlp_encoder_decoder":
        return MLPRegressor(
            hidden_layer_sizes=(128, 64, 128),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=80,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=seed,
        )
    if model_type == "extra_trees_temporal":
        return ExtraTreesRegressor(
            n_estimators=50,
            max_depth=16,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported reconstruction model_type: {model_type!r}")


def compute_reconstruction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fs: float = 32.0,
) -> ReconstructionMetrics:
    """Compute genuine MAE, RMSE, Pearson r, R², SNR (dB), std ratio, and temporal alignment lag."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = min(len(yt), len(yp))
    if n == 0:
        return ReconstructionMetrics(mae=0.0, rmse=0.0, pearson_r=0.0, r2=0.0, snr_db=-np.inf, n_samples=0)
    yt = yt[:n]
    yp = yp[:n]
    valid = np.isfinite(yt) & np.isfinite(yp)
    if np.sum(valid) < 2:
        return ReconstructionMetrics(mae=float("nan"), rmse=float("nan"), pearson_r=0.0, r2=0.0, snr_db=-np.inf, n_samples=int(np.sum(valid)))
    yt = yt[valid]
    yp = yp[valid]

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    std_ref = float(np.std(yt))
    std_pred = float(np.std(yp))
    std_ratio = float(std_pred / (std_ref + 1e-12)) if std_ref > 1e-12 else 0.0
    std_diff = float(std_pred - std_ref)

    if std_ref > 1e-10 and std_pred > 1e-10:
        r = float(np.corrcoef(yt, yp)[0, 1])
        # Temporal alignment lag (in seconds) within +-1.0s
        ytn = (yt - np.mean(yt)) / std_ref
        ypn = (yp - np.mean(yp)) / std_pred
        cc = correlate(ypn, ytn, mode="full") / len(ytn)
        lags = np.arange(-len(ytn) + 1, len(ytn)) / max(fs, 1.0)
        mask = (lags >= -1.0) & (lags <= 1.0)
        lag_sec = float(lags[mask][int(np.argmax(cc[mask]))]) if np.any(mask) else 0.0
    else:
        r = 0.0
        lag_sec = 0.0

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    sig_pow = float(np.mean(yt ** 2))
    noise_pow = float(np.mean(err ** 2))
    snr_db = float(10.0 * np.log10((sig_pow + 1e-12) / (noise_pow + 1e-12)))

    return ReconstructionMetrics(
        mae=mae,
        rmse=rmse,
        pearson_r=r,
        r2=r2,
        snr_db=snr_db,
        n_samples=int(len(yt)),
        std_ref=std_ref,
        std_pred=std_pred,
        std_ratio=std_ratio,
        std_diff=std_diff,
        lag_sec=lag_sec,
    )


def _model_filename(target_modality: str, model_type: str, calibration_subject: Optional[str] = None) -> str:
    if calibration_subject:
        return f"recon_{target_modality}_{model_type}_cal_{calibration_subject}.joblib"
    return f"recon_{target_modality}_{model_type}.joblib"


def save_reconstruction_bundle(
    bundle: ReconstructionModelBundle,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    calibration_subject: Optional[str] = None,
) -> Path:
    """Persist trained model bundle (.joblib) and JSON metadata config."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _model_filename(bundle.target_modality, bundle.model_type, calibration_subject).replace(".joblib", "")
    joblib_path = out_dir / f"{stem}.joblib"
    joblib.dump(bundle, joblib_path)

    meta_path = out_dir / f"{stem}.json"
    meta = {
        "model_id": bundle.model_id,
        "target_modality": bundle.target_modality,
        "input_modalities": bundle.input_modalities,
        "model_type": bundle.model_type,
        "calibration_subject": calibration_subject,
        "common_fs": bundle.common_fs,
        "context_sec": bundle.context_sec,
        "lag_step": bundle.lag_step,
        "train_subjects": bundle.train_subjects,
        "cv_mode": bundle.cv_mode,
        "seed": bundle.seed,
        "timestamp_utc": bundle.timestamp_utc,
        "overall_metrics": bundle.overall_metrics,
        "subject_metrics": bundle.subject_metrics,
        "config": bundle.config,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return joblib_path


def load_reconstruction_bundle(
    target_modality: str,
    model_type: str = "corr_loss_temporal_fir",
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    calibration_subject: Optional[str] = None,
) -> Optional[ReconstructionModelBundle]:
    """Load a persisted reconstruction model bundle if it exists."""
    path = Path(models_dir) / _model_filename(target_modality, model_type, calibration_subject)
    if not path.is_file():
        return None
    return joblib.load(path)


def list_trained_models(models_dir: Path | str = DEFAULT_MODELS_DIR) -> List[Dict[str, Any]]:
    """Return metadata dicts for all trained reconstruction models found on disk."""
    out_dir = Path(models_dir)
    if not out_dir.exists():
        return []
    items = []
    for meta_path in sorted(out_dir.glob("recon_*.json")):
        try:
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return items


def train_reconstruction_model(
    windows: Sequence[SynchronisedWindow],
    target_modality: str = "ecg",
    input_modalities: Optional[Sequence[str]] = None,
    model_type: str = "ridge_temporal_conv",
    common_fs: float = 32.0,
    context_sec: float = 0.5,
    lag_step: int = 2,
    cv_mode: str = "loso",
    n_splits: int = 5,
    seed: int = 42,
    save_dir: Optional[Path | str] = DEFAULT_MODELS_DIR,
    max_train_samples: int = 25000,
) -> ReconstructionModelBundle:
    """Train and subject-independently validate a cross-modal waveform reconstruction model.

    Strictly fits scalers and estimators inside each CV fold on training subjects only.
    After validation, fits a final deployable bundle on the supplied training subjects.
    """
    if target_modality not in MODALITIES:
        raise ValueError(f"Invalid target_modality: {target_modality!r}")
    inputs = list(input_modalities) if input_modalities else list(DEFAULT_INPUTS[target_modality])
    if target_modality in inputs:
        raise ValueError("Target leakage prevented: target_modality must not appear in input_modalities.")
    if not inputs:
        raise ValueError("At least one input modality is required.")

    X_blocks: List[np.ndarray] = []
    y_blocks: List[np.ndarray] = []
    g_blocks: List[np.ndarray] = []

    for w in windows:
        if any(getattr(w, m) is None for m in inputs):
            continue
        if getattr(w, target_modality) is None:
            continue
        try:
            X_w, t_len = _window_to_input_features(
                w,
                input_modalities=inputs,
                target_modality=target_modality,
                common_fs=common_fs,
                context_sec=context_sec,
                lag_step=lag_step,
            )
            y_w = _extract_target_on_grid(w, target_modality, common_fs, t_len)
        except ValueError:
            continue
        if y_w is None or len(y_w) != len(X_w) or not np.any(np.isfinite(y_w)):
            continue
        y_w = _safe_interp_1d(y_w)
        X_blocks.append(X_w)
        y_blocks.append(y_w)
        g_blocks.append(np.full(len(y_w), str(w.subject_id)))

    if not X_blocks:
        raise ValueError(f"No valid synchronised windows found for target={target_modality}, inputs={inputs}.")

    X_all = np.vstack(X_blocks)
    y_all = np.concatenate(y_blocks)
    g_all = np.concatenate(g_blocks)
    unique_subjects = sorted(np.unique(g_all).tolist())

    # Optional deterministic subsample cap for fast CPU training on large multi-subject sets
    rng = np.random.default_rng(seed)

    # Subject-independent CV evaluation
    subject_metrics: List[Dict[str, Any]] = []
    oof_true: List[np.ndarray] = []
    oof_pred: List[np.ndarray] = []

    if len(unique_subjects) >= 2:
        if cv_mode == "loso":
            splitter = LeaveOneGroupOut()
        else:
            splitter = GroupKFold(n_splits=min(n_splits, len(unique_subjects)))

        for tr_idx, te_idx in splitter.split(X_all, y_all, g_all):
            if len(tr_idx) > max_train_samples:
                tr_use = rng.choice(tr_idx, size=max_train_samples, replace=False)
            else:
                tr_use = tr_idx

            sc_x = StandardScaler()
            X_tr_s = sc_x.fit_transform(X_all[tr_use])
            X_te_s = sc_x.transform(X_all[te_idx])

            y_mean = float(np.mean(y_all[tr_use]))
            y_std = float(np.std(y_all[tr_use]) + 1e-8)
            y_tr_s = (y_all[tr_use] - y_mean) / y_std

            est = _make_regressor(model_type, seed)
            est.fit(X_tr_s, y_tr_s)

            y_hat = est.predict(X_te_s) * y_std + y_mean
            oof_true.append(y_all[te_idx])
            oof_pred.append(y_hat)

            for sid in np.unique(g_all[te_idx]):
                sm = g_all[te_idx] == sid
                m = compute_reconstruction_metrics(y_all[te_idx][sm], y_hat[sm])
                subject_metrics.append({"subject_id": str(sid), **asdict(m)})

        overall = asdict(compute_reconstruction_metrics(np.concatenate(oof_true), np.concatenate(oof_pred)))
    else:
        overall = {"note": "Single subject supplied; no held-out subject CV performed."}

    # Fit final deployable bundle strictly on supplied subjects
    final_idx = (
        rng.choice(len(y_all), size=max_train_samples, replace=False)
        if len(y_all) > max_train_samples
        else np.arange(len(y_all))
    )
    final_sc_x = StandardScaler()
    X_fin_s = final_sc_x.fit_transform(X_all[final_idx])
    fin_y_mean = float(np.mean(y_all[final_idx]))
    fin_y_std = float(np.std(y_all[final_idx]) + 1e-8)
    y_fin_s = (y_all[final_idx] - fin_y_mean) / fin_y_std

    final_est = _make_regressor(model_type, seed)
    final_est.fit(X_fin_s, y_fin_s)

    ts = datetime.now(timezone.utc)
    model_id = f"RECON-{target_modality.upper()}-{model_type[:5].upper()}-{ts.strftime('%Y%m%d-%H%M%S')}"
    bundle = ReconstructionModelBundle(
        model_id=model_id,
        target_modality=target_modality,
        input_modalities=inputs,
        model_type=model_type,
        common_fs=float(common_fs),
        context_sec=float(context_sec),
        lag_step=int(lag_step),
        scaler_x=final_sc_x,
        scaler_y_mean=fin_y_mean,
        scaler_y_std=fin_y_std,
        estimator=final_est,
        train_subjects=unique_subjects,
        cv_mode=cv_mode,
        seed=int(seed),
        timestamp_utc=ts.strftime("%Y-%m-%d %H:%M:%S UTC"),
        overall_metrics=overall,
        subject_metrics=subject_metrics,
        config={
            "n_total_samples": int(len(y_all)),
            "n_features": int(X_all.shape[1]),
            "n_windows_used": int(len(X_blocks)),
        },
    )
    if save_dir is not None:
        save_reconstruction_bundle(bundle, save_dir)
    return bundle


def reconstruct_window(
    window: SynchronisedWindow,
    bundle: ReconstructionModelBundle,
) -> ReconstructionResult:
    """Reconstruct ``bundle.target_modality`` for ``window`` using ONLY ``bundle.input_modalities``.

    The target modality attribute on ``window`` is never read during inference.
    """
    target_mod = bundle.target_modality
    native_fs = float(window.fs.get(target_mod, NATIVE_FS[target_mod]))

    X_win, _ = _window_to_input_features(
        window,
        input_modalities=bundle.input_modalities,
        target_modality=target_mod,
        common_fs=bundle.common_fs,
        context_sec=bundle.context_sec,
        lag_step=bundle.lag_step,
    )
    X_scaled = bundle.scaler_x.transform(X_win)
    y_common = bundle.estimator.predict(X_scaled) * bundle.scaler_y_std + bundle.scaler_y_mean

    dur_sec = max(0.1, float(window.end_sec - window.start_sec))
    native_len = max(1, int(round(dur_sec * native_fs)))
    y_native = _resample_1d(y_common, bundle.common_fs, native_fs, native_len)

    warnings: List[str] = []
    if bundle.common_fs < native_fs:
        warnings.append(
            f"Reconstructed at {bundle.common_fs:.0f} Hz and resampled to {native_fs:.0f} Hz; "
            "high-frequency morphology above Nyquist is bandlimited."
        )
    if bundle.scaler_y_std > 1e-8:
        pred_std_ratio = float(np.std(y_native)) / bundle.scaler_y_std
        if pred_std_ratio < 0.20:
            warnings.append(
                f"Low predicted variance detected (pred_std / train_std = {pred_std_ratio:.3f}). "
                "The model may be underfitting or collapsing toward the mean on this unseen subject."
            )

    return ReconstructionResult(
        target_modality=target_mod,
        input_modalities=list(bundle.input_modalities),
        model_id=bundle.model_id,
        model_type=bundle.model_type,
        reconstructed_signal=y_native,
        native_fs=native_fs,
        common_fs=bundle.common_fs,
        provenance="reconstructed",
        warnings=warnings,
    )


def evaluate_window_reconstruction(
    reference_window: SynchronisedWindow,
    bundle: ReconstructionModelBundle,
) -> Tuple[ReconstructionResult, np.ndarray, ReconstructionMetrics]:
    """Run inference with target strictly masked, then evaluate against separate genuine reference."""
    target_mod = bundle.target_modality
    genuine_raw = getattr(reference_window, target_mod)
    if genuine_raw is None:
        raise ValueError(f"No genuine reference {target_mod.upper()} available for evaluation.")

    # Build a masked copy where target is explicitly None so inference cannot see it
    masked_win = SynchronisedWindow(
        subject_id=reference_window.subject_id,
        window_idx=reference_window.window_idx,
        start_sec=reference_window.start_sec,
        end_sec=reference_window.end_sec,
        ecg=None if target_mod == "ecg" else reference_window.ecg,
        ppg=None if target_mod == "ppg" else reference_window.ppg,
        acc=None if target_mod == "acc" else reference_window.acc,
        fs=dict(reference_window.fs),
        label=reference_window.label,
        label_purity=reference_window.label_purity,
        provenance=dict(reference_window.provenance),
    )

    recon_res = reconstruct_window(masked_win, bundle)

    # Preprocess genuine reference identically to how training target was prepared
    fs_ref = float(reference_window.fs.get(target_mod, NATIVE_FS[target_mod]))
    if target_mod == "ecg":
        prep = preprocess_ecg(genuine_raw, fs=fs_ref)
        ref_sig = prep.filtered if prep.filtered is not None else np.asarray(genuine_raw, dtype=np.float64)
    elif target_mod == "ppg":
        prep = preprocess_ppg(genuine_raw, fs=fs_ref)
        ref_sig = prep.filtered if prep.filtered is not None else np.asarray(genuine_raw, dtype=np.float64)
    else:
        arr = np.asarray(genuine_raw, dtype=np.float64)
        ref_sig = np.linalg.norm(arr, axis=1) if (arr.ndim == 2 and arr.shape[1] == 3) else arr.reshape(-1)

    metrics = compute_reconstruction_metrics(ref_sig, recon_res.reconstructed_signal, fs=fs_ref)
    return recon_res, ref_sig, metrics


def evaluate_reconstruction_under_corruptions(
    test_windows: Sequence[SynchronisedWindow],
    bundle: ReconstructionModelBundle,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Evaluate reconstruction quality under clean inputs and simulated input corruptions."""
    scenarios = [
        ("Complete Target Removal (Clean Inputs)", DegradationType.NONE, 0.0),
        ("Gaussian Noise on Inputs", DegradationType.GAUSSIAN_NOISE, 0.6),
        ("Amplitude Reduction on Inputs", DegradationType.AMPLITUDE_REDUCTION, 0.7),
        ("Flatline on Inputs", DegradationType.FLATLINE, 0.8),
        ("Random Missing Segments on Inputs", DegradationType.RANDOM_MISSING_SEGMENTS, 0.5),
        ("Partial Dropout on Inputs", DegradationType.SIGNAL_DROPOUT, 0.5),
    ]
    rows: List[Dict[str, Any]] = []
    for name, deg, sev in scenarios:
        cfg_kwargs = {}
        for mod in MODALITIES:
            if mod == bundle.target_modality:
                cfg_kwargs[mod] = ModalitySimulationConfig(enabled=False)
            else:
                cfg_kwargs[mod] = ModalitySimulationConfig(enabled=True, degradation=deg, severity=sev)
        cfg = SimulationConfig(seed=seed, **cfg_kwargs)

        maes, rmses, rs = [], [], []
        for w in test_windows:
            if getattr(w, bundle.target_modality) is None:
                continue
            sim_res = simulate_missing_and_degradation(w, cfg)
            try:
                recon = reconstruct_window(sim_res.window, bundle)
                fs_ref = float(w.fs.get(bundle.target_modality, NATIVE_FS[bundle.target_modality]))
                raw_ref = getattr(w, bundle.target_modality)
                if bundle.target_modality == "ecg":
                    prep = preprocess_ecg(raw_ref, fs=fs_ref)
                    ref = prep.filtered if prep.filtered is not None else raw_ref
                elif bundle.target_modality == "ppg":
                    prep = preprocess_ppg(raw_ref, fs=fs_ref)
                    ref = prep.filtered if prep.filtered is not None else raw_ref
                else:
                    arr = np.asarray(raw_ref, dtype=np.float64)
                    ref = np.linalg.norm(arr, axis=1) if (arr.ndim == 2 and arr.shape[1] == 3) else arr.reshape(-1)
                m = compute_reconstruction_metrics(ref, recon.reconstructed_signal)
                if np.isfinite(m.mae):
                    maes.append(m.mae)
                    rmses.append(m.rmse)
                    rs.append(m.pearson_r)
            except Exception:
                continue

        rows.append(
            {
                "Scenario": name,
                "Windows Evaluated": len(maes),
                "MAE": round(float(np.mean(maes)), 4) if maes else None,
                "RMSE": round(float(np.mean(rmses)), 4) if rmses else None,
                "Pearson r": round(float(np.mean(rs)), 4) if rs else None,
            }
        )
    return rows


def load_wesad_training_windows(
    subject_ids: Sequence[str],
    wesad_root: Path | str = "data/raw/WESAD",
    window_sec: float = 10.0,
    overlap: float = 0.0,
    max_duration_sec: Optional[float] = 1500.0,
    valid_labels: Sequence[int] = (1, 2, 3),
) -> List[SynchronisedWindow]:
    """Load synchronised WESAD windows across multiple subjects."""
    root = Path(wesad_root)
    all_windows: List[SynchronisedWindow] = []
    for sid in subject_ids:
        rec = load_wesad_subject(root / sid, acc_source="wrist", max_duration_sec=max_duration_sec)
        wins = segment_multimodal_recording(
            rec,
            window_sec=window_sec,
            overlap=overlap,
            valid_labels=tuple(valid_labels),
        )
        all_windows.extend(wins)
    return all_windows


def train_calibrated_subject_model(
    subject_windows: Sequence[SynchronisedWindow],
    target_modality: str = "ecg",
    input_modalities: Optional[Sequence[str]] = None,
    model_type: str = "corr_loss_temporal_fir",
    train_fraction: float = 0.70,
    gap_windows: int = 1,
    common_fs: float = 32.0,
    context_sec: float = 0.8,
    lag_step: int = 4,
    seed: int = 42,
    save_dir: Optional[Path | str] = DEFAULT_MODELS_DIR,
) -> ReconstructionModelBundle:
    """Within-subject chronological calibration (train on early 70%, test on strictly future 30%).

    Clearly labeled ``cv_mode='within_subject_calibration'`` so it is never confused
    with zero-shot cross-subject LOSO evaluation. A gap of ``gap_windows`` is placed
    between train and test segments to prevent boundary leakage.
    """
    if target_modality not in MODALITIES:
        raise ValueError(f"Invalid target_modality: {target_modality!r}")
    inputs = list(input_modalities) if input_modalities else list(DEFAULT_INPUTS[target_modality])
    if target_modality in inputs:
        raise ValueError("Target leakage prevented: target_modality must not appear in input_modalities.")
    if not inputs:
        raise ValueError("At least one input modality is required.")

    valid_wins = [
        w for w in subject_windows
        if getattr(w, target_modality) is not None and all(getattr(w, m) is not None for m in inputs)
    ]
    if len(valid_wins) < 4:
        raise ValueError(f"Need at least 4 valid windows for calibration, got {len(valid_wins)}.")

    subject_id = str(valid_wins[0].subject_id)
    split_idx = max(2, int(round(len(valid_wins) * train_fraction)))
    test_start = min(len(valid_wins) - 1, split_idx + max(0, gap_windows))
    train_wins = valid_wins[:split_idx]
    test_wins = valid_wins[test_start:]

    X_tr_list, y_tr_list = [], []
    for w in train_wins:
        Xw, tl = _window_to_input_features(w, inputs, target_modality, common_fs, context_sec, lag_step)
        yw = _extract_target_on_grid(w, target_modality, common_fs, tl)
        if yw is not None and len(yw) == len(Xw):
            X_tr_list.append(Xw)
            y_tr_list.append(_safe_interp_1d(yw))

    X_te_list, y_te_list = [], []
    for w in test_wins:
        Xw, tl = _window_to_input_features(w, inputs, target_modality, common_fs, context_sec, lag_step)
        yw = _extract_target_on_grid(w, target_modality, common_fs, tl)
        if yw is not None and len(yw) == len(Xw):
            X_te_list.append(Xw)
            y_te_list.append(_safe_interp_1d(yw))

    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list)
    X_te = np.vstack(X_te_list)
    y_te = np.concatenate(y_te_list)

    sc_x = StandardScaler()
    X_tr_s = sc_x.fit_transform(X_tr)
    X_te_s = sc_x.transform(X_te)

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr) + 1e-8)
    y_tr_s = (y_tr - y_mean) / y_std

    est = _make_regressor(model_type, seed)
    est.fit(X_tr_s, y_tr_s)

    y_pred_te = est.predict(X_te_s) * y_std + y_mean
    future_metrics = asdict(compute_reconstruction_metrics(y_te, y_pred_te, fs=common_fs))
    future_metrics["subject_id"] = subject_id
    future_metrics["split"] = f"future_unseen ({len(test_wins)} win)"

    ts = datetime.now(timezone.utc)
    model_id = f"CAL-{subject_id}-{target_modality.upper()}-{model_type[:4].upper()}-{ts.strftime('%Y%m%d-%H%M%S')}"
    bundle = ReconstructionModelBundle(
        model_id=model_id,
        target_modality=target_modality,
        input_modalities=inputs,
        model_type=model_type,
        common_fs=float(common_fs),
        context_sec=float(context_sec),
        lag_step=int(lag_step),
        scaler_x=sc_x,
        scaler_y_mean=y_mean,
        scaler_y_std=y_std,
        estimator=est,
        train_subjects=[subject_id],
        cv_mode="within_subject_calibration",
        seed=int(seed),
        timestamp_utc=ts.strftime("%Y-%m-%d %H:%M:%S UTC"),
        overall_metrics=future_metrics,
        subject_metrics=[future_metrics],
        config={
            "calibration_subject": subject_id,
            "train_windows": len(train_wins),
            "gap_windows": gap_windows,
            "test_windows": len(test_wins),
            "train_fraction": train_fraction,
        },
    )
    if save_dir is not None:
        save_reconstruction_bundle(bundle, save_dir, calibration_subject=subject_id)
    return bundle
