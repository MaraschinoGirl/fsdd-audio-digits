# MFCC / MelSpec utils
# src/features.py
"""
MFCC / MelSpec utils

Central place for audio preprocessing & feature extraction used across:
- data_hf.py (HF loader)
- data_fsdd_files.py (filesystem WAVs)
- infer_file.py / infer_mic.py

Key functions:
- preprocess_audio(...) -> (y, sr)        # mono, resample=8k, 1.0s trim/pad, normalize
- mfcc_pool(y, sr, n_mfcc=40) -> (D,)     # MFCC + Δ + ΔΔ with per-utterance CMVN, mean/std pooling
- logmelspec(y, sr, n_mels=64, ...) -> 2D # for optional tiny-CNN work
- add_noise_snr(y, snr_db) -> y_noisy     # simple white-noise SNR utility
"""

from __future__ import annotations
from typing import Tuple, Literal, Optional
import numpy as np
import librosa

# ---- Defaults (match the rest of the repo) ----
TARGET_SR = 8000
FIXED_DUR_SEC = 1.0  # seconds

# ---- Preprocess ----
def preprocess_audio(
    y: np.ndarray,
    sr: int,
    target_sr: int = TARGET_SR,
    dur_sec: float = FIXED_DUR_SEC,
    normalize: Literal["peak", "rms", "none"] = "peak",
    rms_dbfs: float = -26.0,
) -> Tuple[np.ndarray, int]:
    """
    - Ensure mono
    - Resample to target_sr
    - Trim or right-pad to dur_sec
    - Normalize by peak or RMS (approx. dBFS)

    Returns float32 waveform and (possibly new) sample rate.
    """
    # mono
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32, copy=False)

    # resample
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="kaiser_fast")
        sr = target_sr

    # length fix
    need = int(dur_sec * sr)
    if len(y) > need:
        y = y[:need]
    elif len(y) < need:
        y = np.pad(y, (0, need - len(y)))

    # normalization
    if normalize == "peak":
        peak = float(np.max(np.abs(y)) + 1e-8)
        y = y / peak
    elif normalize == "rms":
        # target linear RMS from dBFS (assuming full-scale = 1.0)
        target_rms = 10.0 ** (rms_dbfs / 20.0)
        cur_rms = float(np.sqrt(np.mean(y**2)) + 1e-8)
        y = y * (target_rms / cur_rms)
        # clip just in case
        y = np.clip(y, -1.0, 1.0)

    return y.astype(np.float32, copy=False), sr


# ---- MFCC(+Δ, ΔΔ) → pooled mean/std ----
def _frame_params(sr: int, win_ms: float = 25.0, hop_ms: float = 10.0) -> Tuple[int, int, int]:
    win_length = int(round((win_ms / 1000.0) * sr))
    hop_length = int(round((hop_ms / 1000.0) * sr))
    # next power of 2 for FFT size
    n_fft = 1
    while n_fft < win_length:
        n_fft <<= 1
    return n_fft, win_length, hop_length


def mfcc_pool(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = 40,
    cmvn: bool = True,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """
    Compute MFCCs, deltas, delta-deltas, apply per-utterance CMVN (if enabled),
    then pool across time with mean and std.

    Output shape: (n_mfcc * 3 streams * 2 pool stats,) e.g. 40 * 3 * 2 = 240
    """
    n_fft, win_length, hop_length = _frame_params(sr, win_ms, hop_ms)

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc,
        n_fft=n_fft, win_length=win_length, hop_length=hop_length
    )
    if cmvn:
        m = mfcc.mean(axis=1, keepdims=True)
        s = mfcc.std(axis=1, keepdims=True) + 1e-6
        mfcc = (mfcc - m) / s

    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)

    feat = np.vstack([mfcc, d1, d2])  # (n_mfcc*3, T)
    mu = feat.mean(axis=1)
    sd = feat.std(axis=1) + 1e-6

    out = np.concatenate([mu, sd]).astype(np.float32)
    return out


def pooled_mfcc_dim(n_mfcc: int = 40) -> int:
    """Convenience: n_mfcc * (static + Δ + ΔΔ) * (mean + std)."""
    return n_mfcc * 3 * 2


# ---- Log-Mel spectrogram (for CNNs) ----
def logmelspec(
    y: np.ndarray,
    sr: int,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: Optional[float] = None,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    ref_max: bool = True,
) -> np.ndarray:
    """
    Returns log-mel spectrogram in dB, shape: (n_mels, T), float32.
    """
    if fmax is None:
        fmax = sr / 2.0

    n_fft, win_length, hop_length = _frame_params(sr, win_ms, hop_ms)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax, power=2.0, htk=True
    )
    if ref_max:
        S_db = librosa.power_to_db(S, ref=np.max)
    else:
        S_db = librosa.power_to_db(S)

    return S_db.astype(np.float32, copy=False)


# ---- Simple augmentation helper ----
def add_noise_snr(y: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add white Gaussian noise at a target SNR (dB), relative to the signal RMS.
    """
    if snr_db is None:
        return y
    sig_rms = float(np.sqrt(np.mean(y**2)) + 1e-8)
    target = 10.0 ** (snr_db / 20.0)
    noise_rms = sig_rms / target
    n = np.random.randn(*y.shape).astype(np.float32)
    n = n / (np.sqrt(np.mean(n**2)) + 1e-8)
    return (y + noise_rms * n).astype(np.float32, copy=False)


# ---- Backwards-compatible aliases (so you can import from features without refactoring everywhere) ----
def _preprocess_array(y: np.ndarray, sr: int, target_sr: int = TARGET_SR, dur: float = FIXED_DUR_SEC):
    """Alias to keep old imports working: from features import _preprocess_array"""
    return preprocess_audio(y, sr, target_sr=target_sr, dur_sec=dur)

def _mfcc_pool(y: np.ndarray, sr: int, n_mfcc: int = 40) -> np.ndarray:
    """Alias to keep old imports working: from features import _mfcc_pool"""
    return mfcc_pool(y, sr, n_mfcc=n_mfcc)
