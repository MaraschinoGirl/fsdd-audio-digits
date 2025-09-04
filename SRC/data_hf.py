# src/data_hf.py
import os, io
import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset, Audio

TARGET_SR = 8000
DUR = 1.0  # seconds

def _preprocess_array(y, sr, target_sr=TARGET_SR, dur=DUR):
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    need = int(dur * sr)
    if len(y) > need:
        y = y[:need]
    elif len(y) < need:
        y = np.pad(y, (0, need - len(y)))
    y = y / (np.max(np.abs(y)) + 1e-8)
    return y, sr

def _mfcc_pool(y, sr, n_mfcc=40):
    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # Per-utterance CMVN (critical for unseen speakers)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-6)
    # Deltas
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    # Time pooling -> mean & std across frames
    feat = np.vstack([mfcc, d1, d2])
    mu, sd = feat.mean(1), feat.std(1) + 1e-6
    return np.concatenate([mu, sd]).astype("float32")  # shape (n_mfcc*3*2,)

def _read_audio_from_feature(aud):
    """
    With decode=False, HF gives a dict with possible 'bytes' and/or 'path'.
    Prefer bytes (always available), only use path if it exists locally.
    """
    data = aud.get("bytes", None)
    if data is not None:
        buf = io.BytesIO(data)
        y, sr = sf.read(buf, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y, sr

    path = aud.get("path", None)
    if path and os.path.isfile(path):
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y, sr

    raise RuntimeError(f"Audio feature has neither usable bytes nor a readable path: {aud}")

def load_hf_splits():
    # Avoids torchcodec by not decoding inside HF
    train = load_dataset("mteb/free-spoken-digit-dataset", split="train").cast_column("audio", Audio(decode=False))
    test  = load_dataset("mteb/free-spoken-digit-dataset", split="test").cast_column("audio", Audio(decode=False))

    def to_Xy(ds):
        X = []
        for ex in ds:
            y_arr, sr = _read_audio_from_feature(ex["audio"])
            y_arr, sr = _preprocess_array(y_arr, sr)
            X.append(_mfcc_pool(y_arr, sr))
        return np.stack(X), np.array(ds["label"])

    X_train, y_train = to_Xy(train)
    X_test,  y_test  = to_Xy(test)
    return X_train, y_train, X_test, y_test


