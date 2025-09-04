# loads WAVs, parses speaker, builds splits
# src/data_fsdd_files.py
from pathlib import Path
import numpy as np, soundfile as sf
from data_hf import _preprocess_array, _mfcc_pool  # reuse same preprocessing

def _parse(stem: str):
    # e.g., "7_jackson_32" -> digit=7, speaker="jackson"
    digit, speaker, *_ = stem.split("_")
    return int(digit), speaker

def load_arrays_and_groups(data_dir: str):
    X, y, groups = [], [], []
    for wav in sorted(Path(data_dir).glob("*.wav")):
        digit, speaker = _parse(wav.stem)
        a, sr = sf.read(wav, dtype="float32")
        if a.ndim > 1: a = a.mean(axis=1)
        a, sr = _preprocess_array(a, sr)
        X.append(_mfcc_pool(a, sr))
        y.append(digit)
        groups.append(speaker)
    return np.stack(X).astype("float32"), np.array(y, int), np.array(groups)
