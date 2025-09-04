# src/infer_file.py
import argparse, joblib, soundfile as sf, numpy as np, librosa, time
from data_hf import _preprocess_array, _mfcc_pool

def _featurize(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(axis=1)
    y, sr = _preprocess_array(y, sr)
    return _mfcc_pool(y, sr).reshape(1, -1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--bench", type=int, default=0, help="Repeat full pipeline N times to time latency.")
    args = ap.parse_args()

    x = _featurize(args.wav)
    clf = joblib.load(args.model_path)

    pred = clf.predict(x)[0]
    print(f"Predicted digit: {pred}")

    # optional top-k for logreg
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(x)[0]
        top = np.argsort(probs)[::-1][:3]
        print("Top-3:", [(int(i), float(probs[i])) for i in top])

    if args.bench > 0:
        times_ms = []
        for _ in range(args.bench):
            t0 = time.perf_counter()
            x = _featurize(args.wav)      # include I/O + features (end-to-end)
            _ = clf.predict(x)[0]
            times_ms.append((time.perf_counter()-t0) * 1000.0)
        print(f"Latency over {args.bench} runs: median={np.median(times_ms):.2f} ms, mean={np.mean(times_ms):.2f} ms")

if __name__ == "__main__":
    main()
