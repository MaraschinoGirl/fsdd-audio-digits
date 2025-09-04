# live mic demo
# SRC/infer_mic.py
import sounddevice as sd, numpy as np, argparse, joblib
from data_hf import _preprocess_array, _mfcc_pool

DUR = 1.0
CAPTURE_SR = 16000

def record_once(sec=DUR, sr=CAPTURE_SR):
    print(f"[mic] Recording {sec}s …")
    audio = sd.rec(int(sec*sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    return audio[:, 0], sr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--loops", type=int, default=5)
    ap.add_argument("--snr_db", type=float, default=None, help="Add white noise at this SNR[dB]")
    args = ap.parse_args()

    clf = joblib.load(args.model_path)

    for _ in range(args.loops):
        y, sr = record_once()
        if args.snr_db is not None:
            sig_rms = np.sqrt(np.mean(y**2)) + 1e-8
            target_snr = 10 ** (args.snr_db / 20.0)
            noise_rms = sig_rms / target_snr
            n = np.random.randn(*y.shape).astype(np.float32)
            n = n / (np.sqrt(np.mean(n**2)) + 1e-8)
            y = y + noise_rms * n

        y, sr = _preprocess_array(y, sr)
        x = _mfcc_pool(y, sr).reshape(1, -1)
        pred = clf.predict(x)[0]
        out = f"Prediction: {pred}"
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(x)[0]; top = np.argsort(p)[::-1][:3]
            out += "  Top-3: " + str([(int(i), float(p[i])) for i in top])
        print(out)

if __name__ == "__main__":
    main()
