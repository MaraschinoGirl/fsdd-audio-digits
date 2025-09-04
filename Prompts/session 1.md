# LLM Collaboration Log — 2025-08-28 — Session 01 (Paraphrased)

> This is a paraphrased summary of my interactions with an LLM during this build.
> It is not a verbatim transcript, but it reflects the actual decisions and code.

**Assistant:** GPT-5 Thinking (ChatGPT)  
**Goal:** Ship a tiny, fast spoken-digit classifier on FSDD with **speaker-held-out** evaluation, clear metrics, and evidence of LLM collaboration.

---

## Prompts I asked (summarized)

1. **Baseline & features:** “Sketch MFCC(+Δ, ΔΔ) at 8 kHz with per-utterance CMVN and pooled mean/std features.”
2. **Speaker-safe eval:** “Parse `7_jackson_32.wav` → digit/speaker; implement **LOSO** by speaker. How to tune RBF without leakage?”
3. **Training CLI & artifacts:** “Make a CLI that selects model (logreg / linsvm / rbfsvm), optional PCA, and saves metrics + confusion matrix.”
4. **HF on Windows:** “`datasets.Audio` pulls in `torchcodec`—what’s a workaround?”
5. **Latency & demo:** “Add end-to-end latency timing and a simple live-mic demo with optional noise.”

---

## What the assistant suggested → What I shipped

| Area | Assistant suggestion | What I implemented |
|---|---|---|
| Features | 40 MFCC + Δ + ΔΔ, per-utterance CMVN, mean/std pooling | `_mfcc_pool()` in `src/data_hf.py` → 240-D; also ran 20 MFCC → 120-D for HF runs |
| Preprocess | Resample to 8 kHz; handle mono; normalize | `_preprocess_array()` with 1.0 s trim/pad + peak norm (consistent latency) |
| Eval splits | Outer **LOSO** by speaker; inner **GroupKFold** (train speakers only) for RBF C/γ grid | Implemented exactly; tuning in `tune_rbf_params()`; LOSO loop in `train_sklearn.py` |
| CLI & artifacts | Pipeline `StandardScaler → (PCA) → clf`, confusion matrix PNG, metrics JSON | `fit_eval_save()` writes `metrics.json`, `report.txt`, `confusion_matrix.png`; exports `baseline.joblib` |
| HF decoding (Windows) | `Audio(decode=False)` and read bytes via `soundfile`, fallback to path | `_read_audio_from_feature()` in `src/data_hf.py` (avoids `torchcodec`) |
| Latency | `--bench N` timing for file → features → predict; optional Top-3 for LogReg | `infer_file.py --bench`; Top-3 probabilities when available |
| Live mic | `sounddevice` 1 s capture; optional SNR control | `infer_mic.py --snr_db 20` (adds white noise at requested SNR) |

---

## Things I changed or rejected

- **Changed:** enforced fixed **1.0 s** window (trim/pad) and simple peak normalization to keep latency stable across files.
- **Rejected for time:** heavy augmentation loops and a tiny CNN on log-Mel; documented as future work.

---

## Debugging notes (from terminal + memory)

- Fixed an early **IndentationError** after an `else:` in `train_sklearn.py`.
- Resolved `LibsndfileError` on HF rows by **always using bytes** via `Audio(decode=False)`.
- PowerShell backslash continuations failed; README uses **single-line** commands.

---

## Outcomes

- **HF split (speaker-mixed):** LogReg ≈ **97%** acc.  
- **LOSO (speaker-held-out):** Tuned RBF-SVM ≈ **56–58%** mean acc (varies by speaker).  
- **Latency (Win11, LogReg, 50 iters):** median **10.17 ms** (printed by `infer_file.py --bench`).

> To save latency to a file on Windows PowerShell:
>
> ```powershell
> python src/infer_file.py --wav data_fsdd/recordings/7_jackson_32.wav --model_path results_hf_logreg/baseline.joblib --bench 50 `
>   | Tee-Object -FilePath results\latency.txt
> ```

---

## Files touched in this session

- `src/data_hf.py` — `_preprocess_array`, `_mfcc_pool`, `_read_audio_from_feature`
- `src/data_fsdd_files.py` — filename parser + array loader with speaker groups
- `src/train_sklearn.py` — CLI, LOSO loop, `tune_rbf_params`, `_plot_cm`, exports
- `src/infer_file.py` — single-file inference + `--bench`
- `src/infer_mic.py` — 1 s mic capture, optional `--snr_db`

---

## Next steps (documented, not implemented here)

- Tiny CNN on log-Mel with light augmentation (time shift, noise, simple RIRs).
- Streaming path with VAD and on-device optimizations (quantization/pruning).
