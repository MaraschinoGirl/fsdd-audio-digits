# LLM Collaboration Log — 2025-08-29 — Session 02 (Paraphrased)

> Focus: systematic LOSO experiments, RBF-SVM tuning without leakage, PCA ablations, and README/results polishing.  
> Assistant: **GPT-5 Thinking (ChatGPT)**

---

## Prompts I asked (summarized)

1. **RBF tuning w/ no speaker leakage:**  
   “Design a group-aware hyperparameter search for RBF-SVM (C, γ) where the **outer split is LOSO** and the **inner CV uses only training speakers**.”

2. **PCA ablations & feature dims:**  
   “Recommend PCA settings to test (none, 0.95, 0.90) on top of pooled MFCC(+Δ, ΔΔ). Clarify why some runs are 120-D vs 240-D.”

3. **Result reporting & artifacts:**  
   “Produce a concise results table format; ensure each fold writes `metrics.json`, `hparams.json` (if tuned), and a confusion matrix PNG.”

4. **Warnings & errors:**  
   “Interpret `UndefinedMetricWarning` (precision=0 for unseen classes) and suggest safe reporting.”

5. **README polish for PowerShell users:**  
   “Replace backslash continuations with single-line commands; add latency tee-to-file snippet.”

---

## What the assistant suggested → What I shipped

| Area | Assistant suggestion | Shipped in repo |
|---|---|---|
| **RBF tuning** | LOSO outer split; **GroupKFold** inner CV over training groups only; grid `C∈{3,10,30,100}`, `γ∈{scale, 0.1, 0.03, 0.01, 0.003}` | `tune_rbf_params()` in `src/train_sklearn.py`; per-fold `hparams.json` saved |
| **PCA** | Compare none vs `0.95` vs `0.90` variance keep | `--pca` flag; runs for 240-D (n_mfcc=40) with none/0.95/0.90 |
| **Feature dims** | 40 MFCC → 240-D; optionally 20 MFCC → 120-D for HF | HF path used 120-D in some runs; filesystem LOSO used 240-D |
| **Artifacts** | Save `metrics.json`, `report.txt`, `confusion_matrix.png`, and final `baseline.joblib` | Implemented in `fit_eval_save()`; LOSO exports **train-only** model per held-out speaker |
| **Warnings** | Note that `UndefinedMetricWarning` can occur when a class is never predicted; keep default `zero_division=0`, report accuracy + CM | Retained defaults; highlighted in this log |
| **README** | Paste-ready, single-line commands; Windows tee to file for latency | README updated accordingly |

---

## Experiment matrix (commands I ran)

```powershell
# HF split (speaker-mixed)
python src/train_sklearn.py --source hf --out_dir results_hf_logreg --model logreg
python src/train_sklearn.py --source hf --out_dir results_hf_linsvm --model linsvm

# Clone original FSDD for speaker-aware evaluation
git clone https://github.com/Jakobovski/free-spoken-digit-dataset.git data_fsdd

# LOSO baselines / ablations (speaker-held-out)
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_logreg_120d --model logreg
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_rbf_tuned_120d --model rbfsvm --tune_rbf
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_rbf_tuned_pca90 --model rbfsvm --tune_rbf --pca 0.90
# (also ran PCA=0.95)
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_rbf_tuned_pca95 --model rbfsvm --tune_rbf --pca 0.95

# File inference + latency (prints median/mean ms)
python src/infer_file.py --wav data_fsdd/recordings/7_jackson_32.wav --model_path results_hf_logreg/baseline.joblib --bench 50
# Save latency to file on Windows:
python src/infer_file.py --wav data_fsdd/recordings/7_jackson_32.wav --model_path results_hf_logreg/baseline.joblib --bench 50 `
  | Tee-Object -FilePath results\latency.txt
