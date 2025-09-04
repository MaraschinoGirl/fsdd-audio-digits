
# FSDD Audio Digit Classifier

This project implements a digit classifier for the **Free Spoken Digit Dataset (FSDD)** using `scikit-learn`. It includes training scripts for both speaker-mixed (Hugging Face) and speaker-aware (Leave-One-Speaker-Out) evaluation settings.

---

## Quickstart (Windows PowerShell)

### 1. Create & activate venv
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
````

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Training & Evaluation

### Option A: Hugging Face Split (Speaker-mixed)

```powershell
python src/train_sklearn.py --source hf --out_dir results_hf_logreg --model logreg
python src/train_sklearn.py --source hf --out_dir results_hf_linsvm --model linsvm
```

### Option B: Original FSDD (Speaker-aware LOSO)

Clone the dataset:

```powershell
git clone https://github.com/Jakobovski/free-spoken-digit-dataset.git data_fsdd
# WAVs at data_fsdd/recordings
```

Train baselines:

```powershell
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_logreg_120d --model logreg
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_rbf_tuned_120d --model rbfsvm --tune_rbf
python src/train_sklearn.py --source files --data_dir data_fsdd/recordings --out_dir results_loso_rbf_tuned_pca90 --model rbfsvm --tune_rbf --pca 0.90
```

---

## Inference & Latency

Single file (+ optional latency bench):

```powershell
python src/infer_file.py --wav data_fsdd/recordings/7_jackson_32.wav --model_path results_hf_logreg/baseline.joblib --bench 50
```

Save latency to file:

```powershell
python src/infer_file.py --wav data_fsdd/recordings/7_jackson_32.wav --model_path results_hf_logreg/baseline.joblib --bench 50 `
  | Tee-Object -FilePath results\latency.txt
```

Optional: Live mic demo

```powershell
python src/infer_mic.py --model_path results_hf_logreg/baseline.joblib --loops 5 --snr_db 20
```

---

## Project Structure

```
fsdd-audio-digits/
├─ src/
│  ├─ features.py
│  ├─ data_hf.py
│  ├─ data_fsdd_files.py
│  ├─ train_sklearn.py
│  ├─ infer_file.py
│  └─ infer_mic.py
├─ prompts/
│  └─ session-1.md
├─ results_*/              # created by training
├─ requirements.txt
├─ README.md
└─ .gitignore
```

---

## Approach (Concise)

**Preprocessing**

* Mono, resample to 8 kHz, 1.0 s trim/pad, peak normalization.

**Features**

* `librosa.feature.mfcc` + Δ, ΔΔ
* Per-utterance CMVN
* Time pooling (mean & std)
* Default `n_mfcc=40` → 240-D (40 × 3 × 2)
* Some runs: `n_mfcc=20` → 120-D

**Models**

* Pipeline: `StandardScaler → (PCA) → Classifier`
* Logistic Regression (multinomial)
* Linear SVM (`LinearSVC`)
* RBF-SVM (`SVC(kernel="rbf")`) tuned via **GroupKFold** (training speakers only, avoids leakage)

---

## Results

| Setting                    | Model         | Feats |  PCA |         Acc (mean ± std) |
| -------------------------- | ------------- | ----: | :--: | -----------------------: |
| HF split (speaker-mixed)   | Logistic Reg. | 120-D |   —  |  **0.9733** (0.9700 rpt) |
| HF split (speaker-mixed)   | Linear SVM    | 120-D |   —  | 0.9667 (also saw 0.9567) |
| GroupKFold (speaker-aware) | Logistic Reg. | 240-D |   —  |      **0.6656 ± 0.1058** |
| LOSO                       | Logistic Reg. | 240-D |   —  |      **0.5230 ± 0.1319** |
| LOSO (tuned)               | RBF-SVM       | 240-D |   —  |      **0.5753 ± 0.1440** |
| LOSO (tuned)               | RBF-SVM       | 240-D | 0.95 |          0.5640 ± 0.1359 |

**Latency**

* Win11, Logistic Regression, 50 iterations
* Median: **10.17 ms** (mean 9.52 ms)

Note on HF reproducibility: the default config in this repo uses 40 MFCC (240-D features) and typically scores ~0.887 on the HF test split. The ~0.97 result is obtained with 20 MFCC (120-D). If you want to reproduce that exactly, set MFCC count to 20 (see src/data_hf.py or pass --n_mfcc 20 if you enable that flag).


---

## Data Provenance

* **Source**: Free Spoken Digit Dataset (FSDD)
* **Hugging Face Mirror**: `mteb/free-spoken-digit-dataset` (speaker-mixed split)
* **Original Repo**: `git clone https://github.com/Jakobovski/free-spoken-digit-dataset.git` (speaker-aware LOSO)
* **Rationale**: Filenames encode speaker IDs (e.g., `7_jackson_32.wav`), enabling proper speaker-held-out evaluation.
* **License**: See LICENSE in original repo.

---

## LLM Collaboration

I used an LLM coding assistant to:

* Scaffold code (`argparse`, features, sklearn pipelines)
* Debug Windows/HF dataset quirks
* Design evaluation (GroupKFold, LOSO without leakage)
* Document results & format README

Detailed paraphrased session log in `prompts/session-1.md`.

**Key takeaways**

* Hugging Face Audio decoding fixed with `Audio(decode=False)` + `soundfile`
* RBF instability reduced by group-aware CV & PCA(0.90–0.95)
* PowerShell commands must be single-line (no `\` continuations)

---

