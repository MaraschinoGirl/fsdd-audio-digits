# src/train_sklearn.py
import argparse, json, os, time
import numpy as np

from joblib import dump
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA


# --------- models ---------
def make_model(name: str,
               pca_comp: float | None = None,
               rbf_C: float = 30.0,
               rbf_gamma: float | str = 0.03):
    """
    Returns a sklearn Pipeline[StandardScaler -> (optional PCA) -> classifier]
    Choices:
      - linsvm  : LinearSVC (very fast)
      - logreg  : LogisticRegression (multinomial)
      - rbfsvm  : SVC with RBF kernel (often strongest on pooled MFCCs)

    pca_comp:
      None     -> no PCA
      0<val<1  -> keep this fraction of variance (e.g., 0.95)
      >=1      -> exact number of components
    """
    if name == "rbfsvm":
        clf = SVC(kernel="rbf", C=rbf_C, gamma=rbf_gamma, probability=True)
    elif name == "logreg":
        clf = LogisticRegression(max_iter=2000, n_jobs=-1)
    else:  # "linsvm"
        clf = LinearSVC()

    steps = [StandardScaler()]
    if pca_comp is not None:
        steps.append(PCA(n_components=pca_comp, svd_solver="full"))
    steps.append(clf)
    return make_pipeline(*steps)


# --------- plotting ---------
def _plot_cm(cm, title, out_png):
    try:
        import matplotlib.pyplot as plt, seaborn as sns
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=False, fmt="d", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    except Exception as e:
        print("Could not save confusion matrix plot:", e)


# --------- optional RBF tuning (group-aware, leak-free) ---------
def tune_rbf_params(X, y, groups, tr_idx, pca_comp):
    """
    Grid-search C and gamma for RBF-SVM using only the training speakers.
    Inner CV is a GroupKFold over training groups -> no speaker leakage.
    Returns (best_C, best_gamma).
    """
    steps = [StandardScaler()]
    if pca_comp is not None:
        steps.append(PCA(n_components=pca_comp, svd_solver="full"))
    steps.append(SVC(kernel="rbf", probability=True))
    base = make_pipeline(*steps)

    param_grid = {
        "svc__C":     [3.0, 10.0, 30.0, 100.0],
        "svc__gamma": ["scale", 0.1, 0.03, 0.01, 0.003],
    }

    n_groups = len(np.unique(groups[tr_idx]))
    n_splits = min(5, n_groups) if n_groups >= 3 else n_groups
    inner = GroupKFold(n_splits=n_splits)

    gs = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        scoring="accuracy",
        cv=inner.split(X[tr_idx], y[tr_idx], groups[tr_idx]),
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    gs.fit(X[tr_idx], y[tr_idx])
    bestC = float(gs.best_params_["svc__C"])
    bestG = gs.best_params_["svc__gamma"]
    return bestC, bestG


# --------- train/eval + export ---------
def fit_eval_save(
    Xtr, ytr, Xte, yte, out_dir, model_name, title_note,
    export_mode: str = "all",
    pca_comp: float | None = None,
    rbf_params: tuple[float, float | str] | None = None
):
    """
    Trains, evaluates, writes metrics+CM and exports a model.
      export_mode:
        - "all"   : train a final model on (train+test) and export that
        - "train" : export the model fitted only on the training fold
    """
    os.makedirs(out_dir, exist_ok=True)

    if rbf_params is not None:
        rC, rG = rbf_params
        clf = make_model(model_name, pca_comp=pca_comp, rbf_C=rC, rbf_gamma=rG)
    else:
        clf = make_model(model_name, pca_comp=pca_comp)

    t0 = time.time()
    clf.fit(Xtr, ytr)
    y_pred = clf.predict(Xte)
    dt = time.time() - t0

    acc = float(accuracy_score(yte, y_pred))
    cm = confusion_matrix(yte, y_pred, labels=list(range(10)))
    _plot_cm(cm, f"Confusion Matrix ({title_note})", os.path.join(out_dir, "confusion_matrix.png"))

    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write(classification_report(yte, y_pred, digits=4))

    metrics = {
        "model": model_name,
        "accuracy": acc,
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "fit_eval_time_sec": dt,
        "notes": title_note,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # export
    if export_mode == "train":
        dump(clf, os.path.join(out_dir, "baseline.joblib"))
    else:  # "all"
        X_all = np.vstack([Xtr, Xte])
        y_all = np.concatenate([ytr, yte])
        if rbf_params is not None:
            final_clf = make_model(model_name, pca_comp=pca_comp, rbf_C=rC, rbf_gamma=rG).fit(X_all, y_all)
        else:
            final_clf = make_model(model_name, pca_comp=pca_comp).fit(X_all, y_all)
        dump(final_clf, os.path.join(out_dir, "baseline.joblib"))

    print(f"[done] acc={acc:.4f}  saved -> {out_dir}")


# --------- main ---------
def main():
    ap = argparse.ArgumentParser(description="MFCC(+Δ,ΔΔ) + linear/RBF baselines")
    ap.add_argument("--source", choices=["hf", "files"], default="hf",
                    help="hf = HF mteb split; files = original WAVs (speaker-aware)")
    ap.add_argument("--data_dir", type=str, default="data_fsdd/recordings",
                    help="used only with --source files")
    ap.add_argument("--out_dir", type=str, default="results")
    ap.add_argument("--model", choices=["linsvm", "logreg", "rbfsvm"], default="linsvm")
    ap.add_argument("--pca", type=float, default=None,
                    help="Optional PCA (e.g., 0.95 keeps 95% variance)")
    ap.add_argument("--tune_rbf", action="store_true",
                    help="Group-aware inner CV to tune C/gamma for RBF")
    args = ap.parse_args()

    if args.source == "hf":
        from data_hf import load_hf_splits
        X_train, y_train, X_test, y_test = load_hf_splits()
        print(f"[hf] X_train {X_train.shape}  X_test {X_test.shape}")
        fit_eval_save(
            X_train, y_train, X_test, y_test,
            args.out_dir, args.model, "HF test split",
            export_mode="all",
            pca_comp=args.pca,          # pass PCA into HF path
        )

    else:
        # ---- Filesystem (speaker-aware) path -> LOSO ----
        try:
            from data_fsdd_files import load_fsdd_files  # expected: (X, y, groups)
            X, y, groups = load_fsdd_files(args.data_dir)
        except Exception:
            from data_fsdd_files import load_arrays_and_groups
            X, y, groups = load_arrays_and_groups(args.data_dir)
            groups = np.array([str(g) for g in groups])  # ensure string speaker IDs

        print(f"[files] X {X.shape}  y {y.shape}  groups {len(np.unique(groups))} speakers")

        logo = LeaveOneGroupOut()
        accs, held_speakers = [], []

        for fold_idx, (tr, te) in enumerate(logo.split(X, y, groups), start=1):
            spk = str(np.unique(groups[te])[0])
            safe_spk = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in spk)
            out_k = os.path.join(args.out_dir, f"speaker_{safe_spk}")
            os.makedirs(out_k, exist_ok=True)

            # Optional: tune RBF on training speakers only (leak-free)
            rbf_params = None
            if args.model == "rbfsvm" and args.tune_rbf:
                bestC, bestG = tune_rbf_params(X, y, groups, tr, args.pca)
                rbf_params = (bestC, bestG)
                with open(os.path.join(out_k, "hparams.json"), "w") as f:
                    json.dump({"C": bestC, "gamma": bestG}, f, indent=2)

            fit_eval_save(
                X[tr], y[tr], X[te], y[te],
                out_k, args.model, f"LOSO held-out speaker: {spk}",
                export_mode="train",
                pca_comp=args.pca,
                rbf_params=rbf_params
            )

            with open(os.path.join(out_k, "metrics.json")) as f:
                acc = json.load(f)["accuracy"]
            accs.append(acc)
            held_speakers.append(spk)
            print(f"[LOSO] {spk}: acc={acc:.4f}  saved -> {out_k}")

        summary = {
            "model": args.model,
            "speakers": held_speakers,
            "per_speaker_acc": accs,
            "mean_acc": float(np.mean(accs)),
            "std_acc": float(np.std(accs)),
            "pca": args.pca,
            "tuned_rbf": bool(args.tune_rbf),
            "notes": "LOSO speaker-held-out evaluation (filesystem WAVs)"
        }
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[LOSO] mean_acc={summary['mean_acc']:.4f} ± {summary['std_acc']:.4f}")


if __name__ == "__main__":
    main()
