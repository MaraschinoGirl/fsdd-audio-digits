import json, os, subprocess, sys, pathlib
def test_quick_run():
    subprocess.check_call([sys.executable, "src/train_sklearn.py", "--source", "hf",
                           "--out_dir", "results_smoke", "--model", "linsvm", "--pca", "0.95"])
    m = json.load(open("results_smoke/metrics.json"))
    assert 0.9 <= m["accuracy"] <= 1.0
