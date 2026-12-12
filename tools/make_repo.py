"""Build the GitHub repository folder: the full project plus the small data the dashboard needs.

Output: D:\\Spacecraft_Anomaly_Detection (next to this project, so it is not a nested repo).
Re-running refreshes every file but keeps the folder's .git history.

What goes in: all code, tests, tools, add-ons, docs, result tables, plots and saved
predictions, plus column 0 (the telemetry value) of every channel's arrays. The full
340 MB Kaggle dataset stays out; the dashboard reads only column 0. The data is checked
identical to the original. Run: python tools/make_repo.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import NPY, RAW, RES, SEEDS, pred_dir  # noqa: E402

OUT = ROOT.parent / "Spacecraft_Anomaly_Detection"
FILES = ["app.py", "README.md", "Project_Overview.md", "DEPLOY.md", "requirements.txt",
         "requirements-train.txt"]
DIRS = ["src", "tests", "tools", "extras", "overview_images", "results/plots"]
CONFIG = """[browser]
gatherUsageStats = false

[server]
headless = true
"""
GITIGNORE = """# Python
__pycache__/
*.py[cod]
.venv/
venv/
env/
.ipynb_checkpoints/

# Secrets: never commit API keys
.env
.streamlit/secrets.toml
.streamlit/alert_topic.txt

# Local-only folders made by the tools
deploy_bundle/
backup_images/
_backup_before_features/

# Full Kaggle dataset: only the small column-0 copies in data/raw/data/data are committed
data/raw/data/data/*/*.zip
data/raw/*.zip
data/raw/2018-*/

# Editors and OS
.vscode/
.idea/
Thumbs.db
desktop.ini
.DS_Store
"""
DATA_NOTE = """# Data in this repository

`labeled_anomalies.csv` and `data/train`, `data/test` come from the Kaggle dataset
`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`.

To keep the repository small, each `.npy` file here holds **only column 0**, the
telemetry value, unchanged. That is all the dashboard and the scoring read.

**Training needs the full arrays** (the other columns are the commands sent to the
spacecraft). Before running `src/train.py`, download the dataset and extract it over
this folder.
"""


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def clean():
    """Empty OUT but keep its git history."""
    OUT.mkdir(exist_ok=True)
    for p in OUT.iterdir():
        if p.name == ".git":
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def main():
    clean()
    for f in FILES:
        copy(ROOT / f, OUT / f)
    for d in DIRS:
        for p in (ROOT / d).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                copy(p, OUT / p.relative_to(ROOT))
    for p in list(RES.glob("*.csv")) + list(RES.glob("*.jsonl")):
        copy(p, OUT / p.relative_to(ROOT))
    for seed in SEEDS:
        for p in pred_dir(seed).glob("*.npz"):
            copy(p, OUT / p.relative_to(ROOT))
    copy(RAW / "labeled_anomalies.csv", OUT / RAW.relative_to(ROOT) / "labeled_anomalies.csv")
    (OUT / RAW.relative_to(ROOT) / "README.md").write_text(DATA_NOTE, encoding="utf-8")
    n = 0
    for part in ("train", "test"):
        for p in sorted((NPY / part).glob("*.npy")):
            a = np.load(p, allow_pickle=False)
            dst = OUT / p.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.save(dst, a[:, :1])                       # same values and dtype, column 0 only
            b = np.load(dst, allow_pickle=False)
            assert b.dtype == a.dtype and np.array_equal(a[:, 0], b[:, 0]), p
            n += 1
    (OUT / ".streamlit").mkdir(exist_ok=True)
    (OUT / ".streamlit" / "config.toml").write_text(CONFIG, encoding="utf-8")
    (OUT / ".gitignore").write_text(GITIGNORE, encoding="utf-8")

    files = [p for p in OUT.rglob("*") if p.is_file() and ".git" not in p.parts]
    big = max(files, key=lambda p: p.stat().st_size)
    print(f"{OUT}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, "
          f"{n} arrays checked identical; largest file {big.name} "
          f"{big.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
