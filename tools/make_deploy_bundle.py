"""Build deploy_bundle/: a small copy of the dashboard for Streamlit Community Cloud.

The full dataset is about 340 MB and its arrays hold 25-55 columns. The dashboard only
reads column 0 (the telemetry value), so the bundle keeps exactly that column, unchanged,
for the 81 labeled channels. Saved predictions and result tables are copied as they are.
Nothing is retrained and no number changes. Run: python tools/make_deploy_bundle.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import NPY, RAW, RES, SEEDS, load_events, pred_dir  # noqa: E402

OUT = ROOT / "deploy_bundle"
CONFIG = """[browser]
gatherUsageStats = false

[server]
headless = true

[theme]
base = "dark"
"""
REQUIREMENTS = """streamlit==1.67.0
numpy==2.4.6
pandas==2.3.3
matplotlib==3.11.2
anthropic==0.121.0
requests
segno
"""


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    events, _ = load_events()
    for f in ["app.py", "README.md", "Project_Overview.md", "src/detect.py", "src/evaluate.py",
              *[p.relative_to(ROOT).as_posix() for p in (ROOT / "extras").glob("*.py")]]:
        copy(ROOT / f, OUT / f)
    copy(RAW / "labeled_anomalies.csv", OUT / RAW.relative_to(ROOT) / "labeled_anomalies.csv")
    for part in ("train", "test"):
        for name in events:
            a = np.load(NPY / part / f"{name}.npy", allow_pickle=False)
            dst = OUT / NPY.relative_to(ROOT) / part / f"{name}.npy"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.save(dst, a[:, :1])                      # same values, same dtype, column 0 only
    for seed in SEEDS:
        for name in events:
            src = pred_dir(seed) / f"{name}.npz"
            copy(src, OUT / src.relative_to(ROOT))
    for f in RES.glob("*.csv"):
        copy(f, OUT / f.relative_to(ROOT))
    (OUT / ".streamlit").mkdir(exist_ok=True)
    (OUT / ".streamlit" / "config.toml").write_text(CONFIG, encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (OUT / ".gitignore").write_text(".streamlit/secrets.toml\n__pycache__/\n", encoding="utf-8")

    # check: every array the dashboard reads is identical to the original
    for part in ("train", "test"):
        for name in events:
            a = np.load(NPY / part / f"{name}.npy")[:, 0]
            b = np.load(OUT / NPY.relative_to(ROOT) / part / f"{name}.npy")[:, 0]
            assert a.dtype == b.dtype and np.array_equal(a, b), (part, name)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    files = sum(1 for p in OUT.rglob("*") if p.is_file())
    print(f"deploy_bundle: {files} files, {size:.1f} MB, data checked identical")


if __name__ == "__main__":
    main()
