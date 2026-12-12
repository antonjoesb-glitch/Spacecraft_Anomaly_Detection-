"""Save the demo charts as PNGs in backup_images/, for slides or if the laptop fails.

Uses the dashboard's own figure() function (read from app.py), so the images match
what the dashboard shows. Run: python tools/make_backup_images.py
"""
import ast
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from detect import WINDOW, detect_lstm, detect_windows, detect_zscore, score  # noqa: E402
from evaluate import NPY, load_events, load_pred  # noqa: E402

OUT = ROOT / "backup_images"
DEMO = [("S-1", "LSTM + NASA windows", "main demo"),
        ("S-1", "z-score baseline", "baseline misses it"),
        ("E-10", "LSTM + NASA windows", "two anomalies found"),
        ("T-12", "LSTM + NASA windows", "Curiosity rover, contextual"),
        ("P-1", "LSTM + NASA windows", "honest limit")]


def dashboard_figure():
    """Load figure() from app.py without running the Streamlit page."""
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "figure")
    scope = {"plt": plt, "np": np, "WINDOW": WINDOW}
    exec(compile(ast.Module([fn], []), "app.py", "exec"), scope)
    return scope["figure"]


def main():
    figure = dashboard_figure()
    events, craft = load_events()
    OUT.mkdir(exist_ok=True)
    for name, method, note in DEMO:
        y_true, y_pred = load_pred(name)
        train = np.load(NPY / "train" / f"{name}.npy", allow_pickle=False)[:, 0]
        test = np.load(NPY / "test" / f"{name}.npy", allow_pickle=False)[:, 0]
        low = None
        if method == "LSTM + NASA windows":
            seqs, e, eps, low = detect_windows(y_true, y_pred)
        else:
            seqs, e, eps = detect_lstm(y_true, y_pred)
            seqs = detect_zscore(train, test)
        evs = events[name]
        hits, fp = score(seqs, [(s, en) for s, en, _ in evs])
        fig = figure(test, y_pred, e, eps, seqs, evs, 0, len(test), True, low=low)
        fig.suptitle(f"{craft[name]} {name} · {method} · found {sum(hits)} of {len(evs)}, "
                     f"{fp} false alarms ({note})", x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        path = OUT / f"{name}_{'zscore' if 'z-score' in method else 'windows'}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(path.name, f"found {sum(hits)}/{len(evs)}, false alarms {fp}")


if __name__ == "__main__":
    main()
