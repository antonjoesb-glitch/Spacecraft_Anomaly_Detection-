"""Score saved predictions against the expert labels and draw plots."""
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from detect import (WINDOW, detect_lstm, detect_windows, detect_zscore, merge_events, score)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
NPY = RAW / "data" / "data"
RES = ROOT / "results"
SEEDS = (42, 1, 2)          # 42 is the original run; the ensemble averages all three


def pred_dir(seed):
    return RES / ("predictions" if seed == 42 else f"predictions_seed{seed}")


def load_pred(name, seed=42):
    d = np.load(pred_dir(seed) / f"{name}.npz", allow_pickle=False)
    return d["y_true"], d["y_pred"]


def has_ensemble(names):
    return all((pred_dir(s) / f"{n}.npz").exists() for s in SEEDS for n in names)


def load_ensemble(name):
    """Average the next-step predictions of the models trained with each seed."""
    runs = [load_pred(name, s) for s in SEEDS]
    y_true = runs[0][0]
    assert all(np.array_equal(t, y_true) for t, _ in runs), name
    return y_true, np.mean([p for _, p in runs], axis=0)


def detectors(y_true, y_pred):
    return {"no pruning": detect_lstm(y_true, y_pred, do_prune=False)[0],
            "+ pruning": detect_lstm(y_true, y_pred)[0],
            "+ NASA windows": detect_windows(y_true, y_pred)[0]}


def summarize(H, F):
    rows = []
    for m in H.method.unique():
        for c in ("All", "SMAP", "MSL"):
            h, f = H[H.method == m], F[F.method == m]
            if c != "All":
                h, f = h[h.craft == c], f[f.craft == c]
            tp, fn, fp = int(h.found.sum()), int((~h.found).sum()), int(f.fp.sum())
            p, r = tp / max(tp + fp, 1), tp / (tp + fn)
            rows.append({"method": m, "spacecraft": c, "events": tp + fn, "found": tp, "missed": fn,
                         "false_alarms": fp, "precision": p, "recall": r,
                         "f1": 2 * p * r / max(p + r, 1e-9)})
    return pd.DataFrame(rows).round(3)


def load_events():
    df = pd.read_csv(RAW / "labeled_anomalies.csv")
    events, craft = {}, {}
    for _, r in df.iterrows():
        seqs = ast.literal_eval(r["anomaly_sequences"])
        kinds = [c.strip() for c in r["class"].strip("[]").split(",")]
        assert len(seqs) == len(kinds), r["chan_id"]
        events.setdefault(r["chan_id"], []).extend((s, e, k) for (s, e), k in zip(seqs, kinds))
        craft[r["chan_id"]] = r["spacecraft"]
    return {c: merge_events(v) for c, v in events.items()}, craft


def plot(name, events, res):
    test = np.load(NPY / "test" / f"{name}.npy", allow_pickle=False)[:, 0]
    pred, e, eps, y_pred = res
    t = np.arange(WINDOW, len(test))
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    a.plot(test, color="#4b5563", lw=.8, label="telemetry")
    a.plot(t, y_pred, color="#2563eb", lw=.8, label="LSTM prediction")
    b.plot(t, e, color="#7c3aed", lw=.9, label="smoothed error")
    b.axhline(eps, color="#111827", ls="--", lw=1, label="dynamic threshold")
    for ax in (a, b):
        for i, (s, en, _) in enumerate(events):
            ax.axvspan(s, en, color="#f59e0b", alpha=.3, label="true anomaly" if i == 0 else None)
        ax.legend(loc="upper left", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    for i, (s, en) in enumerate(pred):
        b.axvspan(s, en, ymin=0, ymax=.05, color="#dc2626", label="flagged" if i == 0 else None)
    b.legend(loc="upper left", fontsize=8)
    a.set_title(f"{name}: {', '.join(k for _, _, k in events)}", loc="left")
    b.set_xlabel("test time step")
    fig.tight_layout()
    (RES / "plots").mkdir(exist_ok=True)
    fig.savefig(RES / "plots" / f"{name}.png", dpi=130)
    plt.close(fig)


def main():
    events, craft = load_events()
    ensemble = has_ensemble(events)
    if not ensemble:
        print("Seeds", SEEDS[1:], "not trained yet: ensemble rows skipped.")
    hits, fps, kept = [], [], {}
    s_hits, s_fps = [], []                              # per-seed runs, for stability only

    def add(hits, fps, m, name, evs, pred):
        h, fp = score(pred, [(s, en) for s, en, _ in evs])
        fps.append((m, name, craft[name], fp))
        hits += [(m, name, craft[name], s, en, k, ok) for (s, en, k), ok in zip(evs, h)]

    for name, evs in events.items():
        y_true, y_pred = load_pred(name)
        train = np.load(NPY / "train" / f"{name}.npy", allow_pickle=False)[:, 0]
        test = np.load(NPY / "test" / f"{name}.npy", allow_pickle=False)[:, 0]
        assert len(y_pred) == len(test) - WINDOW
        full, e, eps = detect_lstm(y_true, y_pred)
        kept[name] = (full, e, eps, y_pred)
        methods = {"z-score baseline": detect_zscore(train, test)}
        methods.update({f"LSTM{', ' if d == 'no pruning' else ' '}{d}": p
                        for d, p in detectors(y_true, y_pred).items()})
        if ensemble:
            methods.update({f"Ensemble{', ' if d == 'no pruning' else ' '}{d}": p
                            for d, p in detectors(*load_ensemble(name)).items()})
            for seed in SEEDS:
                runs = detectors(*load_pred(name, seed))
                for d, p in runs.items():
                    add(s_hits, s_fps, f"seed {seed}|{d}", name, evs, p)
        for m, pred in methods.items():
            add(hits, fps, m, name, evs, pred)
    H = pd.DataFrame(hits, columns=["method", "channel", "craft", "start", "end", "kind", "found"])
    F = pd.DataFrame(fps, columns=["method", "channel", "craft", "fp"])
    T = summarize(H, F)
    K = H.groupby(["method", "kind"], sort=False).found.agg(["sum", "count", "mean"]).round(3)
    T.to_csv(RES / "metrics.csv", index=False)
    K.to_csv(RES / "recall_by_kind.csv")
    H.to_csv(RES / "events.csv", index=False)
    F.to_csv(RES / "false_alarms.csv", index=False)
    print(T[T.spacecraft == "All"].to_string(index=False), "\n\n", K, sep="")
    if ensemble:
        S = summarize(pd.DataFrame(s_hits, columns=H.columns), pd.DataFrame(s_fps, columns=F.columns))
        S = S[S.spacecraft == "All"].drop(columns=["spacecraft", "events"])
        S[["seed", "detector"]] = S.method.str.split("|", expand=True)
        S = S.drop(columns="method")[["detector", "seed", "found", "false_alarms",
                                       "precision", "recall", "f1"]]
        S.to_csv(RES / "seed_stability.csv", index=False)
        print("\nOne model per seed (spread shows how much luck is in a single run):")
        print(S.groupby("detector", sort=False)[["found", "false_alarms", "precision", "recall", "f1"]]
              .agg(["min", "mean", "max"]).round(3).to_string())
    L = H[H.method == "LSTM + pruning"]
    z = H[H.method == "z-score baseline"]
    gained = L[L.found.values & ~z.found.values & (L.kind == "contextual").values].channel.tolist()
    picks = ["P-1", "S-1"] + gained[:1] + L[~L.found].channel.tolist()[:1]
    for name in dict.fromkeys(picks):                 # includes one miss on purpose
        plot(name, events[name], kept[name])
    print("plots:", list(dict.fromkeys(picks)), "| baseline-missed contextual found:", gained)


if __name__ == "__main__":
    main()
