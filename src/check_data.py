"""Print facts about the dataset that affect scoring."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NPY = RAW / "data" / "data"

df = pd.read_csv(RAW / "labeled_anomalies.csv")
print("rows", len(df), "unique channels", df.chan_id.nunique())
print(df.groupby("spacecraft").chan_id.nunique().to_dict())
print(df[df.chan_id.duplicated(keep=False)].to_string())
files = {p.stem for p in (NPY / "train").glob("*.npy")}
print("files without labels", sorted(files - set(df.chan_id)), "| labels without files", sorted(set(df.chan_id) - files))
n_seq = 0
classes = {}
train_steps = test_steps = 0
for r in df.itertuples():
    seqs = ast.literal_eval(r.anomaly_sequences)
    kinds = [c.strip() for c in r._4.strip("[]").split(",")]
    n_seq += len(seqs)
    for k in kinds:
        classes[k] = classes.get(k, 0) + 1
    train = np.load(NPY / "train" / f"{r.chan_id}.npy", allow_pickle=False)
    test = np.load(NPY / "test" / f"{r.chan_id}.npy", allow_pickle=False)
    train_steps += len(train)
    test_steps += len(test)
    notes = []
    if len(seqs) != len(kinds): notes.append(f"{len(seqs)} seqs, {len(kinds)} classes")
    if any(e < 250 for _, e in seqs): notes.append("anomaly before step 250")
    if any(e >= len(test) for _, e in seqs): notes.append("anomaly past end")
    if len(test) != r.num_values: notes.append(f"len {len(test)} vs {r.num_values}")
    if len(train) < 600: notes.append(f"short train {len(train)}")
    if train[:, 0].std() == 0: notes.append("constant training telemetry")
    if not (np.isfinite(train).all() and np.isfinite(test).all()): notes.append("non-finite")
    if np.abs(train[:, 0]).max() > 1.01 or np.abs(test[:, 0]).max() > 1.01: notes.append(f"range {test[:,0].min():.2f}..{test[:,0].max():.2f}")
    if notes: print(r.chan_id, train.shape, test.shape, "; ".join(notes))
print("sequences", n_seq, "classes", classes, "train", train_steps, "test", test_steps)
