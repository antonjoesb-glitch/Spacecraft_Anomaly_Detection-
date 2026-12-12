"""Train one next-step LSTM per channel. Never opens the anomaly labels.

Usage: python src/train.py [--channels P-1 S-1] [--epochs 35] [--force]
"""
import argparse
import copy
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from detect import WINDOW

ROOT = Path(__file__).resolve().parents[1]
NPY = ROOT / "data" / "raw" / "data" / "data"
OUT = ROOT / "results" / "predictions"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Forecaster(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, 80, num_layers=2, dropout=0.3, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(80, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def batch(x, starts):
    """Build windows on demand so RAM and GPU memory stay small."""
    steps = starts[:, None] + torch.arange(WINDOW, device=x.device)
    return x[steps], x[starts + WINDOW, 0]


@torch.no_grad()
def predict(model, x, starts, bs=512):
    model.eval()
    return torch.cat([model(batch(x, s)[0]) for s in starts.split(bs)])


def train_channel(name, epochs, patience, seed=42, out=OUT):
    s = (seed + zlib.crc32(name.encode())) % 2**31
    torch.manual_seed(s)
    np.random.seed(s)
    load = lambda part: torch.tensor(
        np.load(NPY / part / f"{name}.npy", allow_pickle=False), dtype=torch.float32, device=DEV)
    train, test = load("train"), load("test")
    starts = torch.arange(len(train) - WINDOW, device=DEV)
    n_val = max(1, int(0.2 * len(starts)))            # last part of training file
    tr, va = starts[:-n_val], starts[-n_val:]
    model = Forecaster(train.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for idx in tr[torch.randperm(len(tr), device=DEV)].split(64):
            xb, yb = batch(train, idx)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val = loss_fn(predict(model, train, va), train[va + WINDOW, 0]).item()
        if val < best - 1e-6:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    test_starts = torch.arange(len(test) - WINDOW, device=DEV)
    y_pred = predict(model, test, test_starts).cpu().numpy()
    np.savez_compressed(out / f"{name}.npz", y_pred=y_pred,
                        y_true=test[WINDOW:, 0].cpu().numpy())
    return {"channel": name, "seed": seed, "epochs": epoch + 1, "val_mse": best}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", nargs="*")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=42,
                    help="42 is the original run; other seeds go to predictions_seed<N>/")
    a = ap.parse_args()
    out = OUT if a.seed == 42 else OUT.with_name(f"predictions_seed{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    names = a.channels or sorted(p.stem for p in (NPY / "train").glob("*.npy"))
    log = ROOT / "results" / ("training_log.jsonl" if a.seed == 42
                              else f"training_log_seed{a.seed}.jsonl")
    print("device", DEV, "seed", a.seed, "out", out.name, "channels", len(names), flush=True)
    for i, name in enumerate(names, 1):
        if (out / f"{name}.npz").exists() and not a.force:
            continue                                   # resume after interruption
        t = time.time()
        rec = train_channel(name, a.epochs, a.patience, a.seed, out)
        rec["seconds"] = round(time.time() - t, 1)
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i}/{len(names)}]", rec, flush=True)
