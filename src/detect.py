"""Label-free detection logic plus event-level scoring."""
import numpy as np
import pandas as pd

WINDOW = 250
SPAN = 30
PRUNE = 0.13
BUFFER = 100  # from NASA telemanom: steps near a flag are not 'normal'


def smooth_errors(y_true, y_pred, span=SPAN):
    return pd.Series(np.abs(y_true - y_pred)).ewm(span=span).mean().to_numpy()


def dynamic_threshold(e, zs=np.arange(2.5, 10.5, 0.5)):
    """Choose mean + z*std from the errors alone (Hundman et al., 2018)."""
    mean, std = e.mean(), e.std()
    best, best_score = mean + zs[-1] * std, -np.inf
    if std == 0 or mean == 0:
        return best
    for z in zs:
        eps = mean + z * std
        above = e > eps
        if not above.any():
            continue
        below = e[~above]
        n_seq = np.sum(np.diff(above.astype(int)) == 1) + above[0]
        gain = (mean - below.mean()) / mean + (std - below.std()) / std
        score = gain / (above.sum() + n_seq ** 2)
        if score > best_score:
            best, best_score = eps, score
    return best


def to_sequences(flags, offset=0):
    """Inclusive [start, end] runs of True."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [[int(r[0]) + offset, int(r[-1]) + offset] for r in runs]


def prune(seqs, e, threshold, p=PRUNE, buffer=BUFFER):
    """Keep peaks down to the last relative drop larger than p.

    Sequences are indexed relative to e. The largest unflagged error closes
    the list, so even a single sequence must stand out from normal errors.
    """
    if not seqs:
        return []
    mask = e <= threshold
    for a, b in seqs:                  # smoothed error passes through the threshold here
        mask[max(0, a - buffer):b + buffer + 1] = False
    normal = e[mask]
    floor = normal.max() if len(normal) else 0.0
    return prune_to_floor(seqs, e, floor, p)


def prune_to_floor(seqs, e, floor, p=PRUNE):
    """Rank sequences by peak error; keep them down to the last drop larger than p."""
    if not seqs:
        return []
    ranked = sorted(seqs, key=lambda s: -e[s[0]:s[1] + 1].max())
    peaks = [e[s[0]:s[1] + 1].max() for s in ranked] + [floor]
    keep = 0
    for i in range(len(ranked)):
        if (peaks[i] - peaks[i + 1]) / peaks[i] > p:
            keep = i + 1
    return sorted(ranked[:keep])


def detect_lstm(y_true, y_pred, offset=WINDOW, do_prune=True):
    e = smooth_errors(y_true, y_pred)
    eps = dynamic_threshold(e)
    seqs = to_sequences(e > eps)
    if do_prune:
        seqs = prune(seqs, e, eps)
    return [[a + offset, b + offset] for a, b in seqs], e, eps


# Defaults from NASA's public telemanom code (config.yaml), fixed before scoring:
# errors are judged in local windows of 30 batches x 70 steps that slide 70 steps at a
# time, smoothed with span 70*30*0.05 = 105, flags are widened by 100 steps and pruned
# at 13%. Telemanom also checks unusually LOW errors ("inverse"); so does this.
TM_BATCH, TM_WINDOWS, SD_LIM = 70, 30, 12.0
TM_SPAN = int(TM_BATCH * TM_WINDOWS * 0.05)


def _widen(idx, n, buffer):
    """Indices plus every step within +-buffer of them, clipped to [0, n)."""
    if len(idx) == 0:
        return idx
    out = (idx[:, None] + np.arange(-buffer, buffer + 1)).ravel()
    return np.unique(out[(out >= 0) & (out < n)])


def _runs(idx, n):
    """Runs of consecutive indices, ignoring single steps (as telemanom does)."""
    flags = np.zeros(n, bool)
    flags[idx] = True
    return [s for s in to_sequences(flags) if s[0] != s[1]]


def _window_epsilon(e, mean, std):
    """telemanom ErrorWindow.find_epsilon: label-free choice of z for one window."""
    best, best_score = mean + SD_LIM * std, -np.inf
    if std == 0 or mean == 0:
        return best
    for z in np.arange(2.5, SD_LIM, 0.5):
        eps = mean + z * std
        below = e[e < eps]
        idx = _widen(np.flatnonzero(e >= eps), len(e), BUFFER - 1)
        if len(idx) == 0:
            continue
        n_seq = len(_runs(idx, len(e)))
        gain = (mean - below.mean()) / mean + (std - below.std()) / std
        score = gain / (n_seq ** 2 + len(idx))
        if score >= best_score and n_seq <= 5 and len(idx) < 0.5 * len(e):
            best, best_score = eps, score
    return best


def detect_windows(y_true, y_pred, offset=WINDOW, p=PRUNE):
    """telemanom-style detection with local thresholds.

    Returns flagged sequences, the smoothed error, and per-step upper and lower
    error thresholds (NaN where a step is not checked or the lower line is below 0).
    """
    e = smooth_errors(y_true, y_pred, span=TM_SPAN)
    n = len(e)
    e[:WINDOW] = e[:2 * WINDOW].mean()            # too little history at the start
    w = TM_WINDOWS
    n_win = int((n - TM_BATCH * w) / TM_BATCH)
    while n_win < 0 and w > 1:                    # short channels: shrink the window
        w -= 1
        n_win = int((n - TM_BATCH * w) / TM_BATCH)
    ignore = 0 if n < 1800 else WINDOW if n < 2500 else 2 * WINDOW
    flagged = np.zeros(n, bool)
    upper, lower = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n_win + 1):
        lo = i * TM_BATCH
        hi = n if i == n_win else lo + w * TM_BATCH
        ew, yw = e[lo:hi], y_true[lo:hi]
        # each window decides only its newest batch (the first window decides all of it);
        # w*B - B instead of len-B so the longer last window leaves no unchecked gap
        own = ignore if i == 0 else w * TM_BATCH - TM_BATCH
        mean, std = ew.mean(), ew.std()
        inv = 2 * mean - ew                       # mean + (mean - e)
        eps, eps_inv = _window_epsilon(ew, mean, std), _window_epsilon(inv, mean, std)
        upper[lo + own:hi] = eps
        lower[lo + own:hi] = 2 * mean - eps_inv if 2 * mean - eps_inv > 0 else np.nan
        p95, p5 = np.percentile(yw, [95, 5])
        spread = p95 - p5
        if not (std > .05 * yw.std() or ew.max() > .05 * spread) or not ew.max() > 0.05:
            continue                              # errors too small to matter here
        new = []
        for arr, thr in ((ew, eps), (inv, eps_inv)):
            idx = _widen(np.flatnonzero((arr >= thr) & (arr > .05 * spread)), len(arr), BUFFER)
            idx = idx[idx >= own]
            if len(idx) == 0:
                continue
            normal = np.ones(len(arr), bool)
            normal[idx] = False
            normal &= ~flagged[lo:hi]
            floor = arr[normal].max() if normal.any() else -1e6
            kept = prune_to_floor(_runs(idx, len(arr)), arr, floor, p)
            inside = np.zeros(len(arr), bool)
            for a, b in kept:
                inside[a:b + 1] = True
            new.append(idx[inside[idx]])
        for idx in new:
            flagged[lo + idx] = True
    seqs = [[a + offset, b + offset] for a, b in to_sequences(flagged) if a != b]
    return seqs, e, upper, lower


def detect_zscore(train, test, offset=WINDOW, k=3.0):
    """|x - train mean| > k * train std, on the same steps the LSTM is scored on."""
    flags = np.abs(test[offset:] - train.mean()) > k * train.std()
    return to_sequences(flags, offset)


def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def score(pred, true):
    """Return per-true-event hit flags and the number of false-alarm sequences."""
    hits = [any(overlaps(p, t) for p in pred) for t in true]
    fp = sum(not any(overlaps(p, t) for t in true) for p in pred)
    return hits, fp


def merge_events(events):
    """Merge overlapping (start, end, kind) events, as in the duplicated P-2 rows."""
    out = []
    for s, e, k in sorted(events):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(e, out[-1][1]), out[-1][2])
        else:
            out.append((s, e, k))
    return out
