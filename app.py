"""Dashboard over saved predictions. Run: python -m streamlit run app.py"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detect import WINDOW, detect_lstm, detect_windows, detect_zscore, overlaps, score
from evaluate import NPY, RES, has_ensemble, load_ensemble, load_events, load_pred
sys.path.insert(1, str(ROOT))
from extras import alerts, assistant, overview, share, tour  # demo add-ons, no detection logic

st.set_page_config(page_title="Spacecraft Anomaly Detection", page_icon="🛰️", layout="wide")
SINGLE, ENSEMBLE = "Single LSTM (seed 42)", "3-seed ensemble"
WINDOWED = "LSTM + NASA windows"


@st.cache_data
def labels():
    return load_events()


@st.cache_data(ttl=60)
def ensemble_ready(names):
    return has_ensemble(names)


@st.cache_data
def channel(name, model):
    load = lambda part: np.load(NPY / part / f"{name}.npy", allow_pickle=False)[:, 0]
    y_true, y_pred = load_ensemble(name) if model == ENSEMBLE else load_pred(name)
    return load("train"), load("test"), y_true, y_pred


@st.cache_data
def detect(name, model, method):
    """Flags, smoothed error, upper threshold (scalar or per step), lower threshold or None."""
    train, test, y_true, y_pred = channel(name, model)
    if method == WINDOWED:
        return detect_windows(y_true, y_pred)
    seqs, e, eps = detect_lstm(y_true, y_pred, do_prune=method != "LSTM, no pruning")
    if method == "z-score baseline":
        seqs = detect_zscore(train, test)
    return seqs, e, eps, None


def figure(test, y_pred, e, eps, pred, events, lo, hi, show_labels, threshold=True, low=None):
    """Draw steps lo..hi only, so playback never shows the future."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True)
    t = np.arange(lo, hi)
    a.plot(t, test[lo:hi], color="#4b5563", lw=.9, label="telemetry")
    p0 = max(lo, WINDOW)
    tp = np.arange(p0, max(p0, hi))
    a.plot(tp, y_pred[tp - WINDOW], color="#2563eb", lw=.9, label="LSTM prediction")
    b.plot(tp, e[tp - WINDOW], color="#7c3aed", lw=1, label="smoothed error")
    if threshold and np.ndim(eps):                 # local thresholds change along the file
        b.plot(tp, eps[tp - WINDOW], color="#111827", ls="--", lw=1, label="local threshold")
        if low is not None and not np.isnan(low[tp - WINDOW]).all():
            b.plot(tp, low[tp - WINDOW], color="#6b7280", ls=":", lw=1,
                   label="low-error threshold")
    elif threshold:
        b.axhline(eps, color="#111827", ls="--", lw=1, label="dynamic threshold")
    first = True
    for s, en in pred:
        if s < hi and en >= lo:
            b.axvspan(max(s, lo), min(en, hi) + 1, color="#dc2626", alpha=.45,
                      label="flagged by model" if first else None)
            first = False
    if show_labels:
        first = True
        for s, en, _ in events:
            if s < hi and en >= lo:
                a.axvspan(max(s, lo), min(en, hi), color="#f59e0b", alpha=.3,
                          label="expert-labeled anomaly" if first else None)
                first = False
    for ax in (a, b):
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    a.set_ylabel("value (scaled)")
    b.set_ylabel("error")
    b.set_xlabel("test time step")
    fig.tight_layout()
    return fig


def show(slot, fig):
    slot.pyplot(fig)
    plt.close(fig)


events, craft = labels()
st.title("🛰️ Spacecraft Anomaly Detection")
st.caption("An LSTM predicts NASA telemetry one step ahead; large prediction errors are flagged.")

with st.sidebar:
    tour.start_button()
    # Keys let the Judge Tour and the All-channels tiles set these choices.
    sc = st.radio("Spacecraft", ["SMAP", "MSL"], horizontal=True, key="sc",
                  help="SMAP is a satellite; MSL is the Curiosity rover.")
    names = sorted((c for c in events if craft[c] == sc),
                   key=lambda c: (c.split("-")[0], int(c.split("-")[1])))
    if st.session_state.get("chan") not in names:      # same default as before: E-10, else first
        st.session_state["chan"] = "E-10" if "E-10" in names else names[0]
    name = st.selectbox("Channel", names, key="chan")
    method = st.radio("Detector", ["LSTM + pruning", "LSTM, no pruning", WINDOWED,
                                   "z-score baseline"], key="method",
                      help="NASA windows: thresholds set locally along the file, using the "
                           "default settings of NASA's public telemanom code.")
    models = [SINGLE, ENSEMBLE] if ensemble_ready(tuple(events)) else [SINGLE]
    if st.session_state.get("model") not in models:
        st.session_state["model"] = models[0]
    model = st.radio("Model", models, disabled=method == "z-score baseline", key="model",
                     help="The ensemble averages the predictions of 3 LSTMs trained with "
                          "different random seeds.")
    show_labels = st.checkbox("Show expert labels", True)
    st.divider()
    share.phone_panel()
    st.toggle("Assistant: offline answers only", key="offline_only",
              help="Use if the venue Wi-Fi is unreliable. Ready-made answers, no internet.")

tour.panel()
tab_chan, tab_live, tab_res, tab_all, tab_ask = st.tabs(
    ["Channel", "Replay", "Overall results", "All channels", "💬 Ask the assistant"])
train, test, y_true, y_pred = channel(name, model)
evs = events[name]
seqs, e, eps, low = detect(name, model, method)
hits, fp = score(seqs, [(s, en) for s, en, _ in evs])

with tab_chan:
    c = st.columns(3)
    c[0].metric("Anomalies found", f"{sum(hits)} of {len(evs)}")
    c[1].metric("Missed", len(evs) - sum(hits))
    c[2].metric("False alarms", fp)
    lo, hi = st.slider("Time range", 0, len(test), (0, len(test)), key=f"range-{name}")
    if hi - lo < 10:
        st.info("Widen the time range to see the plot.")
    else:
        show(st, figure(test, y_pred, e, eps, seqs, evs, lo, hi, show_labels, low=low))
    if method == WINDOWED:
        st.caption("Each stretch of the file is judged against its own recent errors, so the "
                   "threshold moves. The dotted line (when shown) flags errors that are "
                   "unusually LOW. Flags are widened by 100 steps, as in NASA's code. "
                   "The first 500 steps of long files are not checked (too little history).")
    if method == "z-score baseline":
        st.caption("Red marks are z-score flags on the raw signal. The error curve and dashed line "
                   "belong to the LSTM and are shown for reference.")
    st.subheader("Expert-labeled anomalies")
    st.dataframe(pd.DataFrame([{"start": s, "end": en, "type": k, "found": "Yes" if h else "No"}
                               for (s, en, k), h in zip(evs, hits)]), hide_index=True)
    st.subheader("Model flags")
    if seqs:
        st.dataframe(pd.DataFrame([{"start": s, "end": en, "result": "Real anomaly" if any(
            overlaps((s, en), ev[:2]) for ev in evs) else "False alarm"} for s, en in seqs]),
            hide_index=True)
    else:
        st.write("No flags on this channel.")

with tab_live:
    st.caption("Replays recorded test data. The threshold and flags were computed from the whole "
               "file, so this is a visual replay, not real-time detection.")
    near = max(0, (evs[0][0] if evs else 0) - 400)
    start = st.number_input("Start at step", 0, len(test) - 100, min(near, len(test) - 100),
                            key=f"start-{name}")
    length = st.slider("Steps to play", 200, 2000, 1000, 100)
    with st.expander("📱 Phone alerts during replay"):
        topic = alerts.topic()
        alert_on = st.checkbox("Send a phone notification when the replay reaches a flag",
                               key="alert_on")
        st.markdown(f"1. Install the free **ntfy** app (Android / iPhone).  \n"
                    f"2. Tap **+** and subscribe to topic **`{topic}`** (or scan the code).  \n"
                    f"3. Tick the box above and press Play.")
        share.qr(alerts.url(topic), "Scan to subscribe in ntfy", scale=4)
        st.caption("Needs internet. Alerts say REPLAY, because this is recorded data.")
        if st.button("Send a test notification"):
            ok, err = alerts.send(topic, "Test from the anomaly dashboard",
                                  "Test notification. Phone alerts are working.", "default")
            (st.success("Sent. Check your phone.") if ok else
             st.error(f"Could not send: {err}"))
    if st.button("Play", type="primary"):
        status, slot, stop = st.empty(), st.empty(), min(len(test), int(start) + length)
        frames = np.unique(np.append(np.arange(int(start) + 50, stop, 50), stop))
        alerted, sent = set(), []
        for now in frames:
            now = int(now)
            flagged = any(s < now and en >= now - 50 for s, en in seqs)
            if flagged and alert_on:
                hit = next((s, en) for s, en in seqs if s < now and en >= now - 50)
                if hit not in alerted:                     # one notification per flag
                    alerted.add(hit)
                    alerts.send_background(topic, *alerts.anomaly_text(sc, name, hit[0], method),
                                           sent)
            (status.error if flagged else status.success)(
                f"Step {now}: " + ("ANOMALY FLAGGED" if flagged else "normal")
                + (" · 📱 phone alert" if flagged and alert_on else ""))
            show(slot, figure(test, y_pred, e, eps, seqs, evs, int(start), now, show_labels,
                              low=low))
            time.sleep(.1)

with tab_res:
    m = pd.read_csv(RES / "metrics.csv")
    m = m[m.spacecraft == "All"].set_index("method")
    st.subheader("All 81 labeled channels, 104 anomalies")
    st.dataframe(m[["found", "missed", "false_alarms", "precision", "recall", "f1"]])
    st.subheader("Recall by anomaly type")
    k = pd.read_csv(RES / "recall_by_kind.csv")
    st.dataframe(k.pivot(index="method", columns="kind", values="mean"))
    st.caption("Paper: 87.5% precision, 80.0% recall, with a fuller setup. Pruning received one "
               "fix after first results. NASA windows use telemanom's published defaults, "
               "which NASA chose on this same dataset. See README.")
    stab = RES / "seed_stability.csv"
    if stab.exists():
        st.subheader("Same method, three random seeds")
        st.caption("One model per seed. The spread shows how much of a single run is luck.")
        s = pd.read_csv(stab)
        st.dataframe(s.groupby("detector", sort=False)[["found", "false_alarms", "f1"]]
                     .agg(["min", "max"]))

with tab_all:
    overview.render(RES, method, model, ENSEMBLE)

with tab_ask:
    assistant.render({"craft": sc, "channel": name, "method": method,
                      "model": "not used" if method == "z-score baseline" else model,
                      "events": evs, "hits": hits, "flags": seqs, "fp": fp})
