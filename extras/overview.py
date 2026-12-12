"""All-channels overview: one tile per labeled channel, read from the saved result tables."""
import pandas as pd
import streamlit as st

GREEN, AMBER, RED = "🟢", "🟡", "🔴"


def result_label(method, model, ensemble_name):
    """Map the sidebar choice to the method name used in results/*.csv."""
    if method == "z-score baseline":
        return method
    return ("Ensemble" if model == ensemble_name else "LSTM") + method[len("LSTM"):]


@st.cache_data
def channel_table(res_dir, label):
    """Per channel: spacecraft, anomalies, found, false alarms (same numbers as the scoring)."""
    ev = pd.read_csv(res_dir / "events.csv")
    fa = pd.read_csv(res_dir / "false_alarms.csv")
    ev, fa = ev[ev.method == label], fa[fa.method == label]
    t = ev.groupby("channel").agg(craft=("craft", "first"), anomalies=("found", "size"),
                                  found=("found", "sum"))
    t["false_alarms"] = fa.set_index("channel").fp.reindex(t.index).fillna(0).astype(int)
    t["found"] = t.found.astype(int)
    return t


def status(row):
    if row.found == row.anomalies and row.false_alarms == 0:
        return GREEN
    if row.found == 0:
        return RED
    return AMBER


def _order(c):
    letter, num = c.split("-")
    return letter, int(num)


def _pick(craft, chan):
    st.session_state["sc"] = craft
    st.session_state["chan"] = chan
    st.session_state["picked_note"] = chan


def render(res_dir, method, model, ensemble_name, per_row=6):
    label = result_label(method, model, ensemble_name)
    t = channel_table(res_dir, label)
    if t.empty:
        st.warning(f"No saved results for '{label}'. Run src/evaluate.py first.")
        return
    t["status"] = [status(r) for r in t.itertuples()]
    note = st.session_state.pop("picked_note", None)
    if note:
        st.success(f"Channel {note} is now selected. Open the **Channel** tab to see it.")

    c = st.columns(4)
    c[0].metric("Channels", len(t))
    c[1].metric(f"{GREEN} All found, no false alarms", int((t.status == GREEN).sum()))
    c[2].metric(f"{AMBER} Mixed", int((t.status == AMBER).sum()))
    c[3].metric(f"{RED} Nothing found", int((t.status == RED).sum()))
    st.caption(f"Detector: **{label}**. Each tile shows anomalies found / labeled, and false "
               "alarms after the ⚠ sign. Click a tile to select that channel. "
               "Channel T-10 has no expert labels, so it is not scored or shown.")

    for craft, title in (("SMAP", "SMAP satellite"), ("MSL", "Curiosity rover (MSL)")):
        sub = t[t.craft == craft]
        if sub.empty:
            continue
        st.subheader(f"{title}: {len(sub)} channels")
        names = sorted(sub.index, key=_order)
        for i in range(0, len(names), per_row):
            cols = st.columns(per_row)
            for col, name in zip(cols, names[i:i + per_row]):
                r = sub.loc[name]
                text = f"{r.status} {name}  {r.found}/{r.anomalies}"
                if r.false_alarms:
                    text += f" ⚠{r.false_alarms}"
                col.button(text, key=f"tile-{name}", on_click=_pick, args=(craft, name),
                           use_container_width=True,
                           help=f"{r.found} of {r.anomalies} anomalies found, "
                                f"{r.false_alarms} false alarms")
