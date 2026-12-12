"""Judge Tour: steps through the 5-minute demo script and sets the sidebar for each step."""
import streamlit as st

WINDOWED, SINGLE = "LSTM + NASA windows", "Single LSTM (seed 42)"

# Each step: what to look at, what to say, and the sidebar settings it needs (None = keep).
STEPS = [
    dict(title="The problem", tab="Channel",
         say="A spacecraft sends thousands of sensor readings. Humans cannot watch them all, "
             "and a missed fault can end a mission. We built a system that learns normal "
             "behaviour and flags what breaks the pattern.",
         look="The two charts: real telemetry on top, prediction error below.",
         sc="SMAP", chan="S-1", method=WINDOWED, model=SINGLE),
    dict(title="Real NASA data, and the idea", tab="Channel",
         say="This is real telemetry from NASA's SMAP satellite, with anomalies labeled by "
             "experts. The LSTM reads the last 250 steps and predicts the next value. If "
             "reality is far from the prediction, something may be wrong. It never trains on "
             "the anomaly labels.",
         look="Orange band = expert-labeled anomaly. Red band = our flag. They overlap.",
         sc="SMAP", chan="S-1", method=WINDOWED, model=SINGLE),
    dict(title="The simple rule misses it", tab="Channel",
         say="A simple fixed limit, the z-score rule, misses this anomaly completely.",
         look="'Anomalies found' drops to 0 of 1 with the z-score baseline.",
         sc="SMAP", chan="S-1", method="z-score baseline", model=SINGLE),
    dict(title="Replay", tab="Replay",
         say="This replays recorded data. The thresholds were computed from the whole file, "
             "so it is a replay, not real-time detection.",
         look="Open the Replay tab and press Play. The status turns red at the flag.",
         sc="SMAP", chan="S-1", method=WINDOWED, model=SINGLE),
    dict(title="Same method on the Curiosity rover", tab="Channel",
         say="The same method on the Curiosity rover finds a contextual anomaly: a value that "
             "is normal in general but wrong at that moment.",
         look="T-12: the anomaly is found, with no false alarms.",
         sc="MSL", chan="T-12", method=WINDOWED, model=SINGLE),
    dict(title="Overall results", tab="Overall results",
         say="The baseline raises 974 false alarms. We find 66 of 104 anomalies with only 11. "
             "We checked this on 3 separately trained models, and all three agree.",
         look="Open 'Overall results', then 'All channels' for the whole fleet at a glance.",
         sc=None, chan=None, method=WINDOWED, model=SINGLE),
    dict(title="Honest limits", tab="Channel",
         say="Here we miss all three anomalies. On recall we are still below NASA's paper: "
             "64% against 80%.",
         look="P-1: 0 of 3 found. Being honest about limits builds trust.",
         sc="SMAP", chan="P-1", method=WINDOWED, model=SINGLE),
    dict(title="Close", tab="Channel",
         say="Next we would try longer predictions and more seeds. The same idea could be "
             "tried on other machines that produce sensor data. Thank you!",
         look="Invite questions. The Assistant tab can explain any term.",
         sc=None, chan=None, method=None, model=None),
]


def go(i):
    """Callback: runs before the page redraws, so sidebar widgets pick up the new values."""
    i = max(0, min(i, len(STEPS) - 1))
    s = STEPS[i]
    for key in ("sc", "chan", "method", "model"):
        if s[key] is not None:
            st.session_state[key] = s[key]
    st.session_state["tour"] = i


def stop():
    st.session_state.pop("tour", None)


def start_button():
    st.button("▶ Start Judge Tour", on_click=go, args=(0,), type="primary",
              use_container_width=True,
              help="Walks through the 5-minute demo and sets the sidebar for each step.")


def panel():
    i = st.session_state.get("tour")
    if i is None:
        return
    s = STEPS[i]
    with st.container(border=True):
        st.markdown(f"**Judge Tour · step {i + 1} of {len(STEPS)}: {s['title']}**  "
                    f"· open the **{s['tab']}** tab")
        st.progress((i + 1) / len(STEPS))
        st.markdown(f"🗣️ *\"{s['say']}\"*")
        st.caption(f"👀 {s['look']}")
        c = st.columns([1, 1, 1, 5])
        c[0].button("◀ Back", on_click=go, args=(i - 1,), disabled=i == 0, key="tour-back")
        c[1].button("Next ▶", on_click=go, args=(i + 1,), disabled=i == len(STEPS) - 1,
                    type="primary", key="tour-next")
        c[2].button("✖ End", on_click=stop, key="tour-end")
