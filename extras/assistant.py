"""'Ask the Mission Assistant' tab.

Online: Claude answers from the project's own documents and the channel on screen.
Offline (no key, or no internet): ready-made answers from the project's judge Q&A.
"""
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from extras.share import secret

try:
    import anthropic
except ImportError:
    anthropic = None

MODEL = "claude-opus-5-5"
ROOT = Path(__file__).resolve().parents[1]

RULES = """You are the Mission Assistant inside a hackathon dashboard about spacecraft anomaly
detection on NASA telemetry. Judges and visitors ask you questions.

How to answer:
- Use ONLY the project facts below and the "current screen" note. If a fact is not there, say
  you don't know rather than guessing. Never invent numbers.
- Plain words for a non-expert. Usually 2 to 5 short sentences. Define jargon the first time.
- Be honest about limits. Never claim: that it is better than NASA, that it detects in real
  time, that it has "86% accuracy" (85.7% is precision), or that it beats the baseline at
  everything (the z-score baseline is better on point anomalies).
- The Replay tab replays recorded data; thresholds come from the whole file.
- If asked who built it or whether AI helped, say an AI coding assistant helped build it and
  the team can explain the details.
"""


def _read(name):
    try:
        return (ROOT / name).read_text(encoding="utf-8")
    except OSError:
        return ""


@st.cache_data
def project_facts():
    parts = [RULES, "# Project facts", _read("README.md"), _read("Project_Overview.md")]
    m = ROOT / "results" / "metrics.csv"
    if m.exists():
        parts += ["# results/metrics.csv", pd.read_csv(m).to_csv(index=False)]
    return "\n\n".join(p for p in parts if p)


def screen_note(ctx):
    """Short description of what is on screen, so 'this chart' questions make sense."""
    evs = "; ".join(f"{s}-{e} ({k}, {'found' if h else 'missed'})"
                    for (s, e, k), h in zip(ctx["events"], ctx["hits"])) or "none"
    flags = "; ".join(f"{s}-{e}" for s, e in ctx["flags"]) or "none"
    return (f"Current screen: spacecraft {ctx['craft']}, channel {ctx['channel']}, detector "
            f"'{ctx['method']}', model '{ctx['model']}'. Expert-labeled anomalies (test steps): "
            f"{evs}. Model flags: {flags}. Found {sum(ctx['hits'])} of {len(ctx['events'])}, "
            f"false alarms {ctx['fp']}.")


# ---------------------------------------------------------------- offline answers

FAQ = [
    (("lstm", "why lstm", "neural", "network"),
     "The data is a sequence, and an LSTM is a neural network that remembers earlier steps. "
     "It reads the last 250 readings and predicts the next one."),
    (("fixed", "limit", "z-score", "zscore", "baseline", "simple rule"),
     "A fixed limit cannot see context. The z-score baseline flags anything more than 3 "
     "standard deviations from the training average. It finds only 23% of contextual "
     "anomalies and raises 974 false alarms. Our best detector raises 11."),
    (("train on", "labels", "cheat", "anomalies in training", "trained on"),
     "No. Training never uses the anomaly labels; the model learns from normal training "
     "telemetry only. Labels are used at the end for scoring. One pruning bug was fixed "
     "after a first score, and that fix was confirmed without labels."),
    (("tune", "tuned", "test answers"),
     "NASA windows were not tuned on the test answers. We used NASA's default settings and "
     "ran it once. To be fully honest: NASA chose those defaults on this same dataset."),
    (("nasa windows", "windows", "local"),
     "Instead of one threshold for the whole file, each stretch is judged against its own "
     "recent errors, as in NASA's public telemanom code."),
    (("one model per", "per channel", "82 models", "why 82"),
     "Every sensor behaves differently, so each of the 82 channels gets its own small LSTM."),
    (("recall", "64", "higher", "below the paper", "paper", "80%"),
     "Recall is 63.5%: we find about 2 of every 3 anomalies. We favour few false alarms. "
     "NASA's paper reaches 80% recall with a fuller setup that differs in details, such as "
     "how predictions are made and combined."),
    (("precision and recall", "precision recall", "recall and precision"),
     "Precision: of the alarms raised, how many were real? Ours is 85.7%, about 6 of every 7. "
     "Recall: of the real anomalies, how many did we find? Ours is 63.5%, about 2 of every 3. "
     "We favour few false alarms, so precision is higher than recall."),
    (("precision",),
     "Precision answers: of the alarms raised, how many were real? Ours is 85.7%, so about "
     "6 of every 7 alarms are real anomalies."),
    (("f1",),
     "F1 is one number that balances precision and recall. Higher is better. Our best "
     "detector scores 0.729; the z-score baseline scores 0.100."),
    (("real time", "real-time", "live"),
     "No. The Replay tab shows recorded data, and its thresholds were computed from the whole "
     "file. Live use would need a threshold based only on past data."),
    (("104", "105", "p-2"),
     "Channel P-2 is listed twice with overlapping ranges, so we merged it: 105 rows become "
     "104 anomalies. Channel T-10 has no labels and is not scored."),
    (("stable", "luck", "seed", "seeds", "random"),
     "Yes, the numbers are stable. We trained 3 models with different random seeds, and NASA "
     "windows scored F1 0.73 to 0.75 every time."),
    (("ensemble", "combining", "combine", "average"),
     "Averaging the 3 models (the ensemble) did not help: F1 0.726 against 0.729 for one "
     "model. We report it anyway."),
    (("accuracy",),
     "Accuracy is misleading for rare events: a model that always says 'normal' would look "
     "over 99% accurate and be useless. We use precision, recall and F1 instead."),
    (("cause", "explain", "what broke", "why did it break"),
     "No. It says when to look, not what broke. Engineers then investigate."),
    (("ai", "chatgpt", "claude", "assistant help", "who built"),
     "An AI coding assistant helped build it. The team can explain every part."),
    (("point anomaly", "point"),
     "A point anomaly is a value far outside the normal range, like a body temperature of "
     "45 °C. The z-score baseline is better on these: 77% recall against 67% for NASA windows."),
    (("contextual",),
     "A contextual anomaly is a value that is normal in general but wrong at that moment, like "
     "a winter coat in summer. NASA windows find 58% of them; the z-score baseline finds 23%."),
    (("telemetry",),
     "Telemetry is the stream of sensor readings a spacecraft sends to Earth: temperature, "
     "power, radiation and so on."),
    (("data", "dataset", "smap", "msl", "curiosity"),
     "Real NASA telemetry from the SMAP satellite and the Curiosity rover (MSL), from the "
     "public Kaggle dataset, with 104 anomalies labeled by NASA experts."),
    (("threshold", "red line", "dashed"),
     "The threshold is the line above which a prediction error counts as abnormal. It is "
     "chosen automatically from the errors, without looking at the answers."),
    (("false alarm", "false positive"),
     "A false alarm is a flag where the experts marked no anomaly. Our best detector raises "
     "11 across all channels; the z-score baseline raises 974."),
    (("result", "results", "score", "how good", "performance"),
     "Best detector (LSTM + NASA windows): 66 of 104 anomalies found, 11 false alarms, "
     "precision 85.7%, recall 63.5%, F1 0.729. The z-score baseline found 57 with 974 false "
     "alarms."),
    (("limit", "limits", "weakness", "miss", "fail"),
     "Three honest limits: recall is below NASA's paper (64% vs 80%); the simple baseline is "
     "better on point anomalies; and it is not real time. On channel P-1 it misses all three "
     "anomalies."),
]

CHANNEL_WORDS = ("this chart", "this channel", "this graph", "this plot", "flagged", "red",
                 "orange", "here", "on screen", "what am i", "what do i see", "show")


def _words(text):
    return " " + re.sub(r"[^a-z0-9%\- ]+", " ", text.lower()) + " "


def offline_answer(question, ctx):
    q = _words(question)
    if any(f" {w} " in q for w in CHANNEL_WORDS):
        return ("On screen: " + screen_note(ctx).removeprefix("Current screen: ") +
                " Orange bands are expert-labeled anomalies; red bands are the model's flags. "
                "A flag that overlaps an orange band counts as a find.")
    best, best_score = None, 0
    for keys, answer in FAQ:
        score = sum(len(k) for k in keys if f" {k} " in q or (len(k) > 4 and k in q))
        if score > best_score:
            best, best_score = answer, score
    if best:
        return best
    return ("I only have ready-made answers right now. Try asking about: the LSTM, the "
            "baseline, precision, recall, false alarms, real time, or what this chart shows.")


# ---------------------------------------------------------------- online answers

def online_ready():
    if anthropic is None or st.session_state.get("offline_only"):
        return False
    return bool(secret("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


@st.cache_resource
def _client(key):
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def claude_stream(history, ctx, out):
    """Yield answer text as it arrives. Falls back to the offline answer on errors."""
    question = history[-1]["content"]
    client = _client(secret("ANTHROPIC_API_KEY"))
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=[{"type": "text", "text": project_facts(),
                     "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": screen_note(ctx)}],
            messages=history[-12:],
        ) as stream:
            for text in stream.text_stream:
                yield text
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield "\n\n_(The assistant declined this question.)_"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(Answer was cut short.)_"
        return
    except anthropic.AuthenticationError:
        note = "The API key was rejected"
    except anthropic.RateLimitError:
        note = "The assistant is busy (rate limit)"
    except anthropic.APIStatusError as e:
        note = f"The assistant returned an error ({e.status_code})"
    except anthropic.APIConnectionError:
        note = "No internet connection"
    out["offline"] = True
    yield f"_{note}, so here is a ready-made answer:_\n\n" + offline_answer(question, ctx)


# ---------------------------------------------------------------- UI

QUICK = ["What does this chart show?", "Why not just use a fixed limit?",
         "What do precision and recall mean?", "Is this real time?"]


def _ask(q):
    st.session_state["pending_q"] = q


def render(ctx):
    online = online_ready()
    st.markdown("Ask anything about the project, or about the channel on screen.")
    st.caption(("🟢 Online: answers by Claude from the project's own documents."
                if online else
                "⚪ Offline: ready-made answers from the project's judge Q&A. "
                "Add ANTHROPIC_API_KEY to .streamlit/secrets.toml for free-form answers.")
               + " Answers can be wrong; the numbers in the other tabs are the reference.")
    cols = st.columns(len(QUICK))
    for col, q in zip(cols, QUICK):
        col.button(q, on_click=_ask, args=(q,), use_container_width=True, key=f"quick-{q}")

    chat = st.session_state.setdefault("chat", [])
    box = st.container(height=430)
    for m in chat:
        box.chat_message(m["role"]).markdown(m["content"])

    typed = st.chat_input("Ask the Mission Assistant…", key="chat_box")
    q = typed or st.session_state.pop("pending_q", None)
    if q:
        chat.append({"role": "user", "content": q})
        box.chat_message("user").markdown(q)
        with box.chat_message("assistant"):
            if online:
                out = {}
                answer = st.write_stream(claude_stream(chat, ctx, out))
                if isinstance(answer, list):
                    answer = "".join(str(a) for a in answer)
            else:
                answer = offline_answer(q, ctx)
                st.markdown(answer)
        chat.append({"role": "assistant", "content": answer})
    if chat and st.button("Clear chat", key="chat-clear"):
        st.session_state["chat"] = []
        st.rerun()
