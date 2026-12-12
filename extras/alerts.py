"""Phone alerts through ntfy.sh: free, no account. Install the ntfy app and subscribe to the topic.

The topic name is random, so only people who know it receive the alerts. Messages
contain only the channel, step and detector name, never personal data.
"""
import os
import secrets
import threading
from pathlib import Path

import requests

SERVER = "https://ntfy.sh"
TOPIC_FILE = Path(__file__).resolve().parents[1] / ".streamlit" / "alert_topic.txt"


def topic():
    """NTFY_TOPIC env var if set, else a random topic saved once so the phone stays subscribed."""
    env = os.environ.get("NTFY_TOPIC", "").strip()
    if env:
        return env
    try:
        saved = TOPIC_FILE.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    except OSError:
        pass
    new = "nasa-anomaly-" + secrets.token_hex(5)
    try:
        TOPIC_FILE.parent.mkdir(exist_ok=True)
        TOPIC_FILE.write_text(new, encoding="utf-8")
    except OSError:
        pass                                    # read-only host: topic lasts this session
    return new


def url(t):
    return f"{SERVER}/{t}"


def send(t, title, message, priority="high"):
    """Send one notification. Returns (ok, error text)."""
    try:
        r = requests.post(url(t), data=message.encode("utf-8"), timeout=6,
                          headers={"Title": title, "Priority": priority,
                                   "Tags": "rotating_light,satellite"})
        r.raise_for_status()
        return True, ""
    except requests.RequestException as e:
        return False, str(e)


def send_background(t, title, message, log):
    """Send without pausing the replay; the outcome is appended to `log`."""
    def run():
        log.append(send(t, title, message))
    threading.Thread(target=run, daemon=True).start()


def anomaly_text(craft, channel, step, detector):
    title = f"Anomaly flagged: {channel}"
    message = (f"REPLAY of recorded NASA data (not live). {craft} channel {channel}: "
               f"anomaly flagged at step {step}. Detector: {detector}.")
    return title, message
