"""QR codes, so judges can open the dashboard (or subscribe to alerts) from their phones."""
import io
import os

import streamlit as st

try:
    import segno
except ImportError:                              # QR codes are optional
    segno = None


def secret(name):
    """Environment variable first, then .streamlit/secrets.toml; '' when neither is set."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:                            # no secrets file
        return ""


def qr(link, caption=None, scale=6):
    if not link:
        return
    if segno is None:
        st.code(link, language=None)
        st.caption("Install `segno` to show a QR code here.")
        return
    buf = io.BytesIO()
    segno.make(link, error="m").save(buf, kind="png", scale=scale, border=2)
    st.image(buf.getvalue(), caption=caption or link, width=220)


def phone_panel():
    """Sidebar box: QR code for the public dashboard link."""
    with st.expander("📱 Open on your phone"):
        link = secret("PUBLIC_URL")
        if not link:
            link = st.text_input("Public dashboard link", placeholder="https://….streamlit.app",
                                 help="Paste the link after deploying (see DEPLOY.md). Or set "
                                      "PUBLIC_URL in .streamlit/secrets.toml.")
        if link:
            qr(link, "Scan to open the dashboard")
        else:
            st.caption("After you deploy, paste the link here and judges can scan it.")
