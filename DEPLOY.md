# Hackathon add-ons: how to use them

Nothing here changes training, detection or the results. The 10 tests still pass and
`results/*.csv` are byte-for-byte unchanged. The original `app.py` is saved in
`_backup_before_features/`.

## What's new in the dashboard

| Feature | Where |
|---|---|
| **Judge Tour**: steps through the 5-minute script and sets the sidebar for you | Sidebar, red button at the top |
| **All channels**: 81 tiles, green/amber/red; click one to open it | "All channels" tab |
| **Phone alerts**: a notification when the replay reaches a flag | "Replay" tab → "📱 Phone alerts during replay" |
| **Mission Assistant chatbot** | "💬 Ask the assistant" tab |
| **QR code to open the dashboard on phones** | Sidebar → "📱 Open on your phone" |

## 1. Phone alerts (5 minutes, free)

1. Install **ntfy** on your phone (Play Store / App Store). No account needed.
2. Start the dashboard, open **Replay**, open **📱 Phone alerts during replay**.
3. In the app tap **+** and type the topic shown there, or scan the QR code.
4. Press **Send a test notification**. Your phone should buzz.
5. Tick the box, choose S-1, and press **Play**.

The topic name is random and saved in `.streamlit/alert_topic.txt`, so your phone stays
subscribed between runs. Alerts need internet and always say "REPLAY".

## 2. Chatbot: online mode (optional)

Without a key, the assistant uses ready-made answers from the judge Q&A. That works
offline and is the safe choice for the demo.

For free-form answers by Claude, create `.streamlit/secrets.toml` with:

```toml
ANTHROPIC_API_KEY = "your key from console.anthropic.com"
```

Then restart the dashboard. The caption in the tab turns to "🟢 Online". Cost is a fraction
of a cent per question. If the Wi-Fi fails, turn on **Assistant: offline answers only** in
the sidebar. Never commit `secrets.toml`: it is already in `.gitignore`.

## 3. Put it online for judges' phones (Streamlit Community Cloud, free)

**Easiest:** the GitHub repository `Spacecraft_Anomaly_Detection-` already contains the small
data, so you can deploy it directly: skip steps 1 and 2 and pick that repository in step 3.
(`python tools/make_repo.py` rebuilds the repository folder `D:\Spacecraft_Anomaly_Detection`.)

1. Or build the even smaller dashboard-only copy (10.8 MB instead of 340 MB):

   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" tools\make_deploy_bundle.py
   ```

2. Install **GitHub Desktop**, sign in, and choose *File → Add local repository →*
   `D:\Nasa-Spacecraft-Anomaly\deploy_bundle` → *create a repository* → *Publish repository*.
   You can keep it private.
3. Go to **share.streamlit.io**, sign in with GitHub, *Create app*, pick the repository,
   main file `app.py`. In *Advanced settings* choose **Python 3.11**.
   - Optional: in *Secrets*, add `ANTHROPIC_API_KEY = "..."` for the online assistant.
4. When it is live, copy the link (…streamlit.app). In the app's *Settings → Secrets*, add
   `PUBLIC_URL = "https://….streamlit.app"`. The sidebar box then shows a QR code
   permanently. Put the same QR on your slide.

## 4. Backup (in case anything fails)

- **Images**: `backup_images/` has the 5 demo charts (S-1, S-1 baseline, E-10, T-12, P-1).
  Rebuild with `python tools/make_backup_images.py`.
- **Video**: start the dashboard, press **Win + Alt + R** (Xbox Game Bar) or use the
  Snipping Tool's record button (**Win + Shift + R**), and run the Judge Tour once
  (about 2 minutes). Press the same keys to stop. The video is saved in `Videos\Captures`.

## Undo everything

Copy `_backup_before_features/app.py` over `app.py`. The add-ons live only in `extras/`,
`tools/` and this file.
