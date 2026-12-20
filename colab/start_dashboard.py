"""Start the KrishiMitra chat dashboard (Streamlit) inside Colab and give it a public HTTPS link.

Run in a Colab cell after the API cells:  !python3 /content/agri-llm/colab/start_dashboard.py
The dashboard talks to the API on the same machine (http://127.0.0.1:8000). It does NOT contain the API key:
whoever opens the link must type the key in the sidebar, so the link alone gives no access to the model.
"""
import os
import re
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8501

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "streamlit", "requests"], check=True)

env = dict(os.environ, KRISHIMITRA_URL="http://127.0.0.1:8000", KRISHIMITRA_HOST_LABEL="Google Colab · T4 GPU")
env.pop("KRISHIMITRA_API_KEY", None)  # never pre-fill the key on a public dashboard
subprocess.Popen([sys.executable, "-m", "streamlit", "run", os.path.join(REPO, "chat_app.py"),
                  "--server.port", str(PORT), "--server.address", "127.0.0.1", "--server.headless", "true",
                  "--browser.gatherUsageStats", "false"],
                 cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=open("/tmp/dashboard.log", "w"), stderr=subprocess.STDOUT,
                 start_new_session=True)  # keeps running after this script exits

for _ in range(60):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=2)
        print("Dashboard running")
        break
    except Exception:
        time.sleep(1)
else:
    sys.exit("Dashboard did not start; see /tmp/dashboard.log")

if not os.path.exists("/usr/local/bin/cloudflared"):
    subprocess.run(["wget", "-q", "-O", "/usr/local/bin/cloudflared",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
    os.chmod("/usr/local/bin/cloudflared", 0o755)
subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                 stdin=subprocess.DEVNULL, stdout=open("/tmp/dashboard_tunnel.log", "w"), stderr=subprocess.STDOUT,
                 start_new_session=True)

for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/tmp/dashboard_tunnel.log").read())
    if m:
        print("\nDASHBOARD LINK:", m.group(0))
        print("Open it, paste your API key in the sidebar, and start asking questions.")
        break
    time.sleep(1)
else:
    sys.exit("Tunnel did not start; see /tmp/dashboard_tunnel.log")
