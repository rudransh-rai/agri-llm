"""(Re)start the KrishiMitra API inside Colab: Ollama + model, server.py with the API key, and a public HTTPS tunnel.

Run in a Colab cell (API_KEY set earlier in the notebook):
    import os; os.environ.update(KRISHIMITRA_API_KEY=API_KEY)
    !python3 /content/agri-llm/colab/start_api.py
Every process is started in its own session, so stopping/interrupting a notebook cell does not kill the API.
Safe to run again: it only starts what is not already running.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = os.environ.get("KRISHIMITRA_API_KEY", "").strip()
if not KEY:
    sys.exit("KRISHIMITRA_API_KEY is not set: run the API key cell first")


def up(url):
    try:
        urllib.request.urlopen(url, timeout=3)
        return True
    except Exception:
        return False


def wait(url, secs=60):
    for _ in range(secs):
        if up(url):
            return True
        time.sleep(1)
    return False


def bg(cmd, log, env=None, cwd=None):
    return subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            start_new_session=True)


# 1. Ollama
if not up("http://127.0.0.1:11434/api/version"):
    bg(["ollama", "serve"], "/tmp/ollama.log",
       env=dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_KEEP_ALIVE="-1", OLLAMA_NUM_PARALLEL="4"))
    if not wait("http://127.0.0.1:11434/api/version"):
        sys.exit("Ollama did not start; see /tmp/ollama.log")
print("Ollama running")

# 2. model
if "krishimitra:v2" not in subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout:
    subprocess.run(["ollama", "create", "krishimitra:v2", "-f", "Modelfile"], cwd=REPO, check=True,
                   stdout=subprocess.DEVNULL)
urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:11434/api/generate",
    json.dumps({"model": "krishimitra:v2", "prompt": "hi", "stream": False}).encode(),
    {"Content-Type": "application/json"}), timeout=300).read()
print("Model loaded on GPU")

# 3. API server (restart so it always uses the current key)
subprocess.run(["pkill", "-f", "server.py --host 127.0.0.1 --port 8000"])
time.sleep(1)
bg([sys.executable, "-X", "utf8", "server.py", "--host", "127.0.0.1", "--port", "8000"], "/tmp/server.log",
   env=dict(os.environ, KRISHIMITRA_API_KEY=KEY), cwd=REPO)
if not wait("http://127.0.0.1:8000/health", 30):
    sys.exit("API did not start; see /tmp/server.log")
print("API running")

# 4. public tunnel (new address each time)
if not os.path.exists("/usr/local/bin/cloudflared"):
    subprocess.run(["wget", "-q", "-O", "/usr/local/bin/cloudflared",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
    os.chmod("/usr/local/bin/cloudflared", 0o755)
subprocess.run(["pkill", "-f", "cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000"])
bg(["cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"], "/tmp/tunnel.log")
for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/tmp/tunnel.log").read())
    if m:
        open("/tmp/api_url.txt", "w").write(m.group(0))
        print("\nPUBLIC API URL:", m.group(0))
        print("OpenAI base_url:", m.group(0) + "/v1")
        break
    time.sleep(1)
else:
    sys.exit("Tunnel did not start; see /tmp/tunnel.log")
