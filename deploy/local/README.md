# Run KrishiMitra from your own PC (free public HTTPS)

This uses a Cloudflare quick tunnel. Your PC runs Ollama and `server.py`, and Cloudflare gives it a public `https://<random>.trycloudflare.com` address. No account, card or open ports are needed.

## One-time setup

1. Install [Ollama](https://ollama.com) and create the model:
   ```powershell
   ollama create krishimitra:v2 -f Modelfile
   ```
2. Install cloudflared:
   ```powershell
   winget install Cloudflare.cloudflared
   ```
3. Create `.env` in the repo folder containing `KRISHIMITRA_API_KEY=<long random secret>`. It is gitignored, so never commit it.

## Start

```powershell
powershell -ExecutionPolicy Bypass -File deploy\local\start.ps1
```

The public address is printed in a box (`https://....trycloudflare.com`). Press Ctrl+C to stop both the tunnel and the API.

## Call it

```python
from openai import OpenAI
client = OpenAI(base_url="https://<address>.trycloudflare.com/v1", api_key="<key from .env>")
r = client.chat.completions.create(model="krishimitra", messages=[{"role": "user", "content": "gehun kab boyein?"}])
```

## Limits

- **The address changes every time the tunnel restarts.** For a fixed address, create a free Cloudflare account, add a domain, and use a named tunnel (`cloudflared tunnel login`, then `cloudflared tunnel create krishimitra`).
- It only works while the PC is on, awake and online. Set Windows sleep to "Never" while it is serving.
- Quick tunnels have no uptime guarantee. They are fine for development and demos; use a cloud GPU (see `deploy/gcp/`) for real users.
- One laptop GPU answers about 1–2 questions at a time, taking 5–15 seconds each.
