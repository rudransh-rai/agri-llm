#!/bin/bash
# KrishiMitra VM setup for Google Cloud (Ubuntu 22.04 + NVIDIA GPU).
# Used as the VM's startup-script: runs as root on every boot and only installs what is missing.
# Progress: sudo journalctl -u google-startup-scripts -f     Done marker: /opt/krishimitra/.ready
set -euo pipefail
exec > >(tee -a /var/log/krishimitra-setup.log) 2>&1
echo "=== KrishiMitra setup $(date -Is)"

APP=/opt/krishimitra
REPO=https://github.com/rudransh-rai/agri-llm.git
GGUF_URL=https://huggingface.co/Rudranxh/krishimitra-qwen3-4b/resolve/main/krishimitra-v2-q8_0.gguf
MD=http://metadata.google.internal/computeMetadata/v1/instance
meta() { curl -sf -H "Metadata-Flavor: Google" "$MD/$1" || true; }

export DEBIAN_FRONTEND=noninteractive

# 1. NVIDIA driver (reboots once after install; the script runs again on the next boot)
if ! nvidia-smi >/dev/null 2>&1; then
  if [ ! -e /var/lib/krishimitra-driver-tried ]; then
    touch /var/lib/krishimitra-driver-tried   # only one attempt + reboot, never a reboot loop
    apt-get update -q
    apt-get install -yq ubuntu-drivers-common
    ubuntu-drivers install --gpgpu
    V=$(ls /usr/src | grep -oP '^nvidia-(srv-)?\K[0-9]+' | sort -n | tail -1)
    apt-get install -yq "nvidia-utils-${V}-server" || apt-get install -yq "nvidia-utils-${V}" || true
    echo "driver installed, rebooting"; reboot; exit 0
  fi
  echo "WARNING: no working NVIDIA driver; Ollama will run on CPU (slow)"
else
  nvidia-smi --query-gpu=name,memory.total --format=csv
fi

# 2. packages
apt-get install -yq git python3 curl debian-keyring debian-archive-keyring apt-transport-https >/dev/null
if ! command -v caddy >/dev/null; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q && apt-get install -yq caddy
fi
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh

# keep the model in GPU memory, allow 2 answers at once, listen only on localhost
mkdir -p /etc/systemd/system/ollama.service.d
cat > /etc/systemd/system/ollama.service.d/override.conf <<'EOF'
[Service]
Environment=OLLAMA_HOST=127.0.0.1:11434
Environment=OLLAMA_KEEP_ALIVE=-1
Environment=OLLAMA_NUM_PARALLEL=2
EOF
systemctl daemon-reload && systemctl enable --now ollama && systemctl restart ollama

# 3. code (small files only; adapters/checkpoints in LFS are not needed)
if [ -d "$APP/.git" ]; then git -C "$APP" pull -q; else GIT_LFS_SKIP_SMUDGE=1 git clone -q "$REPO" "$APP"; fi

# 4. model
mkdir -p "$APP/out"
if [ ! -s "$APP/out/krishimitra-v2-q8_0.gguf" ]; then
  curl -fL --retry 5 -o "$APP/out/krishimitra-v2-q8_0.gguf.part" "$GGUF_URL"
  mv "$APP/out/krishimitra-v2-q8_0.gguf.part" "$APP/out/krishimitra-v2-q8_0.gguf"
fi
until curl -sf http://127.0.0.1:11434/api/version >/dev/null; do sleep 2; done
ollama list | grep -q '^krishimitra:v2' || (cd "$APP" && ollama create krishimitra:v2 -f Modelfile)

# 5. API key (generated once, readable only by root)
if [ ! -s /etc/krishimitra.env ]; then
  KEY=$(meta attributes/krishimitra-api-key)
  [ -n "$KEY" ] || KEY="km-$(head -c 24 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 32)"
  echo "KRISHIMITRA_API_KEY=$KEY" > /etc/krishimitra.env
  chmod 600 /etc/krishimitra.env
fi

# 6. API service
id krishimitra >/dev/null 2>&1 || useradd --system --no-create-home krishimitra
cat > /etc/systemd/system/krishimitra.service <<EOF
[Unit]
Description=KrishiMitra API
After=ollama.service network-online.target
Wants=ollama.service

[Service]
User=krishimitra
WorkingDirectory=$APP
EnvironmentFile=/etc/krishimitra.env
ExecStart=/usr/bin/python3 -X utf8 server.py --host 127.0.0.1 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload && systemctl enable --now krishimitra && systemctl restart krishimitra

# 7. HTTPS: custom domain from metadata, else <ip-with-dashes>.sslip.io (free, no DNS setup)
DOMAIN=$(meta attributes/krishimitra-domain)
if [ -z "$DOMAIN" ]; then
  IP=$(meta network-interfaces/0/access-configs/0/external-ip)
  DOMAIN="${IP//./-}.sslip.io"
fi
cat > /etc/caddy/Caddyfile <<EOF
$DOMAIN {
    reverse_proxy 127.0.0.1:8000
    request_body {
        max_size 100KB
    }
}
EOF
systemctl enable caddy && systemctl reload caddy || systemctl restart caddy

# warm up so the first real request is fast
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"krishimitra:v2","prompt":"hi","stream":false}' >/dev/null || true
echo "https://$DOMAIN" > "$APP/.ready"
echo "=== READY: https://$DOMAIN  (API key: sudo cat /etc/krishimitra.env)"
