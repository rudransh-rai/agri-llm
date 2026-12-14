# Deploy KrishiMitra on Google Cloud

The result is a VM with one NVIDIA T4 GPU running Ollama (`krishimitra:v2`) and `server.py`, with grounded answers, an API key, and HTTPS through Caddy. Everything on the VM is set up by [`startup.sh`](startup.sh); you only create the VM.

## One-time account setup (in the browser)

1. Create a Google Cloud account at https://console.cloud.google.com. New accounts get free credit.
   **Free-trial accounts cannot use GPUs.** Click **Activate full account** (top banner or Billing). Your remaining credit is kept.
2. Create a project, for example `krishimitra`, and note its **Project ID**.
3. Request GPU quota: **IAM & Admin → Quotas & System Limits**, then search for and set:
   - `GPUs (all regions)` → **1**
   - `NVIDIA T4 GPUs` in region **asia-south1** (Mumbai) → **1**

   Approval usually takes minutes to a day.
4. Install the gcloud CLI on Windows and log in:
   ```powershell
   winget install Google.CloudSDK
   ```
   ```powershell
   gcloud auth login
   ```
   ```powershell
   gcloud config set project YOUR_PROJECT_ID
   ```

## Create the VM (from this folder)

```bash
ZONE=asia-south1-b; REGION=asia-south1
gcloud services enable compute.googleapis.com
gcloud compute addresses create krishimitra-ip --region $REGION          # fixed IP, so the URL never changes
gcloud compute firewall-rules create krishimitra-web --allow tcp:80,tcp:443 --target-tags krishimitra
gcloud compute instances create krishimitra --zone $ZONE \
  --machine-type n1-standard-4 --accelerator type=nvidia-tesla-t4,count=1 \
  --maintenance-policy TERMINATE --boot-disk-size 50GB \
  --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud \
  --address krishimitra-ip --tags krishimitra \
  --metadata-from-file startup-script=deploy/gcp/startup.sh
```

Setup takes about 10–15 minutes, including one automatic reboot for the GPU driver. To watch it:

```bash
gcloud compute ssh krishimitra --zone $ZONE -- sudo tail -f /var/log/krishimitra-setup.log
```

When it prints `READY: https://<ip>.sslip.io`, read the API key:

```bash
gcloud compute ssh krishimitra --zone $ZONE -- sudo cat /etc/krishimitra.env
```

## Use it

```python
from openai import OpenAI
client = OpenAI(base_url="https://<ip-with-dashes>.sslip.io/v1", api_key="km-...")
r = client.chat.completions.create(model="krishimitra", messages=[{"role": "user", "content": "gehun kab boyein?"}])
```

Or `curl -H "Authorization: Bearer km-..." -d '{"question":"..."}' https://<host>/ask`.

Never put the key in a mobile or web app's code. Call this API from your own backend.

## Cost control

- Pricing is per second while the VM runs. n1-standard-4 + T4 costs roughly US$0.5–0.6/hour (check the GCP pricing page for asia-south1). Stop it when idle:
  `gcloud compute instances stop krishimitra --zone $ZONE` (start it again with `start`; the URL and key stay the same).
- When stopped you pay only for the disk and the reserved IP (a few dollars a month).
- For a much cheaper option, add `--provisioning-model SPOT` (Google can stop it at any time).
- Set a budget alert under **Billing → Budgets & alerts**.

## Update the model or code

Push to GitHub, then reboot the VM or run `sudo google_metadata_script_runner startup`. The script pulls the latest code and restarts the services. To swap the GGUF, delete `/opt/krishimitra/out/*.gguf` and remove the model with `ollama rm krishimitra:v2` first.

## Your own domain (optional)

Point an A record at the static IP, then:
`gcloud compute instances add-metadata krishimitra --zone $ZONE --metadata krishimitra-domain=api.yourdomain.com`, and rerun the startup script.
