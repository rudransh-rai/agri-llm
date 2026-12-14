# Run KrishiMitra on this PC and expose it on a public HTTPS address via a free Cloudflare quick tunnel.
# Usage (from the repo folder):  powershell -ExecutionPolicy Bypass -File deploy\local\start.ps1
# Stop with Ctrl+C (stops the tunnel and the API server).
# Note: a quick tunnel gets a NEW random *.trycloudflare.com address every time it starts.
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\..\.."
Set-Location $root

# API key from .env (KRISHIMITRA_API_KEY=...); never committed
if (-not (Test-Path .env)) { throw ".env with KRISHIMITRA_API_KEY is missing" }
foreach ($line in Get-Content .env) {
    if ($line -match '^\s*([A-Z_]+)\s*=\s*(.+)\s*$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
if (-not $env:KRISHIMITRA_API_KEY) { throw "KRISHIMITRA_API_KEY not set in .env" }

# Ollama must be running with the model
try { Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 5 | Out-Null }
catch { throw "Ollama is not running. Start the Ollama app first." }
$models = (Invoke-RestMethod http://127.0.0.1:11434/api/tags).models.name
if ($models -notcontains "krishimitra:v2") { throw "Model krishimitra:v2 missing: run  ollama create krishimitra:v2 -f Modelfile" }

$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) {
    $cf = Get-ChildItem "$env:ProgramFiles\cloudflared", "${env:ProgramFiles(x86)}\cloudflared", "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" `
        -Recurse -Filter cloudflared.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $cf) { throw "cloudflared not found: winget install Cloudflare.cloudflared" }

# warm the model so the first request is fast
Invoke-RestMethod http://127.0.0.1:11434/api/generate -Method Post -ContentType "application/json" `
    -Body '{"model":"krishimitra:v2","prompt":"hi","stream":false,"keep_alive":-1}' | Out-Null

New-Item -ItemType Directory -Force logs | Out-Null
$server = Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "-X", "utf8", "server.py", "--host", "127.0.0.1", "--port", "8000" `
    -NoNewWindow -PassThru -RedirectStandardOutput logs\server.out.log -RedirectStandardError logs\server.err.log
Start-Sleep 2
if ($server.HasExited) { throw "server.py failed to start, see logs\server.err.log" }
Write-Host "API server running on http://127.0.0.1:8000 (API key ON). Starting tunnel..." -ForegroundColor Green
Write-Host "Look for the line with https://....trycloudflare.com below: that is your public address." -ForegroundColor Yellow

try { & $cf tunnel --no-autoupdate --url http://127.0.0.1:8000 }
finally { if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force }; Write-Host "Stopped." }
