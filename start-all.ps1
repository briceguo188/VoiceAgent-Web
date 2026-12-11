# One-click launcher for DSH Web Host (3080) + optional local GPU microservices + VoiceAgent-Web (8440/8443/8441)
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$dshUp = Get-NetTCPConnection -LocalPort 3080 -State Listen -ErrorAction SilentlyContinue
if (-not $dshUp) {
    Write-Host "0/4 Starting DeepSeek Harness Web Host + Voice Bridge (127.0.0.1:3080)..." -ForegroundColor Blue
    Start-Process pwsh -ArgumentList "-NoProfile", "-NoExit", "-Command", "dsh web --no-open"
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:3080/voice-bridge/health" -TimeoutSec 2 -ErrorAction Stop
            if ($h.ok) { $ready = $true; break }
        } catch {}
    }
    if (-not $ready) {
        Write-Warning "DSH Web Host did not respond on 127.0.0.1:3080 within 15s; continuing startup."
    }
} else {
    Write-Host "0/4 DeepSeek Harness Web Host already running on 127.0.0.1:3080" -ForegroundColor DarkBlue
}

$asrScript = Join-Path $Root "asr-gpu\start-qwen3-asr.ps1"
if ((Test-Path $asrScript) -and (Test-Path (Join-Path $Root "asr-gpu\.venv\Scripts\python.exe"))) {
    Write-Host "1/4 Starting Qwen3-ASR-0.6B GPU CUDA Graph Server (127.0.0.1:9881)..." -ForegroundColor Magenta
    Start-Process pwsh -ArgumentList "-NoProfile", "-NoExit", "-File", $asrScript
} else {
    Write-Host "1/4 Qwen3-ASR GPU venv not found; skipping (CPU SenseVoice fallback available)." -ForegroundColor DarkGray
}

$jevScript = Join-Path $Root "jev-gpu\start-jev-server.ps1"
if ((Test-Path $jevScript) -and (Test-Path (Join-Path $Root "jev-gpu\bin\audiocpp_server.exe"))) {
    Write-Host "2/4 Starting Qwen-Audio-Jev-Tiny Q8 CUDA Server (127.0.0.1:9882)..." -ForegroundColor Yellow
    Start-Process pwsh -ArgumentList "-NoProfile", "-NoExit", "-File", $jevScript
} else {
    Write-Host "2/4 Jev GPU binary not found; skipping (optional acoustic filter disabled)." -ForegroundColor DarkGray
}

Start-Sleep -Seconds 2
Write-Host "3/4 Starting VoiceAgent-Web (Local HTTP 127.0.0.1:8440 + LAN HTTPS :8443 + Xiaozhi :8441)..." -ForegroundColor Green
& (Join-Path $Root "start-voice-agent.ps1")
