param(
    [int]$Port = 9882
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $Root
$ServerExe = Join-Path $Root "bin\audiocpp_server.exe"
$ModelPath = if ($env:JEV_MODEL_PATH) { $env:JEV_MODEL_PATH } else { Join-Path $ProjectRoot "models\qwen-audio-jev\qwen-audio-3.1-jev-tiny-q8_0.gguf" }

if (-not (Test-Path $ServerExe)) {
    throw "audiocpp_server.exe not found: $ServerExe"
}
if (-not (Test-Path $ModelPath)) {
    throw "Qwen-Audio-Jev Q8 model not found: $ModelPath"
}

Write-Host "Starting Qwen-Audio-Jev-Tiny Q8 CUDA Server on http://127.0.0.1:$Port ..." -ForegroundColor Yellow
& $ServerExe `
    --host 127.0.0.1 `
    --port $Port `
    --no-ui `
    --backend cuda `
    --threads 8 `
    --model $ModelPath `
    --family qwen_audio_jev `
    --model-id qwen-audio-jev `
    --task cls `
    --mode offline
