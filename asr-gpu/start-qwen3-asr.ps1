$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not $env:QWEN3_ASR_DIR) {
    $env:QWEN3_ASR_DIR = Join-Path $ProjectRoot "models\qwen3-asr-0.6b"
}
$env:QWEN3_ASR_PORT = "9881"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
Write-Host "Starting Qwen3-ASR-0.6B GPU CUDA Graph Server on http://127.0.0.1:9881 ..." -ForegroundColor Cyan
& $Py -u (Join-Path $Root "asr_server.py")
