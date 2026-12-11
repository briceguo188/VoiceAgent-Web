param(
    [int]$Port = 8443,
    [int]$HttpPort = 8440
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Python virtualenv not found at $Py. Create it first: python -m venv .venv && .\.venv\Scripts\pip install -r requirements.txt"
}
$ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' } |
    Select-Object -ExpandProperty IPAddress -Unique
$env:VOICE_AGENT_PORT = "$Port"
$env:VOICE_AGENT_HTTP_PORT = "$HttpPort"
$env:VOICE_AGENT_IPS = ($ips -join ",")

Write-Host "=== VoiceAgent-Web (DSH-Native Personal Voice Agent) ===" -ForegroundColor Cyan
Write-Host "  Local PC HTTP : http://127.0.0.1:${HttpPort}" -ForegroundColor Green
Write-Host "  Local PC HTTPS: https://127.0.0.1:${Port}" -ForegroundColor Green
foreach ($ip in $ips) {
    $label = if ($ip -like "10.*") { "Private / VPN " } else { "LAN / Other   " }
    Write-Host "  $label : https://${ip}:${Port}" -ForegroundColor Green
}
Write-Host ""
& $Py (Join-Path $Root "server.py")
