# Allow LAN devices to reach VoiceAgent-Web: 8443 (HTTPS), 8440 (local HTTP) and
# 8441 (xiaozhi device bridge: OTA bootstrap + WebSocket + web simulator).
# Run as Administrator (the script re-launches itself with elevation when needed).
$ErrorActionPreference = "Stop"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Start-Process pwsh -Verb RunAs -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit 0
}

$log = Join-Path (Split-Path -Parent $PSCommandPath) "firewall-result.log"
$result = @()

# Main WebUI rule (8443 HTTPS + 8440 local HTTP): create only when missing, never disturb a working rule.
if (-not (Get-NetFirewallRule -DisplayName "VoiceAgent-Web" -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName "VoiceAgent-Web" -Direction Inbound -Protocol TCP -LocalPort 8443,8440 -Action Allow | Out-Null
    $result += "created VoiceAgent-Web (8443,8440)"
} else {
    $result += "kept VoiceAgent-Web (8443,8440)"
}

# Xiaozhi device bridge (8441): recreated every time so the port list is always current.
Remove-NetFirewallRule -DisplayName "VoiceAgent-Web-Xiaozhi" -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName "VoiceAgent-Web-Xiaozhi" -Direction Inbound -Protocol TCP -LocalPort 8441 -Action Allow | Out-Null
$result += "created VoiceAgent-Web-Xiaozhi (8441)"

$rules = Get-NetFirewallRule -DisplayName "VoiceAgent-Web", "VoiceAgent-Web-Xiaozhi" -ErrorAction SilentlyContinue |
    ForEach-Object {
        $ports = ($_ | Get-NetFirewallPortFilter).LocalPort
        "{0}: {1} {2} ports={3}" -f $_.DisplayName, $_.Direction, $_.Action, $ports
    }
$result += $rules
$result += "done $(Get-Date -Format o)"
$result | Set-Content -LiteralPath $log -Encoding UTF8
