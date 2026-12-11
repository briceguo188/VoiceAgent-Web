# Allow local private-subnet devices to reach VoiceAgent-Web LAN ports:
# - 8443 (HTTPS WebUI)
# - 8441 (Xiaozhi ESP32 device bridge)
# Note: 8440 binds strictly to 127.0.0.1 and does not require a firewall rule.
# Run this script from an elevated (Administrator) PowerShell prompt.
$ErrorActionPreference = "Stop"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $isAdmin) {
    Write-Error "Please re-run this script from an elevated (Administrator) PowerShell terminal."
    exit 1
}

Remove-NetFirewallRule -DisplayName "VoiceAgent-Web" -ErrorAction SilentlyContinue
New-NetFirewallRule `
    -DisplayName "VoiceAgent-Web" `
    -Direction Inbound `
    -Protocol TCP `
    -LocalPort 8443 `
    -Profile Private `
    -RemoteAddress LocalSubnet `
    -Action Allow | Out-Null

Remove-NetFirewallRule -DisplayName "VoiceAgent-Web-Xiaozhi" -ErrorAction SilentlyContinue
New-NetFirewallRule `
    -DisplayName "VoiceAgent-Web-Xiaozhi" `
    -Direction Inbound `
    -Protocol TCP `
    -LocalPort 8441 `
    -Profile Private `
    -RemoteAddress LocalSubnet `
    -Action Allow | Out-Null

Write-Host "Configured Private/LocalSubnet inbound rules for TCP 8443 and 8441:" -ForegroundColor Green
Get-NetFirewallRule -DisplayName "VoiceAgent-Web", "VoiceAgent-Web-Xiaozhi" | ForEach-Object {
    $ports = ($_ | Get-NetFirewallPortFilter).LocalPort
    Write-Host ("  {0}: Profile={1} Action={2} Ports={3}" -f $_.DisplayName, $_.Profile, $_.Action, $ports)
}
