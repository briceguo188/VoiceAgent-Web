# Use only on a trusted, already-authorized ADB transport. No network ADB setup.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$')][string]$Serial,
    [switch]$PairOnly
)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion -lt '7.3') { throw 'Use PowerShell 7.3+' }
$PSNativeCommandUseErrorActionPreference = $true
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$adb = "$sdk\platform-tools\adb.exe"
$apk = "$PSScriptRoot\build\VoiceAgent-Web-R1.apk"
$pair = "$PSScriptRoot\private\pair"
$pkg = 'org.voiceagent.web.r1'
$component = "$pkg/.Speaker"
if (!(Test-Path $apk) -or !(Test-Path $pair)) { throw 'Initialize and build first' }
if ((& $adb -s $Serial get-state) -ne 'device') { throw 'Select an authorized device' }
$api = [int]((& $adb -s $Serial shell getprop ro.build.version.sdk) -join '').Trim()
$abi = ((& $adb -s $Serial shell getprop ro.product.cpu.abilist) -join '').Trim()
if ($api -lt 22 -or $abi -notmatch 'armeabi-v7a') { throw 'Expected Android API 22+ / ARMv7' }

# Match the local APK to our local signing identity, not a bundled publisher certificate.
$key = [Security.Cryptography.X509Certificates.X509Certificate2]::new(
    "$PSScriptRoot\private\r1.p12", [IO.File]::ReadAllText("$PSScriptRoot\private\sign.txt").Trim(),
    [Security.Cryptography.X509Certificates.X509KeyStorageFlags]::EphemeralKeySet)
try {
    $fingerprint = $key.GetCertHashString([Security.Cryptography.HashAlgorithmName]::SHA256)
} finally { $key.Dispose() }
$signer = & "$sdk\build-tools\36.1.0\apksigner.bat" verify --min-sdk-version 22 --print-certs $apk
if (-not ($signer -match "^Signer #1 certificate SHA-256 digest: $fingerprint$")) {
    throw 'APK signature differs from the local signing key'
}
if (!$PairOnly) { & $adb -s $Serial install -r $apk }
$info = (& $adb -s $Serial shell dumpsys package $pkg) -join " "
if ($info -notmatch 'installed=true' -or
    $info -notmatch 'codePath=(/data/app/org\.voiceagent\.web\.r1-[a-zA-Z0-9=_-]+)\s') {
    throw 'Cannot verify the installed application path'
}
$installed = $Matches[1] + '/base.apk'
$verified = [IO.Path]::GetTempFileName()
try {
    & $adb -s $Serial pull $installed $verified
    if ((Get-FileHash $verified).Hash -ne (Get-FileHash $apk).Hash) {
        throw 'Device APK differs from the verified build; pairing refused'
    }
} finally { Remove-Item -LiteralPath $verified }

$nonce = [guid]::NewGuid().ToString('N')
$start = & $adb -s $Serial shell am startservice -n $component --es pair_begin $nonce
if ($start -match 'Error|Exception') { throw 'Cannot start the speaker service' }
$pub = $null
foreach ($attempt in 1..12) {
    Start-Sleep -Milliseconds 800
    $state = (& $adb -s $Serial shell dumpsys activity service $component) -join " "
    if ($state -match "R1PAIR $nonce ([a-zA-Z0-9+/=]+)") {
        $pub = [Convert]::FromBase64String($Matches[1])
        break
    }
    if ($state -match 'R1STATE ') { break }
}
if ($pub) {
    $rsa = [Security.Cryptography.RSA]::Create()
    $data = $null
    try {
        $n = 0
        $rsa.ImportSubjectPublicKeyInfo($pub, [ref]$n)
        if ($n -ne $pub.Length -or $rsa.KeySize -ne 2048) { throw 'Unexpected public key' }
        if ([IO.File]::ReadAllText($pair).Trim() -cnotmatch '^[0-9a-f]{64}$') { throw 'Invalid local pairing file' }
        $data = [Text.Encoding]::ASCII.GetBytes($nonce + ':' + [IO.File]::ReadAllText($pair).Trim())
        $cipher = [Convert]::ToBase64String($rsa.Encrypt($data, [Security.Cryptography.RSAEncryptionPadding]::OaepSHA1))
        $start = & $adb -s $Serial shell am startservice -n $component --es pair_cipher $cipher
        if ($start -match 'Error|Exception') { throw 'Pairing refused' }
    } finally {
        if ($data) { [Array]::Clear($data, 0, $data.Length) }
        $rsa.Dispose()
        $cipher = $start = $null
    }
} elseif ($state -notmatch 'R1STATE ') { throw 'No one-time pairing key received' }
foreach ($attempt in 1..12) {
    Start-Sleep -Seconds 2
    $state = (& $adb -s $Serial shell dumpsys activity service $component) -join ' '
    if ($state -match 'R1STATE connected=true mic=(4mic-aec|sw-aec)') {
        Write-Host "Gateway connected; mic: $($Matches[1])"
        return
    }
}
throw 'No connected, live microphone confirmed. Check gateway and device permissions.'
