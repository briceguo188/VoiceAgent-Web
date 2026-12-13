param(
    [switch]$TryArray,
    [ValidateRange(0.05, 0.90)][double]$Threshold = 0.18,
    [ValidateRange(0.5, 4.0)][double]$Score = 1.6,
    [string]$DependencyCache
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($PSVersionTable.PSVersion -lt '7.3') { throw 'Use PowerShell 7.3+' }
if ($DependencyCache) { $DependencyCache = (Resolve-Path -LiteralPath $DependencyCache).Path }
Push-Location $PSScriptRoot
try {
if (!(Test-Path private/gateway.pem) -or !(Test-Path private/host.txt)) { throw 'Run python -m r1.setup first' }
$endpoint = (Get-Content private/host.txt -Raw).Trim()
if ($endpoint -notmatch '^(10\.\d+|172\.(1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+:8445$') {
    throw 'Use the gateway private IPv4 (not loopback) for a device build'
}
$certificate = [Security.Cryptography.X509Certificates.X509Certificate2]::CreateFromPem(
    [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'private/gateway.pem')))
if (Test-Path build) { throw 'Build directory exists. Move it aside before making a fresh build.' }
if (!$env:JAVA_HOME) { $env:JAVA_HOME = 'C:\Program Files\Java\jdk-17' }
$jdk = "$env:JAVA_HOME\bin"
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$tools = "$sdk\build-tools\36.1.0"
$android = "$sdk\platforms\android-36\android.jar"
New-Item -Force -ItemType Directory -Path build/deps,build/assets,build/lib/armeabi-v7a,build/classes | Out-Null
Set-Location build/deps
function Get-R1Library($url,$sha) {
    $name = Split-Path -Leaf $url
    if ($DependencyCache) {
        Copy-Item -LiteralPath (Join-Path $DependencyCache $name) -Destination $name
    } else {
        curl.exe --disable --proto '=https' --proto-redir '=https' -fSL --retry 2 -O $url
    }
    if ((Get-FileHash $name).Hash -ne $sha) { throw "Checksum error $name" }
}
$repo = 'https://repo.maven.apache.org/maven2'
$release = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
$model = 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01'
Get-R1Library "$repo/com/squareup/okhttp3/okhttp/3.12.13/okhttp-3.12.13.jar" 508234E024EF7E270AB1A6D5B356F5B98E786511239CA986D684FD1E2CF7BC82
Get-R1Library "$repo/com/squareup/okio/okio/1.17.5/okio-1.17.5.jar" 19A7FF48D86D3CF4497F7F250FBF295F430C13A528DD5B7B203F821802B886AD
Get-R1Library "$repo/org/jetbrains/kotlin/kotlin-stdlib/1.9.24/kotlin-stdlib-1.9.24.jar" 858B902696DA9CF585AB9D98FFC1C2712269828354DFE9107E3711B084A36468
Get-R1Library "$release/v1.12.23/sherpa-onnx-static-link-onnxruntime-1.12.23.aar" A051BBB75282302F9B2703001232A4A24A8BADD5D42CE2E387FD5FCACB1F7960
Get-R1Library "$release/kws-models/$model.tar.bz2" B2F7C89690DC8CE4C6ED6AFEAB7CD800C36AD1421FB6B6302B4A4B194CF7F35F
tar.exe -xf sherpa-onnx-static-link-onnxruntime-1.12.23.aar classes.jar jni/armeabi-v7a/libsherpa-onnx-jni.so
tar.exe -xf "$model.tar.bz2"
foreach($m in 'encoder','decoder','joiner') { Copy-Item "$model/$m-epoch-12-avg-2-chunk-16-left-64.int8.onnx" "../assets/$m.onnx" }
Copy-Item "$model/tokens.txt",../../keywords.txt ../assets
# Re-encode the public certificate. Do not copy key material or the whole local directory.
Set-Content -Encoding ascii ../assets/gateway.pem -Value $certificate.ExportCertificatePem()
Set-Content -Encoding ascii ../assets/host.txt -Value $endpoint
@{array=$TryArray.IsPresent; threshold=$Threshold; score=$Score} | ConvertTo-Json -Compress |
    Set-Content -Encoding ascii ../assets/wake.json
$expected = 'tokens.txt','keywords.txt','gateway.pem','host.txt','wake.json','decoder.onnx','encoder.onnx','joiner.onnx'
if (Compare-Object $expected (Get-ChildItem -LiteralPath ../assets -Force -Name)) { throw 'Unexpected asset' }
Copy-Item jni/armeabi-v7a/libsherpa-onnx-jni.so ../lib/armeabi-v7a
$jars = (Get-Item classes.jar,kotlin-stdlib-1.9.24.jar,okhttp-3.12.13.jar,okio-1.17.5.jar).FullName
Set-Location ..
$sources = 'Boot','Pairing','Speaker','FrontEnd','RefEcho','Uni4micHalJNI','ArraySource','ArrayService','Microphone','RingPolicy','RingLight' |
    ForEach-Object { "../android/$_.java" }
& "$jdk/javac.exe" -encoding UTF-8 -source 8 -target 8 -bootclasspath "$tools/core-lambda-stubs.jar;$android" -classpath ($jars -join ';') -d classes @sources
& "$jdk/jar.exe" cf client.jar -C classes .
& "$tools/d8.bat" --release --min-api 22 --lib $android --output . client.jar @jars
& "$tools/aapt.exe" package -f -M ../android/AndroidManifest.xml -I $android -A assets -F base.apk
& "$jdk/jar.exe" uf base.apk classes.dex lib
& "$tools/zipalign.exe" -f 4 base.apk aligned.apk
$key = '../private/r1.p12'
$pass = '../private/sign.txt'
if ((Test-Path $key) -ne (Test-Path $pass)) { throw 'Missing signing key or password; restore the pair' }
if (!(Test-Path $key)) {
    $env:R1_SIGN = [guid]::NewGuid().ToString('N')
    Set-Content -Encoding ascii -NoNewline -LiteralPath $pass -Value $env:R1_SIGN
    & "$jdk/keytool.exe" -genkeypair -alias voice -keyalg RSA -keysize 3072 -validity 7300 -keystore $key -storepass:env R1_SIGN -dname "CN=Local R1"
}
$env:R1_SIGN = Get-Content $pass -Raw
& "$tools/apksigner.bat" sign --ks $key --ks-pass env:R1_SIGN --out VoiceAgent-Web-R1.apk aligned.apk
& "$tools/apksigner.bat" verify --verbose VoiceAgent-Web-R1.apk
Get-FileHash VoiceAgent-Web-R1.apk
} finally {
    Remove-Item Env:R1_SIGN -ErrorAction SilentlyContinue
    Pop-Location
}
