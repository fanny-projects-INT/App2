$ErrorActionPreference = "Stop"

$appDirectory = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$streamlitExecutable = Join-Path $appDirectory ".venv\Scripts\streamlit.exe"
$appFile = Join-Path $appDirectory "app.py"
$healthUrl = "http://127.0.0.1:8512/_stcore/health"
$localUrl = "http://127.0.0.1:8512"
$logDirectory = Join-Path $appDirectory "logs"

if (-not (Test-Path -LiteralPath $streamlitExecutable)) {
    throw "Streamlit executable not found: $streamlitExecutable"
}

if (-not (Test-Path -LiteralPath $logDirectory)) {
    New-Item -ItemType Directory -Path $logDirectory | Out-Null
}

$localReady = $false
try {
    $response = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2
    $localReady = $response.StatusCode -eq 200
} catch {
    $localReady = $false
}

if (-not $localReady) {
    # This process listens only on localhost and never starts Cloudflare Tunnel.
    $env:APP_AUTH_BYPASS = "1"
    $env:APP_LOCAL_DEV = "1"
    Start-Process `
        -FilePath $streamlitExecutable `
        -ArgumentList @(
            "run", $appFile,
            "--server.address", "127.0.0.1",
            "--server.port", "8512",
            "--server.headless", "true",
            "--server.fileWatcherType", "poll",
            "--server.runOnSave", "true"
        ) `
        -WorkingDirectory $appDirectory `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDirectory "streamlit-local.out.log") `
        -RedirectStandardError (Join-Path $logDirectory "streamlit-local.err.log")

    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 500
        try {
            $response = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                $localReady = $true
                break
            }
        } catch {
            $localReady = $false
        }
    }
}

if (-not $localReady) {
    throw "Le serveur local n'a pas démarré. Consultez logs\streamlit-local.err.log."
}

Start-Process -FilePath $localUrl
