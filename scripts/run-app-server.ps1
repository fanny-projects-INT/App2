# Runs the FastAPI server and starts it again if it stops.
# Launched by the "Cazettes Lab app" scheduled task (scripts\install-app-task.ps1),
# so the server no longer depends on the terminal or app that started it.
$ErrorActionPreference = "Continue"

$appDirectory = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonExecutable = Join-Path $appDirectory ".venv\Scripts\python.exe"
$logDirectory = Join-Path $appDirectory "logs"
$outLog = Join-Path $logDirectory "fastapi.out.log"
$errLog = Join-Path $logDirectory "fastapi.err.log"
$restartLog = Join-Path $logDirectory "fastapi.restarts.log"
if (-not (Test-Path -LiteralPath $logDirectory)) { New-Item -ItemType Directory -Path $logDirectory | Out-Null }

while ($true) {
    try {
        # The server gets its own hidden console, so that stopping it never sends
        # Ctrl+C to this loop. Each run starts with fresh logs.
        $server = Start-Process -FilePath $pythonExecutable `
            -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8501") `
            -WorkingDirectory $appDirectory -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput $outLog -RedirectStandardError $errLog
        $server.WaitForExit()
        $code = $server.ExitCode
    } catch {
        $code = "start failed: $($_.Exception.Message)"
    }
    Add-Content -LiteralPath $restartLog -Value "[$(Get-Date -Format s)] server stopped ($code); restarting in 10 s"
    Start-Sleep -Seconds 10
}
