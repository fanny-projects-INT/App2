$ErrorActionPreference = "Stop"

$appDirectory = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonExecutable = Join-Path $appDirectory ".venv\Scripts\python.exe"
$frontendDirectory = Join-Path $appDirectory "frontend"
$logDirectory = Join-Path $appDirectory "logs"
$usersFile = Join-Path $appDirectory ".secrets\users.json"
$healthUrl = "http://127.0.0.1:8501/api/health"
$publicUrl = "https://cazettes-lab.com"

if (-not (Test-Path -LiteralPath $pythonExecutable)) { throw "Python environment not found: $pythonExecutable" }
if (-not (Test-Path -LiteralPath (Join-Path $frontendDirectory "node_modules"))) { throw "Frontend dependencies are missing. Run npm install in frontend\." }
if (-not (Test-Path -LiteralPath $usersFile)) { throw "No public account is configured. Run scripts\manage-users.py first." }
$npmExecutable = (Get-Command npm.cmd -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath $logDirectory)) { New-Item -ItemType Directory -Path $logDirectory | Out-Null }

Write-Host "Building the React application..." -ForegroundColor Cyan
$build = Start-Process -FilePath $npmExecutable -ArgumentList @("run", "build") `
    -WorkingDirectory $frontendDirectory -WindowStyle Hidden -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $logDirectory "react-build.out.log") `
    -RedirectStandardError (Join-Path $logDirectory "react-build.err.log")
if ($build.ExitCode -ne 0) { throw "React build failed. Check logs\react-build.err.log." }

# When the "Cazettes Lab app" scheduled task exists (scripts\install-app-task.ps1),
# the server runs under it so that it outlives this terminal: stop it first.
$serverTask = Get-ScheduledTask -TaskName "Cazettes Lab app" -ErrorAction SilentlyContinue
if ($null -ne $serverTask) { Stop-ScheduledTask -TaskName $serverTask.TaskName }

$listenerProcesses = @(Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
foreach ($processId in $listenerProcesses) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $processId" -ErrorAction SilentlyContinue
    $command = [string]$process.CommandLine
    # venv launcher processes can report the base Python executable, so trust
    # the fully-qualified command line only when it points back into this repo.
    $ownedPython = $command -like "*$appDirectory\.venv\Scripts\python.exe*"
    $ownedUvicorn = $ownedPython -and $command -match "uvicorn" -and $command -match "backend\.main:app"
    if ($ownedUvicorn) { Stop-Process -Id $processId -Force }
    else { throw "Port 8501 is already used by another application (PID $processId)." }
}

Write-Host "Starting React + FastAPI on port 8501..." -ForegroundColor Cyan
if ($null -ne $serverTask) {
    Start-ScheduledTask -TaskName $serverTask.TaskName
} else {
    Start-Process -FilePath $pythonExecutable `
        -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8501") `
        -WorkingDirectory $appDirectory -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDirectory "fastapi.out.log") `
        -RedirectStandardError (Join-Path $logDirectory "fastapi.err.log")
}

$appReady = $false
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    Start-Sleep -Milliseconds 500
    try {
        $appReady = (Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200
        if ($appReady) { break }
    } catch {}
}
if (-not $appReady) { throw "FastAPI did not start. Check logs\fastapi.err.log." }

$tunnelService = Get-Service -Name "cloudflared" -ErrorAction SilentlyContinue
if ($null -eq $tunnelService) {
    Write-Warning "The permanent Cloudflare tunnel service is not installed."
    Start-Process -FilePath "http://127.0.0.1:8501"
    exit 0
}
if ($tunnelService.Status -ne "Running") {
    try { Start-Service -Name "cloudflared" -ErrorAction Stop }
    catch {
        $serviceCommand = "Start-Service -Name 'cloudflared' -ErrorAction Stop"
        $encodedCommand = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($serviceCommand))
        $starter = Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoProfile", "-EncodedCommand", $encodedCommand) -Verb RunAs -WindowStyle Hidden -Wait -PassThru
        if ($starter.ExitCode -ne 0) { throw "The public tunnel could not be started." }
    }
}

$publicReady = $false
for ($attempt = 0; $attempt -lt 15; $attempt++) {
    try {
        $response = Invoke-RestMethod -Uri "$publicUrl/api/health" -TimeoutSec 4
        if ($response.status -eq "ok") { $publicReady = $true; break }
    } catch { Start-Sleep -Seconds 1 }
}
if (-not $publicReady) { throw "The app is local, but the public tunnel is not ready. Check the cloudflared service." }
Write-Host "Public React application ready: $publicUrl" -ForegroundColor Green
Start-Process -FilePath $publicUrl
