$ErrorActionPreference = "Stop"

$appDirectory = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonExecutable = Join-Path $appDirectory ".venv\Scripts\python.exe"
$frontendDirectory = Join-Path $appDirectory "frontend"
$logDirectory = Join-Path $appDirectory "logs"
$behaviorDb = '\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather'

if (-not (Test-Path -LiteralPath $pythonExecutable)) { throw "Python environment not found: $pythonExecutable" }
if (-not (Test-Path -LiteralPath (Join-Path $frontendDirectory "node_modules"))) { throw "Frontend dependencies are missing. Run npm install in frontend\." }
if (-not (Test-Path -LiteralPath $behaviorDb -PathType Leaf)) { throw "The NAS behavior database is not accessible to this Windows session: $behaviorDb" }
$npmExecutable = (Get-Command npm.cmd -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath $logDirectory)) { New-Item -ItemType Directory -Path $logDirectory | Out-Null }

$env:APP_AUTH_BYPASS = "1"
# Always run exactly one local dev API (port 8000) and one Vite server (port 5173).
# Previous dev servers are stopped first so they never pile up. The public app on
# port 8501 is never touched.
$apiPort = 8000
$vitePort = 5173

function Get-ProcessTree([int[]]$rootIds, $allProcesses) {
    $result = [System.Collections.Generic.HashSet[int]]::new()
    $queue = [System.Collections.Generic.Queue[int]]::new()
    foreach ($id in $rootIds) { if ($result.Add($id)) { $queue.Enqueue($id) } }
    while ($queue.Count -gt 0) {
        $parent = $queue.Dequeue()
        foreach ($child in $allProcesses | Where-Object { $_.ParentProcessId -eq $parent }) {
            if ($result.Add([int]$child.ProcessId)) { $queue.Enqueue([int]$child.ProcessId) }
        }
    }
    return $result
}

$allProcesses = Get-CimInstance Win32_Process
$staleRoots = @(
    # Local dev APIs (any port except the public 8501).
    $allProcesses | Where-Object {
        $_.CommandLine -match 'uvicorn\s+backend\.main:app' -and $_.CommandLine -notmatch '--port\s+8501'
    }
    # Vite dev servers of this project.
    $allProcesses | Where-Object {
        $_.CommandLine -match 'vite' -and $_.CommandLine -like "*$frontendDirectory*"
    }
) | ForEach-Object { [int]$_.ProcessId }
# Whatever still holds the dev ports (e.g. orphaned uvicorn workers).
foreach ($port in $apiPort, $vitePort) {
    $staleRoots += @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        ForEach-Object { [int]$_.OwningProcess })
}
if ($staleRoots.Count -gt 0) {
    $staleIds = Get-ProcessTree $staleRoots $allProcesses
    foreach ($id in $staleIds) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        $busy = Get-NetTCPConnection -LocalPort $apiPort, $vitePort -State Listen -ErrorAction SilentlyContinue
        if (-not $busy) { break }
        Start-Sleep -Milliseconds 500
    }
}
if (Get-NetTCPConnection -LocalPort $apiPort, $vitePort -State Listen -ErrorAction SilentlyContinue) {
    throw "Ports $apiPort/$vitePort are still in use by a process that could not be stopped."
}

$apiHealthUrl = "http://127.0.0.1:$apiPort/api/health"
Start-Process -FilePath $pythonExecutable `
    -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "$apiPort", "--reload", "--reload-dir", "backend", "--reload-dir", "dashboard") `
    -WorkingDirectory $appDirectory -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logDirectory "fastapi-local.out.log") `
    -RedirectStandardError (Join-Path $logDirectory "fastapi-local.err.log")

$localUrl = "http://127.0.0.1:$vitePort"
$env:VITE_API_PORT = "$apiPort"
$env:VITE_DEV_PORT = "$vitePort"
Start-Process -FilePath $npmExecutable `
    -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$vitePort", "--strictPort") `
    -WorkingDirectory $frontendDirectory -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logDirectory "vite-local.out.log") `
    -RedirectStandardError (Join-Path $logDirectory "vite-local.err.log")
$apiReady = $false
$viteReady = $false

for ($attempt = 0; $attempt -lt 40; $attempt++) {
    try {
        $apiReady = (Invoke-WebRequest -Uri $apiHealthUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200
        $viteReady = (Invoke-WebRequest -Uri $localUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200
        if ($apiReady -and $viteReady) { break }
    } catch {}
    Start-Sleep -Milliseconds 500
}
if (-not ($apiReady -and $viteReady)) { throw "React/FastAPI did not start. Check logs\fastapi-local.err.log and logs\vite-local.err.log." }
Start-Process -FilePath $localUrl
