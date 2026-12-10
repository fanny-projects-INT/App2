# Registers the "Cazettes Lab app" scheduled task: it starts the FastAPI server
# (scripts\run-app-server.ps1) when this user logs on, independently of any
# terminal or app. The Cloudflare tunnel is a separate Windows service.
# Run once; run again to update the task. Remove with:
#   Unregister-ScheduledTask -TaskName "Cazettes Lab app" -Confirm:$false
$ErrorActionPreference = "Stop"

$taskName = "Cazettes Lab app"
$runner = Join-Path $PSScriptRoot "run-app-server.ps1"
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$runner`"" `
    -WorkingDirectory (Split-Path $PSScriptRoot -Parent)
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "Cazettes Lab web app (FastAPI on port 8501), restarted if it stops." -Force | Out-Null
Write-Host "Scheduled task '$taskName' registered for $user (starts at logon)." -ForegroundColor Green
