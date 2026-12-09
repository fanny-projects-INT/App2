@echo off
title Cazette Dashboard
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-public-app.ps1"
if errorlevel 1 (
    echo.
    echo The React/FastAPI app could not be started. See logs\fastapi.err.log and logs\react-build.err.log.
    pause
)
