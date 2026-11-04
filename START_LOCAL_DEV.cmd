@echo off
title Cazette Dashboard - Local Development
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-local-dev.ps1"
if errorlevel 1 (
    echo.
    echo The local dashboard could not be started. See logs\streamlit-local.err.log.
    pause
)
