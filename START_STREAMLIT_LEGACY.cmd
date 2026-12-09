@echo off
title Cazette Dashboard - Legacy Streamlit
set APP_AUTH_BYPASS=1
"%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8512 --server.headless true
