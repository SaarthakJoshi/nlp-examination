@echo off
title FinInvestigator
cd /d "%~dp0"
echo Starting FinInvestigator... (first start takes about 30 seconds)
start "" cmd /c "timeout /t 25 >nul & start http://127.0.0.1:5000"
.venv\Scripts\python.exe app.py
pause
