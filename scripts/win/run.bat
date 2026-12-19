@echo off
REM Usage: run.bat <script name without .py> [args...]  - runs scripts\<name>.py inside .venv
cd /d "%~dp0..\.."
if not exist .venv\Scripts\python.exe (
  echo ERROR: .venv not found. Run the task "1. Setup environment" first.
  exit /b 1
)
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
.venv\Scripts\python.exe scripts\%*
