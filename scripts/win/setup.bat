@echo off
REM Creates .venv and installs all dependencies (CPU-only PyTorch). Run from VS Code: Terminal > Run Task > "1. Setup environment"
cd /d "%~dp0..\.."
set PY=
py -3.12 --version >nul 2>nul && set PY=py -3.12
if not defined PY ( py -3.11 --version >nul 2>nul && set PY=py -3.11 )
if not defined PY ( py -3 --version >nul 2>nul && set PY=py -3 )
if not defined PY ( python --version >nul 2>nul && set PY=python )
if not defined PY (
  echo ERROR: Python was not found. Install Python 3.11 or 3.12 from python.org and tick "Add to PATH".
  exit /b 1
)
echo === Using interpreter: %PY%
%PY% --version
if not exist .venv (
  echo === Creating virtual environment .venv
  %PY% -m venv .venv || exit /b 1
)
echo === Upgrading pip
.venv\Scripts\python.exe -m pip install --upgrade pip
echo === Installing PyTorch (CPU build)
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
echo === Installing requirements
.venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
echo === Checking imports
.venv\Scripts\python.exe -c "import torch, transformers, sentence_transformers, sklearn, flask, bs4, pdfplumber, docx; print('SETUP OK', 'torch', torch.__version__, 'transformers', transformers.__version__, 'st', sentence_transformers.__version__)"
