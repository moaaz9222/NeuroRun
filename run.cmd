@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Install Python 3.12 and follow README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m neurorun.web
