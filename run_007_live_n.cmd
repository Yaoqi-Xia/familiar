@echo off
setlocal
cd /d "%~dp0"
if not defined FAMILIAR_PYTHON set "FAMILIAR_PYTHON=python"
set "PYTHONPATH="
set "HF_HUB_OFFLINE=1"
"%FAMILIAR_PYTHON%" -B -s -u -m runtime.main %*
if errorlevel 1 (
    echo Familiar stopped. Check the error above.
    pause
    exit /b 1
)
