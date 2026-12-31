@echo off
setlocal
cd /d "%~dp0"
if not defined FAMILIAR_SIM_PYTHON set "FAMILIAR_SIM_PYTHON=python"
if /i not "%FAMILIAR_SIM_PYTHON%"=="python" if not exist "%FAMILIAR_SIM_PYTHON%" (
    echo Set FAMILIAR_SIM_PYTHON to a Python interpreter with PyTorch, MuJoCo, NumPy and Win32 OpenCV.
    exit /b 1
)
if /i not "%FAMILIAR_SIM_PYTHON%"=="python" for %%i in ("%FAMILIAR_SIM_PYTHON%") do set "BASE=%%~dpi"
if defined BASE set "PATH=%BASE%;%BASE%Library\bin;%BASE%Scripts;%PATH%"
set "PYTHONPATH="
"%FAMILIAR_SIM_PYTHON%" -B -s -u "experiments\007_spatial_memory\play_j.py" %*
exit /b %errorlevel%
