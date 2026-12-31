@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    echo Choose A to generate the pilot, review to inspect it, or B for the eight-clip fit.
    echo Use C --generate for the full dataset and C for training and evaluation.
    echo See experiments\007_spatial_memory\README.md
    pause
    exit /b 0
)
if not defined FAMILIAR_SIM_PYTHON if exist ".conda\sim\python.exe" set "FAMILIAR_SIM_PYTHON=%~dp0.conda\sim\python.exe"
if not defined FAMILIAR_SIM_PYTHON set "FAMILIAR_SIM_PYTHON=python"
if /i not "%FAMILIAR_SIM_PYTHON%"=="python" if not exist "%FAMILIAR_SIM_PYTHON%" (
    echo Set FAMILIAR_SIM_PYTHON to an interpreter with MuJoCo, PyTorch, NumPy, OpenCV and Pillow.
    exit /b 1
)
if /i not "%FAMILIAR_SIM_PYTHON%"=="python" for %%i in ("%FAMILIAR_SIM_PYTHON%") do set "BASE=%%~dpi"
if defined BASE set "PATH=%BASE%;%BASE%Library\bin;%BASE%Scripts;%PATH%"
set "PYTHONPATH="
set "ENTRY=run.py"
if "%~1"=="C" set "ENTRY=formal.py"
"%FAMILIAR_SIM_PYTHON%" -B -s -u "experiments\007_spatial_memory\%ENTRY%" %*
exit /b %errorlevel%
