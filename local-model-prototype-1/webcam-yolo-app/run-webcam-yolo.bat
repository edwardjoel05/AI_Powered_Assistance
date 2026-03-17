@echo off
setlocal

cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
  set "PYTHON_CMD=py -3"
) else (
  where python >nul 2>nul
  if %errorlevel%==0 (
    set "PYTHON_CMD=python"
  )
)

if not defined PYTHON_CMD (
  echo Python 3.9 or newer was not found.
  echo Install Python, then double-click this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating local virtual environment...
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 goto :fail
)

set "VENV_PYTHON=.venv\Scripts\python.exe"
set "SETUP_MARKER=.venv\.setup-complete"

if not exist "%SETUP_MARKER%" goto install
powershell -NoProfile -Command "if ((Get-Item 'requirements.txt').LastWriteTimeUtc -gt (Get-Item '.venv\\.setup-complete').LastWriteTimeUtc) { exit 1 }"
if errorlevel 1 goto install
goto launch

:install
echo Installing app dependencies...
"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 goto :fail
"%VENV_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
type nul > "%SETUP_MARKER%"

:launch
"%VENV_PYTHON%" launcher.py
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo The app failed to launch.
pause
exit /b 1
