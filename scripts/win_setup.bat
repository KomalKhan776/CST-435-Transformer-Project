@echo off
REM Shared by the .bat files in the project folder: makes sure .venv exists and has every package.
REM First time: 5-10 minutes. After that: a second.
cd /d "%~dp0.."
set "VPY=%cd%\.venv\Scripts\python.exe"
if exist "%VPY%" goto :installed
echo Creating a Python environment in .venv ...
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
) else (
    python -m venv .venv
)
if not exist "%VPY%" goto :nopython

:installed
if exist ".venv\trioformer.installed" exit /b 0
echo Installing packages (first run only, this takes a while) ...
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements-dev.txt
if errorlevel 1 goto :failed
echo installed> ".venv\trioformer.installed"
exit /b 0

:nopython
echo.
echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" on the first screen of the installer. Then run this again.
exit /b 1

:failed
echo.
echo Package installation failed. Scroll up for the first red error line and send it to Claude.
exit /b 1
