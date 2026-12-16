@echo off
REM Double-click to call every endpoint once. Press Enter for your local API, or paste your Render URL.
call "%~dp0scripts\win_setup.bat" || (pause & exit /b 1)
cd /d "%~dp0"
set "URL="
set /p URL="API address (press Enter for http://localhost:8000, or paste https://....onrender.com): "
if "%URL%"=="" set "URL=http://localhost:8000"
"%VPY%" -m scripts.smoke_test %URL%
pause
