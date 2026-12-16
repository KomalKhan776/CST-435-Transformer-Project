@echo off
REM Double-click to run all unit tests (encoder block + API). Needs no internet and no database.
call "%~dp0scripts\win_setup.bat" || (pause & exit /b 1)
cd /d "%~dp0"
"%VPY%" -m pytest -v
pause
