@echo off
REM Double-click to run TrioFormer on Windows. Opens http://localhost:8000/docs when ready.
call "%~dp0scripts\win_setup.bat" || (pause & exit /b 1)
cd /d "%~dp0"
"%VPY%" run_local.py
pause
