@echo off
REM Double-click to re-run the encoder benchmark (about 30 seconds). Writes docs\benchmark\loss_curves.png
call "%~dp0scripts\win_setup.bat" || (pause & exit /b 1)
cd /d "%~dp0"
"%VPY%" -m scripts.benchmark_encoder
start "" "docs\benchmark\loss_curves.png"
pause
