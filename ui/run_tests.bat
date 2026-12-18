@echo off
REM Runs the TrioDeck tests (config safety, client error handling, three-cloud boundary).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run run_local.bat once first so the packages get installed.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pytest -q -c ..\tests_ui\pytest.ini ..\tests_ui
pause
