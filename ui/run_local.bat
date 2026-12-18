@echo off
REM TrioDeck: double-click to run the Streamlit app on your own computer.
REM First run creates a virtual environment and installs packages (a few minutes).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating a Python virtual environment in ui\.venv ...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo Could not create the environment. Install Python 3.12 from python.org
        echo and tick "Add python.exe to PATH" during installation, then try again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt pytest
)

if not exist ".streamlit\secrets.toml" (
    copy ".streamlit\secrets.toml.example" ".streamlit\secrets.toml" >nul
    echo.
    echo I created ui\.streamlit\secrets.toml for you.
    echo Open it in VS Code, paste in the Render URL, Supabase URL and anon key, save it,
    echo then double-click run_local.bat again.
    start "" notepad ".streamlit\secrets.toml"
    pause
    exit /b 0
)

echo Starting TrioDeck at http://localhost:8501  (close this window to stop it)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
