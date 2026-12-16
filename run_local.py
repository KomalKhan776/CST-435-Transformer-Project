"""Start TrioFormer on your computer: downloads the models (first time only), starts the API,
then opens the interactive docs in your browser. Windows: just double-click run_local.bat.

    python run_local.py

Press Ctrl+C (or close the window) to stop.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.getenv("API_PORT", "8000"))


def load_dotenv() -> None:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def wait_for(url: str, seconds: int) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(1)
    return False


def main() -> None:
    os.chdir(ROOT)
    load_dotenv()
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))  # models are kept inside the project folder
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    if not os.environ.get("DATABASE_URL"):
        print("Note: no DATABASE_URL in .env, so calls are logged in memory only (fine for trying it out).\n")

    print("Checking the three models (the first time this downloads about 800 MB) ...")
    if subprocess.call([sys.executable, "-m", "scripts.download_models"], cwd=ROOT, env=env) != 0:
        print("Model download failed. Check your internet connection and run this again.")
        return

    print(f"\nStarting the API on http://localhost:{PORT} ...")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(PORT)], cwd=ROOT, env=env)
    try:
        if not wait_for(f"http://localhost:{PORT}/healthz", 120):
            print("The API did not start. Scroll up for the first error message.")
            return
        if not os.getenv("NO_BROWSER"):
            webbrowser.open(f"http://localhost:{PORT}/docs")
        print(f"\nTrioFormer is running.\n  Docs (try every endpoint): http://localhost:{PORT}/docs\n"
              f"  Health:                    http://localhost:{PORT}/healthz\n"
              f"Test all endpoints from another window: double-click smoke_test.bat\n"
              f"Press Ctrl+C here to stop.\n")
        api.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if api.poll() is None:
            api.terminate()
        print("Stopped.")


if __name__ == "__main__":
    main()
