#!/usr/bin/env bash
# Render build command (render.yaml): bash scripts/render_build.sh
set -e
pip install --upgrade pip
# 1) CPU-only PyTorch: about 200 MB instead of several GB of GPU libraries Render cannot use anyway.
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
  || echo "WARNING: CPU-only torch not found, falling back to the default PyPI build (bigger)."
# 2) everything else (torch is already satisfied, so it is not downloaded again)
pip install -r requirements.txt
# 3) download the three checkpoints now, so the running service never waits on the internet
python -m scripts.download_models
