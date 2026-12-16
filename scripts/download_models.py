"""Download the three pretrained checkpoints into the Hugging Face cache (HF_HOME).

Render runs this during the build (scripts/render_build.sh); run_local.bat runs it on the first start.
Only the files the API needs are fetched (PyTorch safetensors weights, configs, tokenizer files).
Already-downloaded files are skipped, so running it again is quick.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.config import get_settings  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]


def main() -> None:
    from huggingface_hub import snapshot_download

    s = get_settings()
    for model_id in (s.bert_model, s.gpt2_model, s.t5_model):
        if Path(model_id).is_dir():  # a local folder was configured: nothing to download
            print(f"{model_id:40s} local folder, nothing to download")
            continue
        t0 = time.perf_counter()
        path = snapshot_download(model_id, allow_patterns=PATTERNS)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2**20
        print(f"{model_id:40s} ready ({size:.0f} MB, {time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
