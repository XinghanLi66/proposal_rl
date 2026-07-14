#!/usr/bin/env python3
"""Download Qwen2.5-7B-Instruct from HuggingFace if not already available.

Set MODEL_DIR to point at an existing local copy of the model to skip the
download entirely.
"""
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = str(REPO_ROOT / "runs" / "model_cache")
HF_ID = "Qwen/Qwen2.5-7B-Instruct"
PATH_FILE = str(REPO_ROOT / "runs" / "model_path.txt")

# Check known local paths first: MODEL_DIR override, then any cached snapshot
CANDIDATES = [
    os.environ.get("MODEL_DIR", ""),
    str(Path(CACHE_DIR) / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots"),
]
for c in CANDIDATES:
    if not c:
        continue
    p = Path(c)
    if p.is_dir() and (p / "config.json").exists():
        print(f"Found existing model: {c}")
        Path(PATH_FILE).write_text(c)
        sys.exit(0)
    # Check snapshot subdirs
    if p.is_dir():
        for snap in sorted(p.iterdir()):
            if (snap / "config.json").exists():
                print(f"Found existing snapshot: {snap}")
                Path(PATH_FILE).write_text(str(snap))
                sys.exit(0)

Path(PATH_FILE).parent.mkdir(parents=True, exist_ok=True)
print(f"Downloading {HF_ID} to {CACHE_DIR} ...")
path = snapshot_download(HF_ID, cache_dir=CACHE_DIR)
print(f"Downloaded to: {path}")
Path(PATH_FILE).write_text(path)
