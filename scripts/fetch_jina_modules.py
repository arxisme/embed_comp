#!/usr/bin/env python3
"""
scripts/fetch_jina_modules.py

Downloads ALL Python files from jinaai/xlm-roberta-flash-implementation
directly into the existing modules cache hash directory so offline
cluster execution can find every file it needs.
"""
import os
import sys
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

# The exact hash directory that Transformers created and expects files in
HASH_DIR = BASE / "models" / ".cache" / "modules" / "transformers_modules" / \
           "jinaai" / "xlm_hyphen_roberta_hyphen_flash_hyphen_implementation" / \
           "845308d0fd72a8406a3e378450e1a09522790419"

HASH_DIR.mkdir(parents=True, exist_ok=True)
print(f"Target cache directory: {HASH_DIR}")
print(f"Files currently present: {[f for f in HASH_DIR.iterdir() if f.suffix == '.py']}")

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
    sys.exit(1)

print("\nDownloading ALL files from jinaai/xlm-roberta-flash-implementation ...")
tmp_dir = BASE / "models" / ".cache" / "_tmp_xlm_roberta_flash"
try:
    snapshot_download(
        repo_id="jinaai/xlm-roberta-flash-implementation",
        local_dir=str(tmp_dir),
        ignore_patterns=["*.md", "*.txt", ".gitattributes"]
    )
    print(f"Download complete. Copying .py files to cache...")
    copied = []
    for f in tmp_dir.rglob("*.py"):
        dst = HASH_DIR / f.name
        shutil.copy2(f, dst)
        copied.append(f.name)
    print(f"\nCopied {len(copied)} files:")
    for name in sorted(copied):
        print(f"  ✓ {name}")
    # Cleanup
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nAll done! Files in cache:")
    for f in sorted(HASH_DIR.iterdir()):
        if f.suffix == '.py':
            print(f"  {f.name}")
except Exception as e:
    print(f"ERROR: {e}")
    sys.exit(1)
