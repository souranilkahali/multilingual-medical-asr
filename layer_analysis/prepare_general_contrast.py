"""
prepare_general_contrast.py
Download and cache contrast data needed for Analysis A (drift) and Analysis B (probing).
  - LibriSpeech test-clean: 100-clip subsample → cache/librispeech_100/

Run once with network access:
    python -m layer_analysis.prepare_general_contrast
"""

import os
import sys

# ── Paths ──────────────────────────────────────────────────────────────────
# Caches and outputs default to <repo>/workspace, which Git ignores.
_WORKSPACE = os.path.abspath(os.environ.get("ASR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")))
CACHE_DIR    = os.environ.get("ASR_LAYER_CACHE_DIR", os.path.join(_WORKSPACE, "cache"))
LIBRI_CACHE  = os.path.join(CACHE_DIR, "librispeech_100")
N_SAMPLES    = int(os.environ.get("CONTRAST_N_SAMPLES", 100))
SEED         = int(os.environ.get("CONTRAST_SEED", 42))

# HPC offline flags (same convention as the rest of the project)
HF_OFFLINE = os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def _download_librispeech(n: int, seed: int) -> None:
    """Download and cache n LibriSpeech test-clean clips."""
    from datasets import load_dataset
    print(f"⬇️  Downloading LibriSpeech test-clean ({n} clips, seed={seed})…")
    ds = load_dataset("librispeech_asr", split="test.clean", trust_remote_code=True)
    rng_idx = list(range(len(ds)))
    import random; random.seed(seed); random.shuffle(rng_idx)
    subset = ds.select(rng_idx[:n])
    # Rename columns to a common schema: audio → input_audio, text stays text
    subset = subset.rename_column("file", "file_name")
    subset.save_to_disk(LIBRI_CACHE)
    print(f"  ✅ Saved {len(subset)} clips → {LIBRI_CACHE}")


def prepare(force: bool = False) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    if HF_OFFLINE:
        print("⚠️  HF_HUB_OFFLINE=1 — skipping downloads.")
    else:
        if not os.path.isdir(LIBRI_CACHE) or force:
            _download_librispeech(N_SAMPLES, SEED)
        else:
            print(f"  ✔  LibriSpeech cache exists: {LIBRI_CACHE}")


def load_general_contrast():
    """
    Load cached LibriSpeech contrast dataset.
    Returns librispeech_ds only. DE contrast uses dataset_de (medical).
    """
    from datasets import load_from_disk
    if not os.path.isdir(LIBRI_CACHE):
        raise FileNotFoundError(
            f"LibriSpeech cache not found at {LIBRI_CACHE}. "
            "Run layer_analysis.prepare_general_contrast first."
        )
    libri_ds = load_from_disk(LIBRI_CACHE)
    print(f"  ✔  Loaded LibriSpeech ({len(libri_ds)} clips)")
    return libri_ds


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true",
                   help="Re-download even if cache already exists")
    args = p.parse_args()
    prepare(force=args.force)
