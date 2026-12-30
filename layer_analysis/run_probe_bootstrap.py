"""
run_probe_bootstrap.py  —  entry point for the five-seed probe analysis.
Runs probe_panel.run_probe_panel for all 3 tasks × 3 checkpoints × 5 seeds.
Saves results to workspace/results/probe_bootstrap.json.

Environment variables:
  WHISPER_SMALL_CKPT, WHISPER_EN_FT_CKPT, WHISPER_ML_FT_CKPT   checkpoints
  EN_TEST_PATH, DE_TEST_PATH, MULTI_TEST_PATH                 processed test sets
  PROBE_N_SAMPLES   (optional, default 100) clips per probe run
  PROBE_SEEDS       (optional) comma-separated seed list
"""

import os, sys, json, gc
import numpy as np

# Caches and outputs default to <repo>/workspace, which Git ignores.
_WORKSPACE = os.path.abspath(os.environ.get("ASR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")))
ASR_BASE = _WORKSPACE

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from datasets import load_from_disk

from layer_analysis.layer_representation_drift import extract_pooled_states
from layer_analysis.probe_panel import (
    build_label_domain, build_label_language, build_label_wer,
    run_probe_panel,
)
from layer_analysis.wer_labeller import compute_wer_per_sample
from layer_analysis.prepare_general_contrast import load_general_contrast

# ── Config ───────────────────────────────────────────────────────────────────
PRETRAINED_CKPT = os.environ.get("WHISPER_SMALL_CKPT", "openai/whisper-small")
EN_FT_CKPT      = os.environ.get("WHISPER_EN_FT_CKPT",
    os.path.join(ASR_BASE, "whisper-finetuned-whisper-small/checkpoint-400"))
ML_FT_CKPT      = os.environ.get("WHISPER_ML_FT_CKPT",
    os.path.join(ASR_BASE, "checkpoint-400-multilingual/checkpoint-1400"))

EN_TEST_PATH     = os.environ.get("EN_TEST_PATH",
    os.path.join(ASR_BASE, "processed_test_dataset"))
DE_TEST_PATH     = os.environ.get("DE_TEST_PATH",
    os.path.join(ASR_BASE, "processed_german_test_dataset"))
MULTI_TEST_PATH  = os.environ.get("MULTI_TEST_PATH",
    os.path.join(ASR_BASE, "processed_multilingual_test_dataset"))

CACHE_DIR   = os.environ.get("ASR_LAYER_CACHE_DIR",
                             os.path.join(_WORKSPACE, "cache"))
RESULTS_DIR = os.path.join(_WORKSPACE, "results")
OUT_PATH    = os.path.join(RESULTS_DIR, "probe_bootstrap.json")

N_SAMPLES = int(os.environ.get("PROBE_N_SAMPLES", 100))
SEEDS_STR = os.environ.get("PROBE_SEEDS", "42,123,456,789,2024")
SEEDS     = [int(s) for s in SEEDS_STR.split(",")]

# ── Load datasets ─────────────────────────────────────────────────────────────
print("Loading datasets…")
dataset_en   = load_from_disk(EN_TEST_PATH)
dataset_de   = load_from_disk(DE_TEST_PATH)
dataset_multi= load_from_disk(MULTI_TEST_PATH)
libri_ds = load_general_contrast()

device    = "cuda" if torch.cuda.is_available() else "cpu"
processor = WhisperProcessor.from_pretrained(PRETRAINED_CKPT)

CHECKPOINTS = {
    "pretrained": PRETRAINED_CKPT,
    "en_ft":      EN_FT_CKPT,
    "ml_ft":      ML_FT_CKPT,
}
CKPT_LANGUAGES = {
    "pretrained": "english",
    "en_ft":      "english",
    "ml_ft":      "english",   # default; DE subset decoded separately
}

# ── Bootstrap loop ────────────────────────────────────────────────────────────
all_results = {tag: {task: [] for task in ["domain", "language", "wer"]}
               for tag in CHECKPOINTS}

for ckpt_tag, ckpt_path in CHECKPOINTS.items():
    print(f"\n{'='*60}")
    print(f"Checkpoint: {ckpt_tag}  ({ckpt_path})")

    print(f"  Loading model…")
    model = WhisperForConditionalGeneration.from_pretrained(ckpt_path).to(device)
    model.eval()


    for seed in SEEDS:
        print(f"\n  Seed {seed}…")

        # Compute the same indices extract_pooled_states will use for this seed
        rng = np.random.default_rng(seed)
        n_avail = len(dataset_en)
        en_indices = rng.choice(n_avail, size=min(N_SAMPLES, n_avail),
                                replace=False).tolist()

        # ── WER cache (computed once per checkpoint, not per seed) ────────────────
        def _cache(tag2: str, lang: str) -> str:
            return os.path.join(CACHE_DIR,
                                f"states_{tag2}_{lang}_s{seed}.npz")


        # Extract states — one extraction for EN medical, shared across B1/B2/B3
        states_en_medical = extract_pooled_states(
            model, processor, dataset_en, N_SAMPLES, seed,
            cache_path=_cache(ckpt_tag, "en"),
        )
        states_general = extract_pooled_states(
            model, processor, libri_ds, N_SAMPLES, seed,
            cache_path=_cache(ckpt_tag, "libri"),
        )
        states_de = extract_pooled_states(
            model, processor, dataset_de, N_SAMPLES, seed,
            cache_path=_cache(ckpt_tag, "de"),
        )

        # WER cache: scored only on the same en_indices used above
        wer_cache = compute_wer_per_sample(
            model, processor, dataset_en,
            checkpoint_tag=ckpt_tag,
            split=f"en_test_s{seed}",
            language=CKPT_LANGUAGES[ckpt_tag],
            indices=en_indices,
        )

        # B1 — domain
        X_b1, y_b1 = build_label_domain(states_en_medical, states_general)
        res_b1 = run_probe_panel(X_b1, y_b1, "domain", ckpt_tag,
                                 random_state=seed)
        all_results[ckpt_tag]["domain"].append(res_b1)

        # B2 — language
        X_b2, y_b2 = build_label_language(states_en_medical, states_de)
        res_b2 = run_probe_panel(X_b2, y_b2, "language", ckpt_tag,
                                 random_state=seed)
        all_results[ckpt_tag]["language"].append(res_b2)

        # B3 — WER
        X_b3, y_b3 = build_label_wer(states_en_medical, wer_cache, threshold="tertile")
        res_b3 = run_probe_panel(X_b3, y_b3, "wer", ckpt_tag,
                                 random_state=seed)
        all_results[ckpt_tag]["wer"].append(res_b3)

    # Free GPU memory before loading next checkpoint
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(OUT_PATH, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n✅ Probe bootstrap results saved → {OUT_PATH}")
