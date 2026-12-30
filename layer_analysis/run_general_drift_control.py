#!/usr/bin/env python
# coding: utf-8
"""
Compare layer-wise drift from the same pretrained Whisper-Small
checkpoint after medical-English fine-tuning vs size/step-matched general-English
fine-tuning.

The comparison is evaluated on the SAME medical English test utterances for both
adapted models, so the only experimental difference is the fine-tuning data.

Inputs (env-overridable):
  WHISPER_SMALL_CKPT
  WHISPER_EN_FT_CKPT
  WHISPER_GENERAL_FT_CKPT
  EN_TEST_PATH
  GENERAL_DRIFT_N_SAMPLES      default 100
  GENERAL_DRIFT_SEEDS          default 42,123,456,789,2024
  ASR_LAYER_CACHE_DIR
  ASR_FIG_DIR

Outputs:
  workspace/results/general_drift_control.json
  workspace/results/general_drift_control.csv
  workspace/figures/fig_general_domain_control.{pdf|svg}

Interpretation of delta_drift columns:
  delta_drift = medical_drift - general_drift
  positive => medical fine-tuning changed the representation more
  negative => general fine-tuning changed the representation more
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Caches and outputs default to <repo>/workspace, which Git ignores.
_WORKSPACE = os.path.abspath(os.environ.get("ASR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")))

from layer_analysis.layer_representation_drift import compute_drift_pair, extract_pooled_states

ASR_BASE = _WORKSPACE
PRETRAINED_CKPT = os.environ.get("WHISPER_SMALL_CKPT", "openai/whisper-small")
MEDICAL_FT_CKPT = os.environ.get(
    "WHISPER_EN_FT_CKPT",
    os.path.join(ASR_BASE, "whisper-finetuned-whisper-small", "checkpoint-400"),
)
GENERAL_FT_CKPT = os.environ.get(
    "WHISPER_GENERAL_FT_CKPT",
    os.path.join(ASR_BASE, "whisper-finetuned-whisper-small-general-control", "checkpoint-400"),
)
EN_TEST_PATH = os.environ.get("EN_TEST_PATH", os.path.join(ASR_BASE, "processed_test_dataset"))

N_SAMPLES = int(os.environ.get("GENERAL_DRIFT_N_SAMPLES", "100"))
SEEDS = [int(x) for x in os.environ.get(
    "GENERAL_DRIFT_SEEDS", "42,123,456,789,2024"
).split(",") if x.strip()]

CACHE_DIR = os.environ.get("ASR_LAYER_CACHE_DIR", os.path.join(_WORKSPACE, "cache"))
RESULTS_DIR = os.environ.get("ASR_LAYER_RESULTS_DIR", os.path.join(_WORKSPACE, "results"))
FIG_DIR = os.environ.get("ASR_FIG_DIR", os.path.join(_WORKSPACE, "figures"))
FIG_EXT = os.environ.get("ASR_FIGURE_EXT", "pdf")
OUT_JSON = os.path.join(RESULTS_DIR, "general_drift_control.json")
OUT_CSV = os.path.join(RESULTS_DIR, "general_drift_control.csv")
OUT_FIG = os.path.join(FIG_DIR, f"fig_general_domain_control.{FIG_EXT}")

_LOCAL_ONLY = (
    os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
    or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() == "1"
)


def _pretrained_kw():
    return {"local_files_only": True} if _LOCAL_ONLY else {}


def _require(path: str, label: str):
    if path.startswith("openai/"):
        return
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {label}: {path}")


_require(MEDICAL_FT_CKPT, "medical EN-FT checkpoint")
_require(GENERAL_FT_CKPT, "general-control checkpoint")
_require(EN_TEST_PATH, "medical English test dataset")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

dataset_en = load_from_disk(EN_TEST_PATH)
processor = WhisperProcessor.from_pretrained(
    PRETRAINED_CKPT, task="transcribe", language="english", **_pretrained_kw()
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TAGS = {
    "pretrained": PRETRAINED_CKPT,
    "medical_en_ft": MEDICAL_FT_CKPT,
    "general_en_ft": GENERAL_FT_CKPT,
}


def cache_path(tag: str, seed: int) -> str:
    # Dedicated namespace avoids accidentally reusing an older cache from
    # a different dataset/path definition.
    return os.path.join(CACHE_DIR, f"control_states_{tag}_medical_en_s{seed}.npz")


print("Extracting matched hidden states for general-domain control...")
for tag, ckpt in TAGS.items():
    print(f"\n=== {tag}: {ckpt} ===")
    model = WhisperForConditionalGeneration.from_pretrained(ckpt, **_pretrained_kw()).to(device)
    model.eval()
    for seed in SEEDS:
        extract_pooled_states(
            model,
            processor,
            dataset_en,
            n_samples=N_SAMPLES,
            seed=seed,
            cache_path=cache_path(tag, seed),
        )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

per_seed = []
for seed in SEEDS:
    states_pre = extract_pooled_states(
        None, processor, dataset_en, N_SAMPLES, seed, cache_path=cache_path("pretrained", seed)
    )
    states_med = extract_pooled_states(
        None, processor, dataset_en, N_SAMPLES, seed, cache_path=cache_path("medical_en_ft", seed)
    )
    states_gen = extract_pooled_states(
        None, processor, dataset_en, N_SAMPLES, seed, cache_path=cache_path("general_en_ft", seed)
    )
    per_seed.append({
        "seed": seed,
        "medical": compute_drift_pair(states_pre, states_med),
        "general": compute_drift_pair(states_pre, states_gen),
    })

if not per_seed:
    raise RuntimeError("No completed drift-control seeds.")


def stack(which: str, metric: str) -> np.ndarray:
    return np.asarray([r[which][metric] for r in per_seed], dtype=float)

med_cos = stack("medical", "cosine")
gen_cos = stack("general", "cosine")
med_cka = stack("medical", "cka")
gen_cka = stack("general", "cka")

# Similarity -> drift magnitude. Positive paired delta means more medical drift.
med_cos_drift = 1.0 - med_cos
gen_cos_drift = 1.0 - gen_cos
med_cka_drift = 1.0 - med_cka
gen_cka_drift = 1.0 - gen_cka

def mean_std(a: np.ndarray):
    return a.mean(axis=0), a.std(axis=0, ddof=0)

summary = {
    "experiment": "general-domain control",
    "evaluation_dataset": EN_TEST_PATH,
    "n_samples_per_seed": N_SAMPLES,
    "seeds": SEEDS,
    "n_completed": len(per_seed),
    "pretrained_checkpoint": PRETRAINED_CKPT,
    "medical_checkpoint": MEDICAL_FT_CKPT,
    "general_checkpoint": GENERAL_FT_CKPT,
    "medical": {},
    "general": {},
    "paired_delta_drift": {},
}
for name, arr in (
    ("cosine", med_cos), ("cka", med_cka),
    ("cosine_drift", med_cos_drift), ("cka_drift", med_cka_drift),
):
    m, s = mean_std(arr)
    summary["medical"][f"{name}_mean"] = m.tolist()
    summary["medical"][f"{name}_std"] = s.tolist()
for name, arr in (
    ("cosine", gen_cos), ("cka", gen_cka),
    ("cosine_drift", gen_cos_drift), ("cka_drift", gen_cka_drift),
):
    m, s = mean_std(arr)
    summary["general"][f"{name}_mean"] = m.tolist()
    summary["general"][f"{name}_std"] = s.tolist()

for metric, med_arr, gen_arr in (
    ("cosine", med_cos_drift, gen_cos_drift),
    ("cka", med_cka_drift, gen_cka_drift),
):
    delta = med_arr - gen_arr
    m, s = mean_std(delta)
    summary["paired_delta_drift"][f"{metric}_mean"] = m.tolist()
    summary["paired_delta_drift"][f"{metric}_std"] = s.tolist()

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

n_layers = med_cos.shape[1]
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    fieldnames = [
        "layer",
        "medical_cosine_mean", "medical_cosine_std",
        "general_cosine_mean", "general_cosine_std",
        "medical_cka_mean", "medical_cka_std",
        "general_cka_mean", "general_cka_std",
        "medical_cosine_drift_mean", "general_cosine_drift_mean", "delta_cosine_drift_mean",
        "medical_cka_drift_mean", "general_cka_drift_mean", "delta_cka_drift_mean",
    ]
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for li in range(n_layers):
        w.writerow({
            "layer": li,
            "medical_cosine_mean": summary["medical"]["cosine_mean"][li],
            "medical_cosine_std": summary["medical"]["cosine_std"][li],
            "general_cosine_mean": summary["general"]["cosine_mean"][li],
            "general_cosine_std": summary["general"]["cosine_std"][li],
            "medical_cka_mean": summary["medical"]["cka_mean"][li],
            "medical_cka_std": summary["medical"]["cka_std"][li],
            "general_cka_mean": summary["general"]["cka_mean"][li],
            "general_cka_std": summary["general"]["cka_std"][li],
            "medical_cosine_drift_mean": summary["medical"]["cosine_drift_mean"][li],
            "general_cosine_drift_mean": summary["general"]["cosine_drift_mean"][li],
            "delta_cosine_drift_mean": summary["paired_delta_drift"]["cosine_mean"][li],
            "medical_cka_drift_mean": summary["medical"]["cka_drift_mean"][li],
            "general_cka_drift_mean": summary["general"]["cka_drift_mean"][li],
            "delta_cka_drift_mean": summary["paired_delta_drift"]["cka_mean"][li],
        })

# Quick-look figure; the paper's Fig. 2 is drawn by build_fig2_drift.py.
import matplotlib.pyplot as plt
try:
    from layer_analysis.plot_style import apply_style
    apply_style()
except Exception:
    pass

layers = np.arange(n_layers)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, metric, ylabel in (
    (axes[0], "cosine", "Cosine similarity"),
    (axes[1], "cka", "Linear CKA"),
):
    for label, key, marker in (
        ("Pretrained → Medical EN-FT", "medical", "o"),
        ("Pretrained → General EN-FT", "general", "s"),
    ):
        mean = np.asarray(summary[key][f"{metric}_mean"])
        std = np.asarray(summary[key][f"{metric}_std"])
        ax.plot(layers, mean, marker=marker, label=label)
        ax.fill_between(layers, mean - std, mean + std, alpha=0.18)
    ax.set_xlabel("Encoder layer")
    ax.set_ylabel(ylabel)
    ax.set_xticks(layers)
    ax.legend()
fig.suptitle("Size- and step-matched general-domain control")
fig.tight_layout()
fig.savefig(OUT_FIG, bbox_inches="tight")
plt.close(fig)

print(f"Wrote {OUT_JSON}")
print(f"Wrote {OUT_CSV}")
print(f"Wrote {OUT_FIG}")
print("Interpretation: positive delta_*_drift means medical FT caused more drift than general FT.")
