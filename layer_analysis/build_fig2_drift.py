#!/usr/bin/env python3
"""Draw the paper's Fig. 2 (representation drift) from the published results."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from layer_analysis.plot_style import apply_style, PALETTE

# Use the original large paper style
apply_style()

plt.rcParams.update({
    "axes.titlesize": 24,
    "axes.labelsize": 22,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 18,
})

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("ASR_LAYER_RESULTS_DIR", ROOT / "results")).resolve()
FIG_DIR = Path(os.environ.get("ASR_FIG_DIR", ROOT / "workspace" / "figures")).resolve()
FIG_DIR.mkdir(parents=True, exist_ok=True)

drift = json.loads(
    (RESULTS_DIR / "drift_bootstrap_recomputed_icassp.json").read_text(encoding="utf-8")
)
control = json.loads(
    (RESULTS_DIR / "general_drift_control.json").read_text(encoding="utf-8")
)

# Safety check: medical branch must match between the two result files
for metric in ("cosine_mean", "cka_mean"):
    a = np.asarray(drift["en_adaptation"][metric], dtype=float)
    b = np.asarray(control["medical"][metric], dtype=float)
    if not np.allclose(a, b, rtol=0, atol=1e-5):
        raise RuntimeError(f"Medical branch mismatch for {metric}")

series = [
    {
        "label": "Pretrained → Medical EN-FT",
        "data": control["medical"],
        "color": PALETTE["pretrained"],
        "marker": "o",
    },
    {
        "label": "Pretrained → General EN-FT",
        "data": control["general"],
        "color": "#CC79A7",   # magenta
        "marker": "^",
    },
    {
        "label": "Medical EN-FT → ML-FT",
        "data": drift["ml_continuation"],
        "color": PALETTE["en_ft"],
        "marker": "s",
    },
]

# Large, clear, two-column-friendly canvas
fig, axes = plt.subplots(1, 2, figsize=(14, 6.125), sharey=False)

panel_cfg = [
    ("cosine", "Cosine similarity", "(a) Cosine similarity"),
    ("cka", "Linear CKA", "(b) Linear CKA"),
]

for ax, (metric, ylabel, title) in zip(axes, panel_cfg):
    for item in series:
        mean = np.asarray(item["data"][f"{metric}_mean"], dtype=float)
        std = np.asarray(item["data"][f"{metric}_std"], dtype=float)
        layers = np.arange(len(mean))

        ax.plot(
            layers,
            mean,
            label=item["label"],
            color=item["color"],
            marker=item["marker"],
            linewidth=2.6,
            markersize=8,
        )
        ax.fill_between(
            layers,
            mean - std,
            mean + std,
            color=item["color"],
            alpha=0.20,
            linewidth=0,
        )

    ax.set_xlabel("Encoder layer", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_title(title, pad=14)
    ax.set_xticks(np.arange(13))
    ax.grid(True, alpha=0.35)

    if metric == "cosine":
        ax.legend(
            loc="lower left",
            frameon=True,
            fontsize=18,
        )

# Give a bit of breathing room
fig.subplots_adjust(
    left=0.075,
    right=0.995,
    bottom=0.16,
    top=0.84,
    wspace=0.20,
)

pdf = FIG_DIR / "fig2_drift.pdf"
svg = FIG_DIR / "fig2_drift.svg"

plt.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
plt.savefig(svg, bbox_inches="tight", pad_inches=0.08)
plt.close()

print("Saved:")
print(pdf)
print(svg)
