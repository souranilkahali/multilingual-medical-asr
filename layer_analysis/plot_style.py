"""
plot_style.py — shared paper-figure style for the layer-wise analysis.
Import and call apply_style() before drawing Fig 1-3 so fonts, colors,
and markers are consistent across all figures.
"""

import matplotlib

# ── Font sizes (tuned for figures shrunk to ~3.3-7in in the paper) ─────────
FONT_SIZES = {
    "title":  20,
    "label":  20,
    "tick":   17,
    "legend": 18,
}

LINE_WIDTH  = 2.8
MARKER_SIZE = 10


def apply_style():
    matplotlib.rcParams.update({
        "font.size":        FONT_SIZES["tick"],
        "axes.titlesize":   FONT_SIZES["title"],
        "axes.labelsize":   FONT_SIZES["label"],
        "xtick.labelsize":  FONT_SIZES["tick"],
        "ytick.labelsize":  FONT_SIZES["tick"],
        "legend.fontsize":  FONT_SIZES["legend"],
        "lines.linewidth":  LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "axes.grid":        True,
        "grid.alpha":       0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


apply_style()

# ── Canonical colorblind-safe palette (Wong) ────────────────────────────────
PALETTE = {
    "pretrained": "#0072B2",
    "en_ft":      "#E69F00",
    "ml_ft":      "#CC79A7",
}
MARKERS = {
    "pretrained": "o",
    "en_ft":      "s",
    "ml_ft":      "^",
}
CKPT_LABELS = {
    "pretrained": "Pretrained",
    "en_ft":      "EN-FT",
    "ml_ft":      "ML-FT",
}

# Drift pairs (Fig 1) reuse the same three colours/markers
DRIFT_PALETTE = {
    "en_adaptation":   PALETTE["pretrained"],
    "ml_continuation": PALETTE["en_ft"],
    "cross_lingual":   PALETTE["ml_ft"],
}
DRIFT_MARKERS = {
    "en_adaptation":   MARKERS["pretrained"],
    "ml_continuation": MARKERS["en_ft"],
    "cross_lingual":   MARKERS["ml_ft"],
}
DRIFT_LABELS = {
    "en_adaptation":   "Pretrained → EN-FT",
    "ml_continuation": "EN-FT → ML-FT",
    "cross_lingual":   "ML-FT: EN vs DE",
}

TASK_TITLES = {
    "domain":   "(a) Domain probe\nMedical English vs. LibriSpeech English",
    "language": "(b) Language probe\nMedical English vs. Medical German",
    "wer":      "(c) Error-predictability probe\nLow-WER vs. High-WER English utterances",
}
