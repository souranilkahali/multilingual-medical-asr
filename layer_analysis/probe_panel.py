"""
probe_panel.py  —  Analysis B
Three probing tasks over mean-pooled hidden states from each encoder layer.

B1  domain   — medical (label=1) vs general (label=0)
B2  language — EN (label=0) vs DE (label=1)
B3  WER      — low-WER (label=0) vs high-WER (label=1), rank-based tertile split

Public API
----------
build_label_domain(states_medical, states_general) -> (X_by_layer, y)
build_label_language(states_en, states_de)         -> (X_by_layer, y)
build_label_wer(states, wer_cache_path, threshold) -> (X_by_layer, y)
run_probe_panel(X_by_layer, y, task_name,
                checkpoint_tag, n_folds, pca_components,
                random_state)                       -> list[dict]
plot_probe_heatmap(panel_results_dict, out_path)    -> None
plot_rank_stability(panel_results_list, out_path)   -> None
"""

import os
import json
import numpy as np


import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from layer_analysis.plot_style import (
    apply_style, PALETTE, MARKERS, CKPT_LABELS, TASK_TITLES,
)

apply_style()

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score as _f1, silhouette_score
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import rankdata

# ── Paths ────────────────────────────────────────────────────────────────────
# Caches and outputs default to <repo>/workspace, which Git ignores.
_WORKSPACE = os.path.abspath(os.environ.get("ASR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")))
FIG_DIR   = os.environ.get("ASR_FIG_DIR",   os.path.join(_WORKSPACE, "figures"))
FIGURE_EXT= os.environ.get("ASR_FIGURE_EXT","pdf")


def _fig_path(stem: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    return os.path.join(FIG_DIR, f"{stem}.{FIGURE_EXT}")


# ── Label builders ───────────────────────────────────────────────────────────

def build_label_domain(
    states_medical: dict,
    states_general: dict,
) -> tuple:
    """
    Stack medical (label=1) and general (label=0) pooled states.

    states_medical / states_general: dicts layer_idx → np.ndarray (n, d)
    Returns (X_by_layer, y) where X_by_layer is a list (one array per layer).
    """
    layer_keys = sorted(
        k for k in states_medical
        if k != "__meta__" and not str(k).startswith("__")
    )
    X_by_layer, y = [], None

    for li in layer_keys:
        A = states_medical[li]   # (n_med, d)
        B = states_general[li]   # (n_gen, d)
        X_layer = np.vstack([A, B])
        labels  = np.array([1] * len(A) + [0] * len(B), dtype=np.int32)
        X_by_layer.append(X_layer)
        if y is None:
            y = labels   # same for every layer

    return X_by_layer, y


def build_label_language(
    states_en: dict,
    states_de: dict,
) -> tuple:
    """EN=0, DE=1."""
    return build_label_domain(states_de, states_en)   # de=1, en=0 via domain builder


def build_label_wer(
    states: dict,
    wer_cache_path: str,
    threshold: str = "tertile",
) -> tuple:
    """
    Load per-utterance WER from wer_labeller.py output.

    threshold="tertile"  (default, robust):
        Rank samples by WER ascending. Keep bottom third (label=0, low-WER)
        and top third (label=1, high-WER). Middle third is DROPPED.
        Tied WER values are ordered by np.argsort, whose tie order differs between
        CPUs. After normalization most utterances tie at zero, so class membership,
        and therefore the scores, can change from machine to machine (see README).
        Applied identically to ALL checkpoints for comparability.

    threshold="median"  (legacy):
        Keep all samples; median split. Can collapse when too few samples
        fall above the median (degenerate folds with n_folds_eff < 2).

    Row i in states[layer] must correspond to wer_data[i] (same subsample order).
    """
    with open(wer_cache_path) as f:
        wer_data = json.load(f)   # list of {"idx": int, "wer": float, ...}

    wer_values = np.array([d["wer"] for d in wer_data])
    n_total = len(wer_values)

    if threshold == "tertile":
        # Rank-based tertile: sort indices by WER value
        sorted_idx = np.argsort(wer_values)          # ascending rank
        n_third    = n_total // 3                     # floor division

        low_idx  = sorted_idx[:n_third]               # bottom third  → label=0
        high_idx = sorted_idx[n_total - n_third:]     # top third     → label=1
        # middle third (sorted_idx[n_third : n_total - n_third]) is dropped

        selected_indices = np.concatenate([low_idx, high_idx])
        y = np.array(
            [0] * len(low_idx) + [1] * len(high_idx),
            dtype=np.int32,
        )
    else:  # "median" — legacy behaviour
        cut = float(np.median(wer_values))
        y = (wer_values >= cut).astype(np.int32)
        selected_indices = np.arange(n_total)

    layer_keys = sorted(
        k for k in states
        if k != "__meta__" and not str(k).startswith("__")
    )

    X_by_layer = []
    for li in layer_keys:
        arr = np.array(states[li])
        X_by_layer.append(arr[selected_indices])

    n = min(len(X_by_layer[0]), len(y))
    return [X[:n] for X in X_by_layer], y[:n]


# ── Core probe panel ─────────────────────────────────────────────────────────

def run_probe_panel(
    X_by_layer: list,
    y: np.ndarray,
    task_name: str = "domain",
    checkpoint_tag: str = "default",
    n_folds: int = 5,
    pca_components: int = 50,
    random_state: int = 42,
) -> list:
    """
    Run the three-probe panel (LogReg + LinearSVC + MLP) in stratified CV
    for each layer.

    Returns a list of dicts, one per layer:
    {
      "layer":           int,
      "task":            str,
      "checkpoint_tag":  str,
      "logreg_f1":       float,
      "svc_f1":          float,
      "mlp_f1":          float,
      "panel_mean_f1":   float,
      "mutual_info":     float,
      "silhouette":      float,
      "mean_probe_rank": float,
      "rank_std":        float,
      "_fold_panel_means": list[float],  # kept for rank stability
    }
    """
    n_layers = len(X_by_layer)
    y = np.array(y)
    n_folds_eff = min(n_folds, int(sum(y == 0)), int(sum(y == 1)))
    cv = StratifiedKFold(n_splits=max(2, n_folds_eff),
                         shuffle=True, random_state=random_state)

    probes = {
        "logreg": LogisticRegression(class_weight="balanced",
                                     random_state=random_state,
                                     max_iter=1000, C=1.0),
        "svc":    LinearSVC(class_weight="balanced",
                            random_state=random_state,
                            max_iter=2000, C=1.0),
        "mlp":    MLPClassifier(hidden_layer_sizes=(64,),
                                max_iter=500,
                                random_state=random_state),
    }

    layer_results = []

    for li, X_raw in enumerate(X_by_layer):
        X = np.array(X_raw, dtype=np.float32)

        # ── Descriptive geometry features (MI, silhouette) — fit on full data ──
        # These are reported as geometry summaries, NOT used for classification.
        if X.shape[1] > pca_components:
            _full_pca = PCA(
                n_components=min(pca_components, X.shape[0] - 1),
                random_state=random_state,
            ).fit_transform(MinMaxScaler().fit_transform(X))
            X_desc = _full_pca
        else:
            X_desc = X

        try:
            mi_vals = mutual_info_classif(X_desc, y, random_state=random_state)
            mi = float(np.mean(mi_vals))
        except Exception:
            mi = 0.0
        try:
            sil = float(silhouette_score(X_desc, y)) if len(np.unique(y)) > 1 else 0.0
        except Exception:
            sil = 0.0

        # ── Probe panel: scaler + PCA fit on TRAIN only, per fold ──
        probe_fold_f1 = {name: [] for name in probes}
        fold_panel_means = []

        for train_idx, test_idx in cv.split(X, y):
            X_tr_raw, X_te_raw = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            if X_tr_raw.shape[1] > pca_components:
                scaler = MinMaxScaler().fit(X_tr_raw)
                X_tr_s = scaler.transform(X_tr_raw)
                X_te_s = scaler.transform(X_te_raw)
                n_comp = min(pca_components, X_tr_s.shape[0] - 1, X_tr_s.shape[1])
                pca = PCA(n_components=n_comp, random_state=random_state).fit(X_tr_s)
                X_tr = pca.transform(X_tr_s)
                X_te = pca.transform(X_te_s)
            else:
                X_tr, X_te = X_tr_raw, X_te_raw

            fold_f1s = []
            for name, clf in probes.items():
                try:
                    clf.fit(X_tr, y_tr)
                    f = _f1(y_te, clf.predict(X_te), average="macro", zero_division=0)
                except Exception:
                    f = 0.0
                probe_fold_f1[name].append(f)
                fold_f1s.append(f)
            fold_panel_means.append(float(np.mean(fold_f1s)))

        layer_results.append({
            "layer":            li,
            "task":             task_name,
            "checkpoint_tag":   checkpoint_tag,
            "logreg_f1":        float(np.mean(probe_fold_f1["logreg"])),
            "svc_f1":           float(np.mean(probe_fold_f1["svc"])),
            "mlp_f1":           float(np.mean(probe_fold_f1["mlp"])),
            "panel_mean_f1":    float(np.mean(fold_panel_means)),
            "mutual_info":      mi,
            "silhouette":       sil,
            "_fold_panel_means": fold_panel_means,
            "mean_probe_rank":  None,
            "rank_std":         None,
        })

    # ── Rank stability across layers ─────────────────────────────────────────
    n_folds_actual = len(layer_results[0]["_fold_panel_means"]) if layer_results else 0
    if n_folds_actual > 0:
        fold_scores = np.array(
            [r["_fold_panel_means"] for r in layer_results]
        ).T   # shape: (n_folds, n_layers)
        for fi, row in enumerate(fold_scores):
            ranks = rankdata(-row)   # rank 1 = best
            for li, r in enumerate(layer_results):
                layer_results[li].setdefault("_rank_acc", []).append(float(ranks[li]))

        for r in layer_results:
            ra = r.pop("_rank_acc", [])
            r["mean_probe_rank"] = float(np.mean(ra)) if ra else None
            r["rank_std"]        = float(np.std(ra))  if ra else None

    return layer_results


# ── Figures ──────────────────────────────────────────────────────────────────

def plot_probe_heatmap(
    panel_results_dict: dict,
    out_path: str | None = None,
) -> None:
    """
    Draw Fig 2: probe-F1 heatmap.

    panel_results_dict: {(checkpoint_tag, task_name): list_of_layer_dicts}
    Rows = layers, columns = (checkpoint, task) combinations.
    """
    out_path = out_path or _fig_path("fig2_probe_heatmap")

    # Build matrix
    col_keys  = sorted(panel_results_dict.keys(),
                       key=lambda t: (t[0], t[1]))   # (ckpt, task)
    n_layers  = max(len(v) for v in panel_results_dict.values())
    matrix    = np.full((n_layers, len(col_keys)), np.nan)

    for ci, col_key in enumerate(col_keys):
        for rd in panel_results_dict[col_key]:
            matrix[rd["layer"], ci] = rd["panel_mean_f1"]

    col_labels = [f"{ck}\n{tk}" for ck, tk in col_keys]

    fig, ax = plt.subplots(figsize=(max(10, len(col_keys) * 1.8), 9))

    sns.heatmap(
    matrix,
    ax=ax,
    annot=True, fmt=".2f",
    annot_kws={"size": 13},
    xticklabels=col_labels,
    yticklabels=[str(i) for i in range(n_layers)],
    cmap="YlOrRd", vmin=0.0, vmax=1.0,
    linewidths=0.4, linecolor="white",
    cbar_kws={"label": "Panel-mean macro-F1"},
    )
    ax.set_title("Probing F1 per layer — 3 tasks × 3 checkpoints", fontsize=18)
    ax.set_xlabel("Checkpoint / Task", fontsize=16)
    ax.set_ylabel("Encoder layer", fontsize=16)
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", labelsize=14)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=13)
    cbar.ax.yaxis.label.set_size(14)
    plt.subplots_adjust(bottom=0.18)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Fig 2 saved → {out_path}")


def plot_rank_stability(
    panel_results_list: list,
    out_path: str | None = None,
) -> None:
    """
    Draw Fig 3: mean probe rank ± std per layer (lower rank = better).

    panel_results_list: flat list of layer dicts from run_probe_panel
                        (may be the aggregate over multiple seeds).
    """
    out_path = out_path or _fig_path("fig3_rank_stability")

    layers     = [r["layer"] for r in panel_results_list]
    mean_ranks = [r.get("mean_probe_rank") or 0.0 for r in panel_results_list]
    rank_stds  = [r.get("rank_std") or 0.0        for r in panel_results_list]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(layers, mean_ranks, yerr=rank_stds,
           color=PALETTE["pretrained"], alpha=0.85, capsize=5,
           error_kw={"elinewidth": 1.5})
    ax.invert_yaxis()   # rank 1 (best) at top
    ax.set_xlabel("Encoder layer")
    ax.set_ylabel("Mean probe rank (lower = better)")
    ax.set_title("Layer rank stability across CV folds")
    ax.set_xticks(layers)
    plt.tight_layout()

    base, _ = os.path.splitext(out_path)

    for ext in ["pdf", "svg"]:
        save_path = f"{base}.{ext}"
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved -> {save_path}")

    plt.close()
    print(f"  ✅ Fig 3 saved → {out_path}")


def aggregate_probe_bootstrap(probe_bootstrap: dict) -> dict:
    """
    Convert raw probe_bootstrap.json into per-(ckpt, task) mean/std arrays.
    Returns {(ckpt, task): {"mean": [...], "std": [...], "n_seeds": int}}
    """
    out = {}
    for ckpt, tasks in probe_bootstrap.items():
        if not isinstance(tasks, dict):
            continue
        for task, seed_runs in tasks.items():
            if not seed_runs:
                continue
            mat = np.array([
                [layer["panel_mean_f1"] for layer in run]
                for run in seed_runs
            ])   # (n_seeds, n_layers)
            out[(ckpt, task)] = {
                "mean":    mat.mean(axis=0).tolist(),
                "std":     mat.std(axis=0).tolist(),
                "n_seeds": mat.shape[0],
            }
    return out


def plot_probe_lines(
    single_seed_dict: dict | None = None,
    bootstrap_agg:    dict | None = None,
    out_path: str | None = None,
    show_chance_line: bool = False,
) -> None:
    """
    Paper Fig. 1: three layer-wise line panels (domain, language, WER).
    """
    out_path = out_path or _fig_path("fig2_probe_lines")

    tasks = ["domain", "language", "wer"]
    ckpts = ["pretrained", "en_ft", "ml_ft"]

    fig, axes = plt.subplots(1, 3, figsize=(24, 7), sharey=False)

    for ax, task in zip(axes, tasks):
        for ckpt in ckpts:
            key = (ckpt, task)
            if bootstrap_agg and key in bootstrap_agg:
                vals = np.array(bootstrap_agg[key]["mean"])
                stds = np.array(bootstrap_agg[key]["std"])
                layers = np.arange(len(vals))
                ax.plot(layers, vals,
                        marker=MARKERS[ckpt], color=PALETTE[ckpt],
                        label=CKPT_LABELS[ckpt])
                ax.fill_between(layers, vals - stds, vals + stds,
                                color=PALETTE[ckpt], alpha=0.18)
            elif single_seed_dict and key in single_seed_dict:
                rows = single_seed_dict[key]
                layers = np.array([r["layer"] for r in rows])
                vals   = np.array([r["panel_mean_f1"] for r in rows])
                ax.plot(layers, vals,
                        marker=MARKERS[ckpt], color=PALETTE[ckpt],
                        label=CKPT_LABELS[ckpt])

        ax.set_title(TASK_TITLES[task])
        ax.set_xlabel("Encoder layer")
        ax.set_ylabel("Probe macro-F1")
        ax.set_xticks(np.arange(13))

        if task in ("domain", "language"):
            ax.set_ylim(0.979, 1.002)
            ax.set_yticks([0.980, 0.985, 0.990, 0.995, 1.000])
        else:
            ax.set_ylim(0.425, 0.74)
            ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
            if show_chance_line:
                ax.axhline(
                    0.5,
                    color="grey",
                    linestyle="--",
                    linewidth=1.8,
                    alpha=0.8,
                    label="reference F1=0.5",
                )

        if task == "wer":
            ax.legend(loc="upper right", frameon=True)
        else:
            ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()

    base, _ = os.path.splitext(out_path)

    for ext in ["pdf", "svg"]:
        save_path = f"{base}.{ext}"
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved -> {save_path}")

    plt.close()
    print(f"  Probe figure saved -> {out_path}")
