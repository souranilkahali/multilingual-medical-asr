"""
layer_representation_drift.py  —  Analysis A
Computes per-layer representation drift between checkpoint pairs using
cosine similarity and Linear CKA.

Three drift pairs:
  1. Pretrained → EN-FT        (English adaptation)
  2. EN-FT     → ML-FT         (multilingual continuation)
  3. ML-FT EN-subset vs DE-subset  (cross-lingual gap inside final model)

Public API
----------
extract_pooled_states(model, processor, dataset, n_samples, seed, cache_path) -> dict
compute_drift_pair(states_A, states_B) -> dict
run_drift_analysis(ckpt_pretrained, ckpt_en_ft, ckpt_ml_ft,
                   dataset_en, dataset_de, n_samples, seed) -> dict
plot_drift_curves(results, out_path) -> None
run_drift_bootstrap(ckpt_pretrained, ckpt_en_ft, ckpt_ml_ft,
                    dataset_en, dataset_de, n_samples, seeds) -> dict
"""

import os
import numpy as np
import torch

# ── Figure settings (match project convention) ─────────────────────────────

import matplotlib
import matplotlib.pyplot as plt
from layer_analysis.plot_style import apply_style, DRIFT_PALETTE, DRIFT_MARKERS, DRIFT_LABELS

apply_style()

FIGURE_EXT = os.environ.get("ASR_FIGURE_EXT", "pdf")
# Caches and outputs default to <repo>/workspace, which Git ignores.
_WORKSPACE = os.path.abspath(os.environ.get("ASR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")))
FIG_DIR    = os.environ.get("ASR_FIG_DIR",
                            os.path.join(_WORKSPACE, "figures"))
CACHE_DIR  = os.environ.get("ASR_LAYER_CACHE_DIR",
                            os.path.join(_WORKSPACE, "cache"))


def _fig_path(stem: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    return os.path.join(FIG_DIR, f"{stem}.{FIGURE_EXT}")


# ── CKA ────────────────────────────────────────────────────────────────────

def _centering_matrix(n: int) -> np.ndarray:
    return np.eye(n) - np.ones((n, n)) / n


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA between two (n_samples × d) matrices.
    Both are mean-centred before computing the Gram matrices.
    Returns a scalar in [0, 1].
    """
    n = X.shape[0]
    H = _centering_matrix(n)
    K = X @ X.T          # Gram matrices
    L = Y @ Y.T
    KH = H @ K @ H
    LH = H @ L @ H
    numerator   = np.trace(KH @ LH)
    denominator = np.sqrt(np.trace(KH @ KH) * np.trace(LH @ LH))
    if denominator < 1e-10:
        return 0.0
    return float(numerator / denominator)


# ── Hidden state extraction ─────────────────────────────────────────────────

def extract_pooled_states(
    model,
    processor,
    dataset,
    n_samples: int = 100,
    seed: int = 42,
    cache_path: str | None = None,
) -> dict:
    """
    Extract mean-pooled hidden states for n_samples clips.

    Returns
    -------
    dict  layer_idx (int) → np.ndarray of shape (n_valid, hidden_dim)
          Also includes "__meta__": {"n_requested", "n_valid", "seed"}
    """
    if cache_path and os.path.isfile(cache_path):
        print(f"  ✔  Loading cached states from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return {(int(k) if k != "__meta__" else k): data[k] for k in data.files}

    rng = np.random.default_rng(seed)
    n_avail = len(dataset)
    indices = rng.choice(n_avail, size=min(n_samples, n_avail), replace=False).tolist()
    subset  = dataset.select(indices)

    model.eval()
    device = next(model.parameters()).device
    encoder = model.model.encoder

    # Collect per-layer pools: layer_idx → list of 1-D numpy vectors
    layer_pools: dict[int, list] = {}
    n_valid = 0

    for sample in subset:
        try:
            # Support pre-processed input_features (shape [80, 3000]) or raw audio
            if "input_features" in sample:
                feat = np.array(sample["input_features"], dtype=np.float32)
            else:
                # Common Voice / LibriSpeech: raw waveform in sample["audio"]["array"]
                audio  = np.array(sample["audio"]["array"], dtype=np.float32)
                inputs = processor(audio,
                                   sampling_rate=sample["audio"]["sampling_rate"],
                                   return_tensors="pt")
                feat   = inputs.input_features.squeeze(0).numpy()   # [80, 3000]

            # Shape must be [80, 3000]; add batch dim
            t = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                out = encoder(t, output_hidden_states=True, return_dict=True)

            for li, hs in enumerate(out.hidden_states):
                # hs: [1, time, hidden]; mean over time → [hidden]
                vec = hs[0].mean(dim=0).cpu().numpy()
                layer_pools.setdefault(li, []).append(vec)

            n_valid += 1
        except Exception as e:
            print(f"    ⚠️  Sample skipped: {e}")

    # Stack into arrays
    result: dict = {li: np.stack(vecs) for li, vecs in layer_pools.items()}
    result["__meta__"] = np.array(
        [n_samples, n_valid, seed], dtype=np.int64
    )   # stored as 1-D array for npz compatibility

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, **{str(k): v for k, v in result.items()})
        print(f"  ✅ Cached states → {cache_path}  (n_valid={n_valid})")

    return result


# ── Drift computation ───────────────────────────────────────────────────────

def compute_drift_pair(
    states_A: dict,
    states_B: dict,
) -> dict:
    """
    Given two pooled-state dicts (same clips via matched cache), compute
    per-layer cosine similarity and Linear CKA.

    Returns {"cosine": [float × n_layers], "cka": [float × n_layers]}
    The two dicts must share the same layer indices (excluding "__meta__").
    """
    from scipy.spatial.distance import cosine as _cosine

    layer_keys = sorted(
        k for k in states_A if k != "__meta__" and not str(k).startswith("__")
    )
    cosine_vals, cka_vals = [], []

    for li in layer_keys:
        A = states_A[li]   # shape (n, d)
        B = states_B[li]

        n = min(len(A), len(B))
        A, B = A[:n], B[:n]

        # Cosine similarity between mean representations
        mean_A = A.mean(axis=0)
        mean_B = B.mean(axis=0)
        cos_sim = float(1.0 - _cosine(mean_A, mean_B))
        cosine_vals.append(cos_sim)

        # Linear CKA
        cka_vals.append(linear_cka(A, B))

    return {"cosine": cosine_vals, "cka": cka_vals, "n_layers": len(layer_keys)}


# ── Main analysis orchestrator ──────────────────────────────────────────────

def run_drift_analysis(
    model_pretrained,
    model_en_ft,
    model_ml_ft,
    processor,
    dataset_en,
    dataset_de,
    n_samples: int = 100,
    seed: int = 42,
) -> dict:
    """
    Run all three drift pairs for a single seed.

    NOTE: Pass models one at a time to avoid OOM.
          This function expects all three models already loaded.
          On a memory-constrained single GPU, call extract_pooled_states
          per model separately (saving to cache), then call this function
          with model=None and rely on cache_path.

    Returns dict with keys:
      "en_adaptation":   {"cosine": [...], "cka": [...]}
      "ml_continuation": {"cosine": [...], "cka": [...]}
      "cross_lingual":   {"cosine": [...], "cka": [...]}
      "seed": int
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    def _cache(tag: str, lang: str) -> str:
        return os.path.join(CACHE_DIR, f"states_{tag}_{lang}_s{seed}.npz")

    print(f"\n── Extracting states: pretrained / EN ({n_samples} clips, seed={seed}) ──")
    states_pre_en = extract_pooled_states(
        model_pretrained, processor, dataset_en, n_samples, seed,
        cache_path=_cache("pretrained", "en"),
    )
    print(f"── Extracting states: EN-FT / EN ──")
    states_enft_en = extract_pooled_states(
        model_en_ft, processor, dataset_en, n_samples, seed,
        cache_path=_cache("en_ft", "en"),
    )
    print(f"── Extracting states: ML-FT / EN ──")
    states_mlft_en = extract_pooled_states(
        model_ml_ft, processor, dataset_en, n_samples, seed,
        cache_path=_cache("ml_ft", "en"),
    )
    print(f"── Extracting states: ML-FT / DE ──")
    states_mlft_de = extract_pooled_states(
        model_ml_ft, processor, dataset_de, n_samples, seed,
        cache_path=_cache("ml_ft", "de"),
    )

    return {
        "en_adaptation":   compute_drift_pair(states_pre_en,  states_enft_en),
        "ml_continuation": compute_drift_pair(states_enft_en, states_mlft_en),
        "cross_lingual":   compute_drift_pair(states_mlft_en, states_mlft_de),
        "seed":            seed,
    }


# ── Bootstrap wrapper (used by run_drift_bootstrap.py) ─────────────────────

def run_drift_bootstrap(
    model_pretrained,
    model_en_ft,
    model_ml_ft,
    processor,
    dataset_en,
    dataset_de,
    n_samples: int = 100,
    seeds: list | None = None,
) -> dict:
    """
    Run run_drift_analysis over multiple seeds; aggregate mean ± std per layer.

    Returns dict with keys (one per drift pair):
      "en_adaptation", "ml_continuation", "cross_lingual"
    Each value: {"cosine_mean", "cosine_std", "cka_mean", "cka_std"}
    Plus "seeds", "n_completed".
    """
    seeds = seeds or [42, 123, 456, 789, 2024]
    per_seed = []

    for s in seeds:
        try:
            r = run_drift_analysis(
                model_pretrained, model_en_ft, model_ml_ft, processor,
                dataset_en, dataset_de, n_samples=n_samples, seed=s,
            )
            per_seed.append(r)
        except Exception as e:
            print(f"  ⚠️  Seed {s} failed: {e}")

    def _agg(key: str, metric: str) -> dict:
        mat = np.array([r[key][metric] for r in per_seed])   # (n_seeds, n_layers)
        return {
            f"{metric}_mean": mat.mean(axis=0).tolist(),
            f"{metric}_std":  mat.std(axis=0).tolist(),
        }

    out = {}
    for pair in ("en_adaptation", "ml_continuation", "cross_lingual"):
        out[pair] = {**_agg(pair, "cosine"), **_agg(pair, "cka")}

    out["seeds"]       = seeds
    out["n_completed"] = len(per_seed)
    return out


# ── Figure (Fig 1) ──────────────────────────────────────────────────────────

def plot_drift_curves(
    results: dict,
    out_path: str | None = None,
) -> None:
    """
    Draw Fig 1: two panels (cosine + CKA), three drift curves each.

    results is either the output of run_drift_analysis (single seed, no std)
    or run_drift_bootstrap (mean + std keys).
    """
    out_path = out_path or _fig_path("fig1_drift_curves")


    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=False)

    for ax, metric, ylabel in zip(
        axes,
        ["cosine", "cka"],
        ["Cosine similarity", "Linear CKA"],
    ):
        for pair_key, label in DRIFT_LABELS.items():
            if pair_key not in results:
                continue
            d = results[pair_key]
            color  = DRIFT_PALETTE[pair_key]
            marker = DRIFT_MARKERS[pair_key]

            if f"{metric}_mean" in d:
                mean = np.array(d[f"{metric}_mean"])
                std  = np.array(d[f"{metric}_std"])
                layers = np.arange(len(mean))
                ax.plot(layers, mean, marker=marker, label=label, color=color, linewidth=2.4,
                    markersize=7,)
                ax.fill_between(layers, mean - std, mean + std,
                                alpha=0.20, color=color, linewidth=0,)
            elif metric in d:
                vals = np.array(d[metric])
                layers = np.arange(len(vals))
                ax.plot(layers, vals, marker=marker, label=label, color=color, linewidth=2.4,
                    markersize=7,)

        ax.set_xlabel("Encoder layer")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Representation drift — {ylabel}")
        ax.set_xticks(np.arange(13))
        legend_loc = "lower left" if metric == "cosine" else "center left"
        ax.legend(loc=legend_loc, frameon=True)

    plt.tight_layout()

    base, _ = os.path.splitext(out_path)

    for ext in ["pdf", "svg"]:
        save_path = f"{base}.{ext}"
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved -> {save_path}")

    plt.close()
