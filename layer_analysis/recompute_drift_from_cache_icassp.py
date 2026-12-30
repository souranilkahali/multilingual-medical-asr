#!/usr/bin/env python3
"""
Recompute the corrected five-seed drift summary from existing hidden-state caches.

No model loading and no decoding are performed.

Inputs:
  cache/states_pretrained_en_s{seed}.npz
  cache/states_en_ft_en_s{seed}.npz
  cache/states_ml_ft_en_s{seed}.npz
  cache/states_ml_ft_de_s{seed}.npz

Output:
  results/drift_bootstrap_recomputed_icassp.json

If results/general_drift_control.json exists, the script also checks that the
recomputed Pretrained->EN-FT branch matches the medical branch of the
general-domain control.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

from layer_analysis.layer_representation_drift import compute_drift_pair

WORKSPACE = Path(os.environ.get("ASR_BASE_DIR", Path(__file__).resolve().parents[1] / "workspace")).resolve()
CACHE_DIR = Path(os.environ.get("ASR_LAYER_CACHE_DIR", WORKSPACE / "cache")).resolve()
RESULTS_DIR = Path(os.environ.get("ASR_LAYER_RESULTS_DIR", WORKSPACE / "results")).resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [
    int(x) for x in os.environ.get(
        "DRIFT_SEEDS", "42,123,456,789,2024"
    ).split(",") if x.strip()
]
OUT = RESULTS_DIR / "drift_bootstrap_recomputed_icassp.json"


def load_states(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    return {
        (int(k) if k != "__meta__" else k): data[k]
        for k in data.files
    }


def cache(tag: str, lang: str, seed: int) -> Path:
    return CACHE_DIR / f"states_{tag}_{lang}_s{seed}.npz"


def aggregate(per_seed: list[dict], pair: str) -> dict:
    out = {}
    for metric in ("cosine", "cka"):
        mat = np.asarray([r[pair][metric] for r in per_seed], dtype=float)
        out[f"{metric}_mean"] = mat.mean(axis=0).tolist()
        # Keep the original convention: population SD across the five seeded subsamples.
        out[f"{metric}_std"] = mat.std(axis=0, ddof=0).tolist()
    return out


def main() -> None:
    per_seed = []

    for seed in SEEDS:
        pre_en = load_states(cache("pretrained", "en", seed))
        enft_en = load_states(cache("en_ft", "en", seed))
        mlft_en = load_states(cache("ml_ft", "en", seed))
        mlft_de = load_states(cache("ml_ft", "de", seed))

        n_pre = int(pre_en["__meta__"][1]) if "__meta__" in pre_en else len(pre_en[0])
        n_enft = int(enft_en["__meta__"][1]) if "__meta__" in enft_en else len(enft_en[0])
        n_ml_en = int(mlft_en["__meta__"][1]) if "__meta__" in mlft_en else len(mlft_en[0])
        n_ml_de = int(mlft_de["__meta__"][1]) if "__meta__" in mlft_de else len(mlft_de[0])

        if min(n_pre, n_enft, n_ml_en) < 100:
            raise RuntimeError(
                f"seed={seed}: EN cache unexpectedly short "
                f"(pre={n_pre}, en_ft={n_enft}, ml_ft={n_ml_en})"
            )
        if n_ml_de < 1:
            raise RuntimeError(f"seed={seed}: DE cache is empty")

        per_seed.append({
            "seed": seed,
            "en_adaptation": compute_drift_pair(pre_en, enft_en),
            "ml_continuation": compute_drift_pair(enft_en, mlft_en),
            "cross_lingual": compute_drift_pair(mlft_en, mlft_de),
        })
        print(
            f"seed={seed}: EN n={n_pre}/{n_enft}/{n_ml_en}; "
            f"DE n={n_ml_de}; OK"
        )

    result = {
        "en_adaptation": aggregate(per_seed, "en_adaptation"),
        "ml_continuation": aggregate(per_seed, "ml_continuation"),
        "cross_lingual": aggregate(per_seed, "cross_lingual"),
        "seeds": SEEDS,
        "n_completed": len(per_seed),
    }

    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote: {OUT}")

    control_path = RESULTS_DIR / "general_drift_control.json"
    if control_path.is_file():
        control = json.loads(control_path.read_text(encoding="utf-8"))
        if "medical" in control:
            for metric in ("cosine_mean", "cka_mean"):
                a = np.asarray(result["en_adaptation"][metric], dtype=float)
                b = np.asarray(control["medical"][metric], dtype=float)
                err = float(np.max(np.abs(a - b)))
                print(f"medical-branch check {metric}: max_abs_diff={err:.12g}")
                if err > 1e-5:  # float32 states differ slightly between machines
                    raise RuntimeError(
                        f"Medical branch mismatch for {metric}: {err}"
                    )
            print("Medical branch matches general-domain control: YES")


if __name__ == "__main__":
    main()
