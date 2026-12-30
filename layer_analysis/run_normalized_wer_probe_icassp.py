#!/usr/bin/env python3
"""
Rerun ONLY the Whisper-Small low/high-WER probe using
Whisper-normalized English per-utterance WER.

Design constraints
------------------
* Reuse the original decoded reference/hypothesis WER caches.
* Reuse the original hidden-state caches.
* Preserve the rank-based tertile protocol (bottom 1/3 vs top 1/3).
* Do not rerun the domain (B1) or language (B2) probes.
* Do not overwrite any original cache/result.
* Merge the new B3 runs with the original B1/B2 results only for plotting,
  summary-table generation, and corrected statistical tests.

"""
from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path

import jiwer
import numpy as np
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests
from transformers import WhisperTokenizer

ASR_BASE = Path(os.environ.get("ASR_BASE_DIR", Path(__file__).resolve().parents[1] / "workspace")).resolve()
CACHE_DIR = Path(os.environ.get("ASR_LAYER_CACHE_DIR", ASR_BASE / "cache")).resolve()
RESULTS_DIR = Path(os.environ.get("ASR_LAYER_RESULTS_DIR", ASR_BASE / "results")).resolve()
FIG_DIR = Path(os.environ.get("ASR_FIG_DIR", ASR_BASE / "figures")).resolve()

N_SAMPLES = int(os.environ.get("PROBE_N_SAMPLES", "100"))
SEEDS = [int(x) for x in os.environ.get(
    "PROBE_SEEDS", "42,123,456,789,2024"
).split(",") if x.strip()]
CHECKPOINTS = ["pretrained", "en_ft", "ml_ft"]

ORIGINAL_PROBE = Path(os.environ.get(
    "ORIGINAL_PROBE_BOOTSTRAP",
    RESULTS_DIR / "probe_bootstrap.json",
)).resolve()

NORM_CACHE_DIR = CACHE_DIR / "normalized_b3"
B3_OUT = RESULTS_DIR / "probe_wer_normalized_bootstrap.json"
MERGED_OUT = RESULTS_DIR / "probe_bootstrap_icassp_normalized.json"
SUMMARY_OUT = RESULTS_DIR / "table_probe_summary_icassp_normalized.csv"
AUDIT_OUT = RESULTS_DIR / "b3_normalized_label_audit.csv"
STATS_JSON = RESULTS_DIR / "statistical_tests_icassp_normalized.json"
STATS_CSV = RESULTS_DIR / "statistical_tests_icassp_normalized.csv"
FIG_OUT = FIG_DIR / "fig1_probes.pdf"


def _resolve_normalizer() -> str:
    explicit = os.environ.get("NORMALIZER_MODEL") or os.environ.get("WHISPER_SMALL_CKPT")
    if explicit:
        return explicit
    return "openai/whisper-small"


def _load_tokenizer(model_id: str) -> WhisperTokenizer:
    p = Path(model_id)
    kwargs = {"local_files_only": True} if p.exists() else {}
    return WhisperTokenizer.from_pretrained(model_id, **kwargs)


def _safe_wer(ref: str, hyp: str) -> float:
    try:
        return float(jiwer.wer(ref, hyp))
    except Exception:
        # Match the conservative failure convention used by the original B3 helper.
        return 1.0


def _load_states(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing hidden-state cache: {path}")
    data = np.load(path, allow_pickle=True)
    states = {
        (int(k) if k != "__meta__" else k): data[k]
        for k in data.files
    }
    layer_keys = sorted(k for k in states if isinstance(k, int))
    if not layer_keys:
        raise RuntimeError(f"No integer layer arrays found in {path}")
    n_rows = {int(states[k].shape[0]) for k in layer_keys}
    if len(n_rows) != 1:
        raise RuntimeError(f"Layer row-count mismatch in {path}: {sorted(n_rows)}")
    return states


def _tertile_sets(records: list[dict], field: str) -> tuple[set[int], set[int]]:
    vals = np.asarray([float(r[field]) for r in records], dtype=float)
    order = np.argsort(vals)
    n_third = len(vals) // 3
    low_pos = order[:n_third]
    high_pos = order[len(vals) - n_third:]
    low_ids = {int(records[i]["idx"]) for i in low_pos}
    high_ids = {int(records[i]["idx"]) for i in high_pos}
    return low_ids, high_ids


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _bootstrap_stats(merged: dict) -> list[dict]:
    rows = []
    for ckpt in CHECKPOINTS:
        for task in ["domain", "language", "wer"]:
            seed_runs = merged[ckpt][task]
            if not seed_runs:
                raise RuntimeError(f"No runs for {ckpt}/{task}")
            n_layers = len(seed_runs[0])
            groups = [
                [float(seed_run[li]["panel_mean_f1"]) for seed_run in seed_runs]
                for li in range(n_layers)
            ]
            flat = np.asarray([v for g in groups for v in g], dtype=float)
            if len(np.unique(np.round(flat, 12))) <= 1:
                H, p = 0.0, 1.0
            else:
                H, p = kruskal(*groups)
            rows.append({
                "checkpoint": ckpt,
                "task": task,
                "H": float(H),
                "p_value": float(p),
                "n_layers": int(n_layers),
                "n_seeds": int(len(seed_runs)),
            })

    pvals = [r["p_value"] for r in rows]
    bonf_reject, bonf_p, _, _ = multipletests(pvals, alpha=0.05, method="bonferroni")
    fdr_reject, fdr_p, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    for r, br, bp, fr, fp in zip(rows, bonf_reject, bonf_p, fdr_reject, fdr_p):
        r["bonferroni_reject_0.05"] = bool(br)
        r["bonferroni_p_adj"] = float(bp)
        r["fdr_bh_reject_0.05"] = bool(fr)
        r["fdr_bh_p_adj"] = float(fp)
    return rows


def main() -> None:
    from layer_analysis.probe_panel import build_label_wer, run_probe_panel, aggregate_probe_bootstrap

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    NORM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not ORIGINAL_PROBE.is_file():
        raise FileNotFoundError(f"Missing original probe bootstrap: {ORIGINAL_PROBE}")

    with ORIGINAL_PROBE.open("r", encoding="utf-8") as f:
        original_probe = json.load(f)

    for ckpt in CHECKPOINTS:
        if ckpt not in original_probe:
            raise RuntimeError(f"Original probe missing checkpoint: {ckpt}")
        for task in ["domain", "language", "wer"]:
            if len(original_probe[ckpt].get(task, [])) != len(SEEDS):
                raise RuntimeError(
                    f"Expected {len(SEEDS)} original runs for {ckpt}/{task}, "
                    f"found {len(original_probe[ckpt].get(task, []))}"
                )

    normalizer_model = _resolve_normalizer()
    tokenizer = _load_tokenizer(normalizer_model)
    print("=" * 88)
    print("NORMALIZED WER PROBE (B3)")
    print(f"ASR_BASE          : {ASR_BASE}")
    print(f"CACHE_DIR         : {CACHE_DIR}")
    print(f"NORMALIZER_MODEL  : {normalizer_model}")
    print(f"N_SAMPLES         : {N_SAMPLES}")
    print(f"SEEDS             : {SEEDS}")
    print("Protocol          : rank-based tertile (bottom 1/3 vs top 1/3)")
    print("No decoding       : YES")
    print("No state extraction: YES")
    print("=" * 88)

    b3_results = {ckpt: {"wer": []} for ckpt in CHECKPOINTS}
    audit_rows: list[dict] = []
    seed_wer: dict[str, list[float]] = {ckpt: [] for ckpt in CHECKPOINTS}

    for ckpt in CHECKPOINTS:
        print(f"\n### {ckpt}")
        for seed in SEEDS:
            raw_cache = CACHE_DIR / f"wer_{ckpt}_en_test_s{seed}.json"
            state_cache = CACHE_DIR / f"states_{ckpt}_en_s{seed}.npz"
            if not raw_cache.is_file():
                raise FileNotFoundError(f"Missing original B3 WER cache: {raw_cache}")

            with raw_cache.open("r", encoding="utf-8") as f:
                raw_records = json.load(f)
            if len(raw_records) != min(N_SAMPLES, 104):
                # Dataset is 104 EN clips in the paper's setup; allow alternative N but fail loudly
                # if a cache is unexpectedly short.
                if len(raw_records) < 2 * (N_SAMPLES // 3):
                    raise RuntimeError(
                        f"Unexpectedly short WER cache {raw_cache}: n={len(raw_records)}"
                    )

            norm_records = []
            for r in raw_records:
                ref_raw = str(r.get("reference", ""))
                hyp_raw = str(r.get("hypothesis", ""))
                ref_norm = tokenizer.normalize(ref_raw).strip()
                hyp_norm = tokenizer.normalize(hyp_raw).strip()
                nr = dict(r)
                nr["wer_raw"] = float(r["wer"])
                nr["reference_normalized"] = ref_norm
                nr["hypothesis_normalized"] = hyp_norm
                nr["wer"] = _safe_wer(ref_norm, hyp_norm)
                nr["normalization"] = "WhisperTokenizer.normalize() English"
                norm_records.append(nr)

            norm_cache = NORM_CACHE_DIR / f"wer_{ckpt}_en_test_s{seed}_normalized.json"
            with norm_cache.open("w", encoding="utf-8") as f:
                json.dump(norm_records, f, indent=2, ensure_ascii=False)

            raw_low, raw_high = _tertile_sets(raw_records, "wer")
            norm_low, norm_high = _tertile_sets(norm_records, "wer")
            raw_mean = float(np.mean([float(r["wer"]) for r in raw_records]))
            norm_mean = float(np.mean([float(r["wer"]) for r in norm_records]))
            seed_wer[ckpt].append(norm_mean)

            states = _load_states(state_cache)
            n_state = int(next(states[k].shape[0] for k in states if isinstance(k, int)))
            if n_state != len(norm_records):
                raise RuntimeError(
                    f"State/WER row mismatch for {ckpt} seed {seed}: "
                    f"states={n_state}, WER={len(norm_records)}"
                )

            X_b3, y_b3 = build_label_wer(states, str(norm_cache), threshold="tertile")
            n0 = int(np.sum(y_b3 == 0))
            n1 = int(np.sum(y_b3 == 1))
            if n0 != n1 or n0 != len(norm_records) // 3:
                raise RuntimeError(
                    f"Unexpected tertile class counts {ckpt} seed {seed}: n0={n0}, n1={n1}"
                )

            print(
                f"seed={seed:<4d} raw_mean={100*raw_mean:6.2f}% "
                f"norm_mean={100*norm_mean:6.2f}% "
                f"low_changed={len(raw_low ^ norm_low):2d} "
                f"high_changed={len(raw_high ^ norm_high):2d}"
            )

            res = run_probe_panel(
                X_b3, y_b3,
                task_name="wer",
                checkpoint_tag=ckpt,
                random_state=seed,
            )
            b3_results[ckpt]["wer"].append(res)

            audit_rows.append({
                "checkpoint": ckpt,
                "seed": seed,
                "n_utterances": len(norm_records),
                "n_per_tertile_class": n0,
                "raw_mean_per_utterance_wer_pct": 100.0 * raw_mean,
                "normalized_mean_per_utterance_wer_pct": 100.0 * norm_mean,
                "low_ids_changed_symmetric_diff": len(raw_low ^ norm_low),
                "high_ids_changed_symmetric_diff": len(raw_high ^ norm_high),
                "low_overlap_n": len(raw_low & norm_low),
                "high_overlap_n": len(raw_high & norm_high),
                "normalized_cache": str(norm_cache),
            })

    with B3_OUT.open("w", encoding="utf-8") as f:
        json.dump(b3_results, f, indent=2)

    merged = copy.deepcopy(original_probe)
    for ckpt in CHECKPOINTS:
        merged[ckpt]["wer"] = b3_results[ckpt]["wer"]
    with MERGED_OUT.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    _write_csv(AUDIT_OUT, audit_rows)

    agg = aggregate_probe_bootstrap(merged)
    summary_rows = []
    for ckpt in CHECKPOINTS:
        domain_mean = np.asarray(agg[(ckpt, "domain")]["mean"], dtype=float)
        lang_mean = np.asarray(agg[(ckpt, "language")]["mean"], dtype=float)
        wer_mean = np.asarray(agg[(ckpt, "wer")]["mean"], dtype=float)
        wer_std = np.asarray(agg[(ckpt, "wer")]["std"], dtype=float)
        best_layer = int(np.argmax(wer_mean))
        seed_wer_arr = np.asarray(seed_wer[ckpt], dtype=float) * 100.0
        summary_rows.append({
            "checkpoint": ckpt,
            "domain_f1_min_original": float(np.min(domain_mean)),
            "language_f1_min_original": float(np.min(lang_mean)),
            "normalized_wer_probe_f1_best": float(wer_mean[best_layer]),
            "normalized_wer_probe_f1_std": float(wer_std[best_layer]),
            "normalized_wer_probe_best_layer": best_layer,
            "normalized_dec_wer_seed42_pct": float(seed_wer_arr[SEEDS.index(42)]) if 42 in SEEDS else float("nan"),
            "normalized_dec_wer_5seed_mean_pct": float(seed_wer_arr.mean()),
            "normalized_dec_wer_5seed_std_pct": float(seed_wer_arr.std()),
        })
    _write_csv(SUMMARY_OUT, summary_rows)

    stat_rows = _bootstrap_stats(merged)
    with STATS_JSON.open("w", encoding="utf-8") as f:
        json.dump(stat_rows, f, indent=2)
    _write_csv(STATS_CSV, stat_rows)

    # Generate the complete 3-panel figure with original B1/B2 + normalized B3.
    try:
        from layer_analysis.probe_panel import plot_probe_lines
        plot_probe_lines(
            single_seed_dict=None,
            bootstrap_agg=agg,
            out_path=str(FIG_OUT),
            show_chance_line=False,
        )
    except Exception as e:
        print(f"\nWARNING: plotting failed, computation/results are still valid: {e}")

    print("\n" + "=" * 88)
    print("NORMALIZED B3 COMPLETE")
    print(f"B3-only JSON      : {B3_OUT}")
    print(f"Merged probe JSON : {MERGED_OUT}")
    print(f"Summary CSV       : {SUMMARY_OUT}")
    print(f"Label audit CSV   : {AUDIT_OUT}")
    print(f"Stats JSON        : {STATS_JSON}")
    print(f"Stats CSV         : {STATS_CSV}")
    print(f"Figure            : {FIG_OUT}")
    print("\nPaper-facing compact summary:")
    for r in summary_rows:
        print(
            f"  {r['checkpoint']:10s} "
            f"B3={r['normalized_wer_probe_f1_best']:.3f}±{r['normalized_wer_probe_f1_std']:.3f} "
            f"(L{r['normalized_wer_probe_best_layer']})  "
            f"norm-dec-WER(seed42)={r['normalized_dec_wer_seed42_pct']:.2f}%"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
