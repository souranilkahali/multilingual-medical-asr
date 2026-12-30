#!/usr/bin/env python3
# coding: utf-8

"""
Re-score the already cached Table-I predictions with text normalization.

NO decoding is performed.

"normalization": (
    "Whisper standard text normalization: "
    "English tokenizer.normalize() for EN; "
    "tokenizer.basic_normalize(remove_diacritics=False) for DE"
),

Outputs:
  results/table1_bootstrap_normalized_results.json
  results/table1_bootstrap_normalized_results.csv
  results/table1_raw_vs_normalized.csv

Normalized WER/CER are bootstrapped over utterances.
SemScore is preserved from the original cached per-utterance values.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import jiwer
import numpy as np

# Import the exact row definitions / JSONL loader used for the paper.
from evaluation import evaluate_table1_bootstrap as original


BASE = Path(
    os.environ.get("ASR_BASE_DIR", Path(__file__).resolve().parents[1] / "workspace")
).resolve()

PRED_DIR = BASE / "predictions" / "table1_predictions"
RES_DIR = BASE / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

N_BOOT = int(os.environ.get("N_BOOT", "1000"))
BOOT_SEED = int(os.environ.get("BOOT_SEED", "42"))

OUT_JSON = RES_DIR / "table1_bootstrap_normalized_results.json"
OUT_CSV = RES_DIR / "table1_bootstrap_normalized_results.csv"
AUDIT_CSV = RES_DIR / "table1_raw_vs_normalized.csv"


from transformers import WhisperTokenizer

NORMALIZER_MODEL = os.environ.get(
    "NORMALIZER_MODEL",
    "openai/whisper-small",
)

score_tokenizer = WhisperTokenizer.from_pretrained(
    NORMALIZER_MODEL,
    **original._pretrained_kw(),
)


def normalize_text(text: str, lang: str) -> str:
    text = str(text)

    if lang == "en":
        # Standard Whisper English normalizer
        return score_tokenizer.normalize(text).strip()

    if lang == "de":
        # Standard multilingual/basic normalizer.
        # Preserve German diacritics: ä, ö, ü, ß.
        return score_tokenizer.basic_normalize(
            text,
            remove_diacritics=False,
        ).strip()

    raise ValueError(f"Unsupported language: {lang!r}")


def safe_metric(refs, preds, metric):
    try:
        return 100.0 * float(metric(refs, preds))
    except Exception:
        return float("nan")


def metrics(refs, preds):
    return {
        "wer": safe_metric(refs, preds, jiwer.wer),
        "cer": safe_metric(refs, preds, jiwer.cer),
    }


def bootstrap_pair(refs, preds, sem, langs,
                   n_boot=N_BOOT, seed=BOOT_SEED):
    n = len(refs)

    assert len(preds) == n
    assert len(sem) == n
    assert len(langs) == n

    norm_refs = [
        normalize_text(text, lang)
        for text, lang in zip(refs, langs)
    ]

    norm_preds = [
        normalize_text(text, lang)
        for text, lang in zip(preds, langs)
    ]

    raw_point = metrics(refs, preds)
    norm_point = metrics(norm_refs, norm_preds)

    sem_arr = np.asarray(sem, dtype=float)

    raw_wers = []
    raw_cers = []
    norm_wers = []
    norm_cers = []
    sems = []

    rng = np.random.default_rng(seed)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)

        r_raw = [refs[i] for i in idx]
        p_raw = [preds[i] for i in idx]

        r_norm = [norm_refs[i] for i in idx]
        p_norm = [norm_preds[i] for i in idx]

        raw_wers.append(safe_metric(r_raw, p_raw, jiwer.wer))
        raw_cers.append(safe_metric(r_raw, p_raw, jiwer.cer))

        norm_wers.append(safe_metric(r_norm, p_norm, jiwer.wer))
        norm_cers.append(safe_metric(r_norm, p_norm, jiwer.cer))

        sems.append(float(np.nanmean(sem_arr[idx])))

    def summarize(point, values):
        a = np.asarray(values, dtype=float)
        return {
            "point": float(point),
            "boot_mean": float(np.nanmean(a)),
            "boot_std": float(np.nanstd(a, ddof=1)),
            "ci_lo": float(np.nanpercentile(a, 2.5)),
            "ci_hi": float(np.nanpercentile(a, 97.5)),
        }

    sem_point = float(np.nanmean(sem_arr))

    return {
        "n_utterances": n,

        # Normalized metrics (paper Table 1)
        "wer": summarize(norm_point["wer"], norm_wers),
        "cer": summarize(norm_point["cer"], norm_cers),
        "semscore": summarize(sem_point, sems),

        # Unnormalized values retained for comparison
        "raw_wer": summarize(raw_point["wer"], raw_wers),
        "raw_cer": summarize(raw_point["cer"], raw_cers),

        "n_boot": n_boot,
        "seed": seed,
        "normalization": (
            "Whisper tokenizer.normalize() for English; "
            "Whisper tokenizer.basic_normalize(remove_diacritics=False) for German"
        ),
        "normalizer_model": NORMALIZER_MODEL,
    }


def load_row(row):
    refs, preds, sem, langs = [], [], [], []

    for cell in row["cells"]:
        d = original.load_predictions_jsonl(cell)

        refs.extend(d["ref"])
        preds.extend(d["pred"])
        sem.extend(d["sem"])
        langs.extend(d["lang"])

    return refs, preds, sem, langs


def main():
    rows = original.build_result_rows()

    print("=" * 90)
    print("Normalized Table-I bootstrap")
    print(f"Prediction dir : {PRED_DIR}")
    print(f"Rows           : {len(rows)}")
    print(f"N_BOOT         : {N_BOOT}")
    print(f"BOOT_SEED      : {BOOT_SEED}")
    print("=" * 90)

    # Check all required cell JSONLs before starting
    missing = []

    for row in rows:
        for cell in row["cells"]:
            path = PRED_DIR / f"{cell}.jsonl"
            if not path.exists():
                missing.append(str(path))

    missing = sorted(set(missing))

    if missing:
        print("\nERROR: missing prediction files:")
        for x in missing:
            print("  ", x)
        raise SystemExit(1)

    results = {}

    audit_rows = []

    for i, row in enumerate(rows, 1):
        rid = row["row_id"]
        refs, preds, sem, langs = load_row(row)

        bad_langs = sorted(set(langs) - {"en", "de"})
        if bad_langs:
            raise ValueError(
                f"{rid}: unexpected ref_lang values: {bad_langs}"
            )

        print(
            f"[{i:02d}/{len(rows):02d}] "
            f"{rid:30s} n={len(refs):3d}",
            flush=True,
        )

        r = bootstrap_pair(refs, preds, sem, langs)

        r["model"] = row["model"]
        r["stage"] = row["stage"]
        r["subset"] = row["subset"]
        r["cells"] = row["cells"]

        results[rid] = r

        audit_rows.append({
            "row_id": rid,
            "model": row["model"],
            "stage": row["stage"],
            "subset": row["subset"],
            "n_utterances": r["n_utterances"],

            "raw_wer": r["raw_wer"]["point"],
            "normalized_wer": r["wer"]["point"],
            "wer_change": r["wer"]["point"] - r["raw_wer"]["point"],

            "raw_cer": r["raw_cer"]["point"],
            "normalized_cer": r["cer"]["point"],
            "cer_change": r["cer"]["point"] - r["raw_cer"]["point"],

            "norm_wer_ci_lo": r["wer"]["ci_lo"],
            "norm_wer_ci_hi": r["wer"]["ci_hi"],
            "norm_cer_ci_lo": r["cer"]["ci_lo"],
            "norm_cer_ci_hi": r["cer"]["ci_hi"],

            "semscore": r["semscore"]["point"],
        })

        print(
            f"    WER raw {r['raw_wer']['point']:.2f}"
            f" -> normalized {r['wer']['point']:.2f}"
            f"  CI [{r['wer']['ci_lo']:.2f}, {r['wer']['ci_hi']:.2f}]"
        )

    # JSON
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Same general structure as original table output, but normalized WER/CER
    fieldnames = [
        "row_id", "model", "stage", "subset", "n_utterances",
        "wer_point", "wer_mean", "wer_std", "wer_ci_lo", "wer_ci_hi",
        "cer_point", "cer_mean", "cer_std", "cer_ci_lo", "cer_ci_hi",
        "sem_point", "sem_mean", "sem_std", "sem_ci_lo", "sem_ci_hi",
        "n_boot", "seed", "cells",
    ]

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for row in rows:
            rid = row["row_id"]
            r = results[rid]

            w.writerow({
                "row_id": rid,
                "model": row["model"],
                "stage": row["stage"],
                "subset": row["subset"],
                "n_utterances": r["n_utterances"],

                "wer_point": r["wer"]["point"],
                "wer_mean": r["wer"]["boot_mean"],
                "wer_std": r["wer"]["boot_std"],
                "wer_ci_lo": r["wer"]["ci_lo"],
                "wer_ci_hi": r["wer"]["ci_hi"],

                "cer_point": r["cer"]["point"],
                "cer_mean": r["cer"]["boot_mean"],
                "cer_std": r["cer"]["boot_std"],
                "cer_ci_lo": r["cer"]["ci_lo"],
                "cer_ci_hi": r["cer"]["ci_hi"],

                "sem_point": r["semscore"]["point"],
                "sem_mean": r["semscore"]["boot_mean"],
                "sem_std": r["semscore"]["boot_std"],
                "sem_ci_lo": r["semscore"]["ci_lo"],
                "sem_ci_hi": r["semscore"]["ci_hi"],

                "n_boot": r["n_boot"],
                "seed": r["seed"],
                "cells": ",".join(row["cells"]),
            })

    # Raw-vs-normalized audit
    with open(AUDIT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_rows[0].keys())
        w.writeheader()
        w.writerows(audit_rows)

    print("\nDONE")
    print(f"Normalized JSON : {OUT_JSON}")
    print(f"Normalized CSV  : {OUT_CSV}")
    print(f"Audit CSV       : {AUDIT_CSV}")


if __name__ == "__main__":
    main()
