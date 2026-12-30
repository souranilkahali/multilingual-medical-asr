#!/usr/bin/env python
# coding: utf-8
"""
Medical terminology / keyword error analysis from cached Table-I JSONL predictions.

No model decoding is performed. The script reads:
  $ASR_BASE_DIR/predictions/table1_predictions/<cell_id>.jsonl

Primary automatic English lexicon:
  domain-salient content words mined from medical-English training text versus the
  size-matched LibriSpeech general-control training text produced by
  prepare_general_ft_dataset.py.

Secondary analyses:
  - rare-content words (bottom tertile by medical-training frequency)
  - common-content words (top tertile; sanity comparator)
  - curated seed lexicon (optional file, with a small built-in English seed; supply German terms yourself)

For each checkpoint/cell and lexicon, word-level dynamic-programming alignment yields:
  reference occurrences, correct recognitions, substitutions, deletions,
  term recall, substitution rate, deletion rate, and utterance-bootstrap 95% CI.

Default Whisper-Small cells:
  EN: zs_small_en, s1_small_en, s2_small_en, direct_small_en
  DE: zs_small_de, s1_small_de_a2, de_only_small_de, s2_small_de, direct_small_de

Env vars:
  ASR_BASE_DIR
  MEDTERM_PRED_DIR
  MEDTERM_CELLS                    comma-separated override
  MEDTERM_LEXICON_FILE             optional one term per line
  MEDTERM_DOMAIN_TOP_K             default 100
  MEDTERM_DOMAIN_MIN_MED_COUNT     default 2
  MEDTERM_BOOT_N                   default 1000
  MEDTERM_BOOT_SEED                default 42
  MEDTERM_GENERAL_TRAIN_DIR        default processed_general_train_dataset
  MEDTERM_EN_TRAIN_CSV             default redistributed_train_df.csv
  MEDTERM_DE_TRAIN_CSV             default german_train_df.csv

Outputs:
  results/medical_term_error_summary.csv
  results/medical_term_error_per_term.csv
  results/medical_term_lexicons.json
  results/medical_term_error_summary.md
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

# Data and outputs default to <repo>/workspace, which Git ignores (override with ASR_BASE_DIR).
_WORKSPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _WORKSPACE))
PRED_DIR = os.environ.get(
    "MEDTERM_PRED_DIR", os.path.join(BASE, "predictions", "table1_predictions")
)
RESULTS_DIR = os.environ.get("MEDTERM_RESULTS_DIR", os.path.join(BASE, "results"))
GENERAL_TRAIN_DIR = os.environ.get(
    "MEDTERM_GENERAL_TRAIN_DIR", os.path.join(BASE, "processed_general_train_dataset")
)
EN_TRAIN_CSV = os.environ.get("MEDTERM_EN_TRAIN_CSV", os.path.join(BASE, "redistributed_train_df.csv"))
DE_TRAIN_CSV = os.environ.get("MEDTERM_DE_TRAIN_CSV", os.path.join(BASE, "german_train_df.csv"))
LEXICON_FILE = os.environ.get("MEDTERM_LEXICON_FILE", "").strip()
DOMAIN_TOP_K = int(os.environ.get("MEDTERM_DOMAIN_TOP_K", "100"))
DOMAIN_MIN_MED_COUNT = int(os.environ.get("MEDTERM_DOMAIN_MIN_MED_COUNT", "2"))
BOOT_N = int(os.environ.get("MEDTERM_BOOT_N", "1000"))
BOOT_SEED = int(os.environ.get("MEDTERM_BOOT_SEED", "42"))

DEFAULT_CELLS = [
    "zs_small_en", "s1_small_en", "s2_small_en", "direct_small_en",
    "zs_small_de", "s1_small_de_a2", "de_only_small_de", "s2_small_de", "direct_small_de",
]
CELLS = [x.strip() for x in os.environ.get("MEDTERM_CELLS", ",".join(DEFAULT_CELLS)).split(",") if x.strip()]

SUMMARY_CSV = os.path.join(RESULTS_DIR, "medical_term_error_summary.csv")
PER_TERM_CSV = os.path.join(RESULTS_DIR, "medical_term_error_per_term.csv")
LEXICONS_JSON = os.path.join(RESULTS_DIR, "medical_term_lexicons.json")
SUMMARY_MD = os.path.join(RESULTS_DIR, "medical_term_error_summary.md")

# Compact built-in stopword lists are only for automatic content-word mining.
# They do not affect user-supplied curated terms.
STOP_EN = {
    "a","an","and","are","as","at","be","been","being","but","by","can","could","did","do","does","for",
    "from","had","has","have","he","her","hers","him","his","how","i","if","in","into","is","it","its",
    "may","me","more","my","no","not","of","on","or","our","she","should","so","than","that","the","their",
    "them","then","there","these","they","this","to","too","was","we","were","what","when","where","which",
    "who","will","with","would","you","your"
}
STOP_DE = {
    "aber","als","am","an","auch","auf","aus","bei","bin","bis","bist","da","das","dass","dein","der","die",
    "dies","diese","ein","eine","einer","eines","er","es","für","hat","haben","ich","im","in","ist","mit","nicht",
    "oder","sein","sind","sie","so","und","vom","von","war","waren","was","wenn","wie","wir","wird","zu","zum","zur"
}

BUILTIN_CURATED = {
    "english": ["bloating", "concussion"],
    "german": [],
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = text.replace("’", "'")
    # Canonicalize intra-word punctuation before stripping the rest. This makes
    # hyphenated and unhyphenated spellings comparable.
    text = text.replace("-", "").replace("'", "")
    # Keep Unicode letters/digits; turn remaining punctuation into spaces.
    text = re.sub(r"[^\wäöüßéèêáàâíìîóòôúùûç]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return [t for t in normalize_text(text).split() if t]


def is_content_token(tok: str, lang: str) -> bool:
    if len(tok) < 4 or not any(ch.isalpha() for ch in tok):
        return False
    stop = STOP_DE if lang == "german" else STOP_EN
    return tok not in stop


def text_counter(texts, lang: str) -> Counter:
    c = Counter()
    for text in texts:
        c.update(t for t in tokens(text) if is_content_token(t, lang))
    return c


def load_jsonl(cell_id: str) -> list[dict]:
    path = os.path.join(PRED_DIR, f"{cell_id}.jsonl")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def infer_lang(rows: list[dict]) -> str:
    vals = {str(r.get("ref_lang", "")).lower() for r in rows if r.get("ref_lang")}
    if vals & {"german", "de"}:
        return "german"
    return "english"


def load_train_counter(csv_path: str, lang: str) -> Counter:
    if not os.path.isfile(csv_path):
        return Counter()
    df = pd.read_csv(csv_path)
    col = "phrase" if "phrase" in df.columns else "text" if "text" in df.columns else None
    if col is None:
        return Counter()
    return text_counter(df[col].astype(str).tolist(), lang)


def load_general_counter() -> Counter:
    if not os.path.isdir(GENERAL_TRAIN_DIR):
        return Counter()
    ds = load_from_disk(GENERAL_TRAIN_DIR)
    if "text" not in ds.column_names:
        return Counter()
    return text_counter(ds["text"], "english")


def mine_domain_salient(med: Counter, general: Counter, top_k: int, min_med: int) -> list[dict]:
    """Smoothed log relative-frequency ratio, ranked high = more medical-domain salient."""
    vocab = set(med) | set(general)
    v = max(1, len(vocab))
    alpha = 0.5
    med_total = sum(med.values())
    gen_total = sum(general.values())
    scored = []
    for term, mc in med.items():
        if mc < min_med or not is_content_token(term, "english"):
            continue
        gc = general.get(term, 0)
        p_med = (mc + alpha) / (med_total + alpha * v)
        p_gen = (gc + alpha) / (gen_total + alpha * v)
        score = math.log(p_med) - math.log(p_gen)
        scored.append({
            "term": term,
            "medical_train_count": int(mc),
            "general_train_count": int(gc),
            "log_frequency_ratio": float(score),
        })
    scored.sort(key=lambda x: (x["log_frequency_ratio"], x["medical_train_count"]), reverse=True)
    return scored[:top_k]


def load_curated() -> dict[str, set[str]]:
    out = {lang: set(vals) for lang, vals in BUILTIN_CURATED.items()}
    if not LEXICON_FILE:
        return {k: {tokens(x)[0] for x in vals if tokens(x)} for k, vals in out.items()}
    if not os.path.isfile(LEXICON_FILE):
        raise FileNotFoundError(f"MEDTERM_LEXICON_FILE not found: {LEXICON_FILE}")
    with open(LEXICON_FILE, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            # Optional prefix: en<TAB>term or de<TAB>term. Without prefix, add to both.
            parts = raw.split("\t", 1)
            if len(parts) == 2 and parts[0].lower() in {"en", "english", "de", "german"}:
                lang = "german" if parts[0].lower() in {"de", "german"} else "english"
                for t in tokens(parts[1]):
                    out[lang].add(t)
            else:
                for t in tokens(raw):
                    out["english"].add(t)
                    out["german"].add(t)
    return {k: {tokens(x)[0] if " " not in x and tokens(x) else x for x in vals if tokens(x)} for k, vals in out.items()}


def align_ref_tokens(ref: list[str], hyp: list[str]) -> list[tuple[str, str, str | None]]:
    """Levenshtein alignment. Returns one record per consumed reference token."""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n + 1):
        dp[i, 0] = i
    for j in range(m + 1):
        dp[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,      # deletion
                dp[i, j - 1] + 1,      # insertion
                dp[i - 1, j - 1] + sub # correct/substitution
            )
    i, j = n, m
    rev = []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i, j] == dp[i - 1, j - 1] + sub:
                rev.append(("correct" if sub == 0 else "substitution", ref[i - 1], hyp[j - 1]))
                i -= 1; j -= 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            rev.append(("deletion", ref[i - 1], None))
            i -= 1
            continue
        # insertion consumes no reference token and is not a terminology recall error.
        j -= 1
    rev.reverse()
    return rev


def make_rare_common_lexicons(ref_rows: list[dict], train_counts: Counter, lang: str):
    ref_types = sorted({
        t for r in ref_rows for t in tokens(r["ref"]) if is_content_token(t, lang)
    })
    ranked = sorted(ref_types, key=lambda t: (train_counts.get(t, 0), t))
    if not ranked:
        return set(), set()
    third = max(1, len(ranked) // 3)
    rare = set(ranked[:third])
    common = set(ranked[-third:])
    return rare, common


def per_utterance_counts(rows: list[dict], lexicon: set[str]):
    utterance_stats = []
    term_stats = defaultdict(lambda: Counter(ref=0, correct=0, substitution=0, deletion=0))
    for row in rows:
        ref_toks = tokens(row.get("ref", ""))
        hyp_toks = tokens(row.get("pred", ""))
        aligned = align_ref_tokens(ref_toks, hyp_toks)
        u = Counter(ref=0, correct=0, substitution=0, deletion=0)
        for op, ref_tok, _hyp_tok in aligned:
            if ref_tok not in lexicon:
                continue
            u["ref"] += 1
            u[op] += 1
            term_stats[ref_tok]["ref"] += 1
            term_stats[ref_tok][op] += 1
        utterance_stats.append(u)
    return utterance_stats, term_stats


def aggregate_counts(stats) -> Counter:
    total = Counter(ref=0, correct=0, substitution=0, deletion=0)
    for s in stats:
        total.update(s)
    return total


def rates(total: Counter) -> dict:
    n = total["ref"]
    if n == 0:
        return {"recall_pct": float("nan"), "substitution_pct": float("nan"), "deletion_pct": float("nan")}
    return {
        "recall_pct": 100.0 * total["correct"] / n,
        "substitution_pct": 100.0 * total["substitution"] / n,
        "deletion_pct": 100.0 * total["deletion"] / n,
    }


def bootstrap_recall(utterance_stats, n_boot: int, seed: int):
    n = len(utterance_stats)
    point = rates(aggregate_counts(utterance_stats))["recall_pct"]
    if n == 0 or not np.isfinite(point):
        return point, float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        total = aggregate_counts([utterance_stats[i] for i in idx])
        val = rates(total)["recall_pct"]
        if np.isfinite(val):
            vals.append(val)
    if not vals:
        return point, float("nan"), float("nan"), float("nan")
    a = np.asarray(vals, dtype=float)
    return point, float(a.std(ddof=1)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    available = []
    cell_rows = {}
    for cid in CELLS:
        path = os.path.join(PRED_DIR, f"{cid}.jsonl")
        if not os.path.isfile(path):
            print(f"[skip] missing cached predictions: {path}")
            continue
        rows = load_jsonl(cid)
        if rows:
            cell_rows[cid] = rows
            available.append(cid)
    if not available:
        raise FileNotFoundError(f"No requested cached prediction JSONLs found under {PRED_DIR}")

    # Reference rows for lexicon construction only. No prediction text is used for selection.
    refs_by_lang = {}
    for cid in available:
        lang = infer_lang(cell_rows[cid])
        refs_by_lang.setdefault(lang, cell_rows[cid])

    en_train = load_train_counter(EN_TRAIN_CSV, "english")
    de_train = load_train_counter(DE_TRAIN_CSV, "german")
    general_train = load_general_counter()
    curated = load_curated()

    lexicons: dict[str, dict[str, set[str]]] = {"english": {}, "german": {}}
    domain_meta = []
    if en_train and general_train:
        domain_meta = mine_domain_salient(en_train, general_train, DOMAIN_TOP_K, DOMAIN_MIN_MED_COUNT)
        lexicons["english"]["domain_salient"] = {x["term"] for x in domain_meta}
    else:
        print("[warn] domain-salient lexicon unavailable: medical EN or general-control train text missing.")

    for lang, ref_rows in refs_by_lang.items():
        train_counts = de_train if lang == "german" else en_train
        rare, common = make_rare_common_lexicons(ref_rows, train_counts, lang)
        lexicons[lang]["rare_content"] = rare
        lexicons[lang]["common_content"] = common
        lexicons[lang]["curated"] = curated.get(lang, set())

    # Persist lexicons and mining metadata before scoring.
    serializable_lex = {
        lang: {name: sorted(vals) for name, vals in groups.items()}
        for lang, groups in lexicons.items()
    }
    with open(LEXICONS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "lexicons": serializable_lex,
            "domain_salient_ranking": domain_meta,
            "domain_top_k": DOMAIN_TOP_K,
            "domain_min_medical_train_count": DOMAIN_MIN_MED_COUNT,
            "general_train_dir": GENERAL_TRAIN_DIR,
            "curated_lexicon_file": LEXICON_FILE or None,
        }, f, indent=2, ensure_ascii=False)

    summary_rows = []
    per_term_rows = []

    for cid in available:
        rows = cell_rows[cid]
        lang = infer_lang(rows)
        for lex_name, lexicon in lexicons.get(lang, {}).items():
            if not lexicon:
                continue
            utt_stats, term_stats = per_utterance_counts(rows, lexicon)
            total = aggregate_counts(utt_stats)
            rs = rates(total)
            point, boot_std, ci_lo, ci_hi = bootstrap_recall(utt_stats, BOOT_N, BOOT_SEED)
            eval_terms = sum(1 for t, c in term_stats.items() if c["ref"] > 0)
            summary_rows.append({
                "cell_id": cid,
                "language": lang,
                "lexicon": lex_name,
                "lexicon_size": len(lexicon),
                "evaluated_term_types": eval_terms,
                "reference_occurrences": total["ref"],
                "correct": total["correct"],
                "substitutions": total["substitution"],
                "deletions": total["deletion"],
                "term_recall_pct": point,
                "substitution_pct": rs["substitution_pct"],
                "deletion_pct": rs["deletion_pct"],
                "bootstrap_std": boot_std,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "n_boot": BOOT_N,
            })
            train_counts = de_train if lang == "german" else en_train
            gen_counts = general_train if lang == "english" else Counter()
            for term in sorted(lexicon):
                c = term_stats.get(term, Counter())
                nref = int(c.get("ref", 0))
                per_term_rows.append({
                    "cell_id": cid,
                    "language": lang,
                    "lexicon": lex_name,
                    "term": term,
                    "medical_train_count": int(train_counts.get(term, 0)),
                    "general_train_count": int(gen_counts.get(term, 0)) if lang == "english" else "",
                    "reference_occurrences": nref,
                    "correct": int(c.get("correct", 0)),
                    "substitutions": int(c.get("substitution", 0)),
                    "deletions": int(c.get("deletion", 0)),
                    "term_recall_pct": (100.0 * c.get("correct", 0) / nref) if nref else float("nan"),
                })

    # Add change in recall relative to zero-shot Whisper-Small for quick paper reporting.
    baseline = {}
    for r in summary_rows:
        if r["cell_id"] in {"zs_small_en", "zs_small_de"}:
            baseline[(r["language"], r["lexicon"])] = r["term_recall_pct"]
    for r in summary_rows:
        b = baseline.get((r["language"], r["lexicon"]), float("nan"))
        r["delta_recall_vs_zero_shot_pp"] = (
            r["term_recall_pct"] - b
            if np.isfinite(r["term_recall_pct"]) and np.isfinite(b)
            else float("nan")
        )

    summary_fields = [
        "cell_id", "language", "lexicon", "lexicon_size", "evaluated_term_types",
        "reference_occurrences", "correct", "substitutions", "deletions",
        "term_recall_pct", "substitution_pct", "deletion_pct",
        "bootstrap_std", "ci95_lo", "ci95_hi", "n_boot", "delta_recall_vs_zero_shot_pp",
    ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader(); w.writerows(summary_rows)

    per_term_fields = [
        "cell_id", "language", "lexicon", "term", "medical_train_count", "general_train_count",
        "reference_occurrences", "correct", "substitutions", "deletions", "term_recall_pct",
    ]
    with open(PER_TERM_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_term_fields)
        w.writeheader(); w.writerows(per_term_rows)

    # Compact human-readable summary for immediate inspection.
    lines = [
        "# Medical-term error analysis\n\n",
        f"- Prediction cache: `{PRED_DIR}`\n",
        f"- Bootstrap: {BOOT_N} utterance resamples, seed {BOOT_SEED}\n",
        "- `domain_salient` is mined from medical-English train vs size-matched LibriSpeech train.\n",
        "- `rare_content` / `common_content` are automatic frequency proxies, not clinical lexicons.\n",
        "- Positive `delta_recall_vs_zero_shot_pp` means better term recall than zero-shot Whisper-Small.\n\n",
        "| cell | lang | lexicon | ref occ. | recall % | 95% CI | subst % | del % | Δ vs ZS pp |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in summary_rows:
        def fmt(x):
            return "NA" if not np.isfinite(float(x)) else f"{float(x):.2f}"
        lines.append(
            f"| {r['cell_id']} | {r['language']} | {r['lexicon']} | {r['reference_occurrences']} | "
            f"{fmt(r['term_recall_pct'])} | [{fmt(r['ci95_lo'])}, {fmt(r['ci95_hi'])}] | "
            f"{fmt(r['substitution_pct'])} | {fmt(r['deletion_pct'])} | "
            f"{fmt(r['delta_recall_vs_zero_shot_pp'])} |\n"
        )
    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {PER_TERM_CSV}")
    print(f"Wrote {LEXICONS_JSON}")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
