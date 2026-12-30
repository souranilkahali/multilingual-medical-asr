"""Recompute the paper's English WER values and confidence intervals from error counts.

Each test utterance is stored as (word errors, reference words), so neither audio nor
transcripts are needed. The bootstrap matches evaluate_table1_bootstrap_normalized.py:
utterances are resampled 1,000 times with seed 42 and the 95% interval is the
2.5th to 97.5th percentile.

    python -m evaluation.wer_from_counts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def bootstrap_wer(counts, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Return corpus-level WER (%) and the bounds of its bootstrap interval."""
    x = np.asarray(counts, dtype=float)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), size=len(x))
        samples.append(100.0 * x[idx, 0].sum() / x[idx, 1].sum())
    low, high = np.percentile(samples, [2.5, 97.5])
    return 100.0 * x[:, 0].sum() / x[:, 1].sum(), float(low), float(high)


def main() -> None:
    cells = json.loads((RESULTS / "english_error_counts.json").read_text())["cells"]
    published = json.loads((RESULTS / "table1_bootstrap_normalized_results.json").read_text())
    print(f"{'model':<20}{'training':<25}{'WER %':>7}  {'95% CI':<16}matches")
    mismatches = 0
    for cell, counts in cells.items():
        row = published[cell]
        ours = bootstrap_wer(counts, row["n_boot"], row["seed"])
        saved = [row["wer"][k] for k in ("point", "ci_lo", "ci_hi")]
        ok = np.allclose(ours, saved, rtol=0, atol=1e-9)
        mismatches += not ok
        interval = f"[{ours[1]:.2f}, {ours[2]:.2f}]"
        print(f"{row['model']:<20}{row['stage']:<25}{ours[0]:7.2f}  {interval:<16}{'yes' if ok else 'NO'}")
    if mismatches:
        raise SystemExit(f"{mismatches} rows differ from the published results")
    print(f"All {len(cells)} English rows match the published results.")


if __name__ == "__main__":
    main()
