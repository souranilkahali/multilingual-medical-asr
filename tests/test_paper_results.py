"""Check the published result files against the numbers printed in the paper.

    python -m unittest discover tests
"""
import csv
import json
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import kruskal

from evaluation.wer_from_counts import bootstrap_wer

RESULTS = Path(__file__).resolve().parents[1] / "results"
SIZES = ("base", "small", "medium", "largev3")

# Table 1, normalized WER (%), in the order of SIZES.
TABLE_1 = {
    "zs_{}_en": (11.98, 8.25, 7.64, 7.03),
    "s1_{}_en": (8.59, 6.25, 4.51, 6.16),
    "s2_{}_en": (7.99, 5.38, 4.86, 5.82),
    "direct_{}_en": (8.16, 4.60, 4.77, 6.51),
    "zs_{}_de": (57.64, 46.74, 55.40, 40.21),
    "de_only_{}_de": (54.82, 54.04, 42.65, 40.99),
    "s2_{}_de": (54.72, 48.00, 44.69, 40.41),
    "direct_{}_de": (56.96, 46.84, 43.14, 40.31),
    "zs_{}_combined": (33.50, 26.39, 30.15, 22.67),
    "s2_{}_combined": (30.01, 25.47, 23.63, 22.12),
    "direct_{}_combined": (31.16, 24.51, 22.85, 22.44),
}
WAV2VEC2 = {"zs_w2v2_base960h_en": 34.11, "zs_w2v2_lv60_en": 15.45, "zs_w2v2_xlsr53_de": 74.20}

# Table 3: minimum domain F1, minimum language F1, best error-probe F1, its SD and layer.
TABLE_3 = {
    "pretrained": (0.984, 0.991, 0.694, 0.035, 3),
    "en_ft": (0.985, 0.993, 0.623, 0.084, 2),
    "ml_ft": (0.985, 0.994, 0.589, 0.066, 6),
}


def load(name):
    return json.loads((RESULTS / name).read_text())


class PaperResults(unittest.TestCase):
    def test_table_1(self):
        rows = load("table1_bootstrap_normalized_results.json")
        expected = {k.format(s): v for k, vals in TABLE_1.items() for s, v in zip(SIZES, vals)}
        for row, value in {**expected, **WAV2VEC2}.items():
            with self.subTest(row=row):
                self.assertAlmostEqual(rows[row]["wer"]["point"], value, delta=0.0051)

    def test_english_wer_from_counts(self):
        rows = load("table1_bootstrap_normalized_results.json")
        cells = load("english_error_counts.json")["cells"]
        self.assertEqual(set(cells), {k for k, r in rows.items() if r["subset"] == "EN"})
        for cell, counts in cells.items():
            with self.subTest(cell=cell):
                self.assertEqual(len(counts), 104)
                saved = [rows[cell]["wer"][k] for k in ("point", "ci_lo", "ci_hi")]
                np.testing.assert_allclose(bootstrap_wer(counts), saved, rtol=0, atol=1e-9)

    def test_medical_terms(self):
        with (RESULTS / "medical_term_error_summary_en.csv").open() as f:
            rows = {r["cell_id"]: r for r in csv.DictReader(f) if r["lexicon"] == "domain_salient"}
        recall = {"zs_small_en": 88.27, "s1_small_en": 95.06, "s2_small_en": 93.83, "direct_small_en": 95.06}
        for cell, value in recall.items():
            with self.subTest(cell=cell):
                n, correct = int(rows[cell]["reference_occurrences"]), int(rows[cell]["correct"])
                self.assertEqual(n, 162)
                self.assertAlmostEqual(100 * correct / n, value, delta=0.0051)

    def test_drift(self):
        control, drift = load("general_drift_control.json"), load("drift_bootstrap_recomputed_icassp.json")
        self.assertAlmostEqual(control["medical"]["cosine_mean"][12], 0.890, delta=0.00051)
        self.assertAlmostEqual(control["general"]["cosine_mean"][12], 0.907, delta=0.00051)
        self.assertAlmostEqual(control["medical"]["cka_mean"][11], 0.943, delta=0.00051)
        self.assertAlmostEqual(control["general"]["cka_mean"][11], 0.971, delta=0.00051)
        self.assertGreaterEqual(round(min(drift["ml_continuation"]["cosine_mean"]), 3), 0.987)
        self.assertGreaterEqual(round(min(drift["ml_continuation"]["cka_mean"]), 3), 0.986)

    def test_table_3_and_statistics(self):
        runs = load("probe_bootstrap_icassp_normalized.json")
        stats = {(r["checkpoint"], r["task"]): r for r in load("statistical_tests_icassp_normalized.json")}
        for model, (domain, language, best, sd, layer) in TABLE_3.items():
            f1 = {
                task: np.array([[x["panel_mean_f1"] for x in run] for run in runs[model][task]])
                for task in ("domain", "language", "wer")
            }
            with self.subTest(model=model):
                self.assertAlmostEqual(f1["domain"].mean(0).min(), domain, delta=0.00051)
                self.assertAlmostEqual(f1["language"].mean(0).min(), language, delta=0.00051)
                error = f1["wer"].mean(0)
                self.assertEqual(int(error.argmax()), layer)
                self.assertAlmostEqual(error.max(), best, delta=0.00051)
                self.assertAlmostEqual(f1["wer"].std(0)[layer], sd, delta=0.00051)
                for task, values in f1.items():
                    self.assertAlmostEqual(kruskal(*values.T).statistic, stats[model, task]["H"], places=6)


if __name__ == "__main__":
    unittest.main()
