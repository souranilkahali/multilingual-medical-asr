"""Draw the paper's Fig. 1 (layer-wise probes) from the published results.

    python -m layer_analysis.build_fig1_probes
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from layer_analysis.probe_panel import aggregate_probe_bootstrap, plot_probe_lines

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("ASR_LAYER_RESULTS_DIR", ROOT / "results")).resolve()
FIG_DIR = Path(os.environ.get("ASR_FIG_DIR", ROOT / "workspace" / "figures")).resolve()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = json.loads((RESULTS_DIR / "probe_bootstrap_icassp_normalized.json").read_text())
    plot_probe_lines(
        bootstrap_agg=aggregate_probe_bootstrap(runs),
        out_path=str(FIG_DIR / "fig1_probes.pdf"),
    )


if __name__ == "__main__":
    main()
