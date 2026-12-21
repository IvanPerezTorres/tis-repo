"""Rebuild the baseline-tuning output that Simulation_TIS_parallel.py reads, from data/synaptic_params.csv.

Writes <out>/Cell_<N>/Target_<F>Hz/best_bioscore_final_simulation/best_bioscore_metadata.json with the
tuned synaptic parameters (n_total, freq_exc, freq_inh, weight_exc, weight_inh), the synaptic seed and the
bio score, so the simulations can be run without repeating the tuning:

    python tools/build_tuning_json.py --out path/SurrogateOptimizationResults_NN_opt4

then pass the same folder to run_simulation_parallel.py with --results_root.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import config  # noqa: E402

KEYS = ("n_total", "freq_exc", "freq_inh", "weight_exc", "weight_inh")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.SYNAPTIC_PARAMS_CSV))
    ap.add_argument("--out", default="path/SurrogateOptimizationResults_NN_opt4")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    for r in df.itertuples(index=False):
        folder = Path(a.out) / f"Cell_{int(r.cell_id)}" / f"Target_{int(r.target_hz)}Hz" / "best_bioscore_final_simulation"
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"best_score": None if pd.isna(r.bio_score) else float(r.bio_score),
                "best_parameters": {k: float(getattr(r, k)) for k in KEYS},
                "simulation_seed": int(r.seed),
                "source": "rebuilt from data/synaptic_params.csv"}
        (folder / "best_bioscore_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(df)} parameter sets -> {a.out}")


if __name__ == "__main__":
    main()
