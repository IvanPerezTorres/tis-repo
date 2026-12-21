"""Collect the tuned synaptic parameters into data/synaptic_params.csv.

Reads <results_root>/Cell_<N>/Target_<F>Hz/**/best_bioscore_metadata.json, as written by
tuning/main_surrogate_opt2.py.

    python tools/collect_synaptic_params.py /path/to/SurrogateOptimizationResults_NN_opt4
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import config  # noqa: E402

KEYS = ("n_total", "freq_exc", "freq_inh", "weight_exc", "weight_inh")


def main(root):
    rows = []
    root = Path(root)
    for path in sorted(root.rglob("best_bioscore_metadata.json")):
        cell = re.search(r"Cell_(\d+)", str(path))
        target = re.search(r"Target_(\d+(?:\.\d+)?)Hz", str(path))
        if not (cell and target):
            continue
        data = json.loads(path.read_text())
        p = data["best_parameters"]
        rows.append({"cell_id": int(cell.group(1)), "target_hz": float(target.group(1)),
                     **{k: float(p[k]) for k in KEYS}, "seed": int(data.get("simulation_seed", 123)),
                     "bio_score": data.get("best_score"),
                     "source": path.relative_to(root).as_posix()})
    df = pd.DataFrame(rows).sort_values(["cell_id", "target_hz"])
    dup = df.duplicated(["cell_id", "target_hz"], keep=False)
    if dup.any():
        print("WARNING: several parameter sets for:\n", df[dup][["cell_id", "target_hz"]].drop_duplicates())
    df = df[df.cell_id.isin(config.STUDY_CELL_IDS) & df.target_hz.isin(config.TARGET_RATES_HZ)]
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.SYNAPTIC_PARAMS_CSV, index=False, lineterminator="\n")
    print(f"{len(df)} parameter sets -> {config.SYNAPTIC_PARAMS_CSV} (expected {len(config.STUDY_CELL_IDS) * 3})")


if __name__ == "__main__":
    main(sys.argv[1])
