"""
Collects the thresholds written by Activation_threshold.py into one CSV (the input of
run_simulation_parallel.py).

Reads   <root>/Cell_<id>_freq_<f1>+<f2>_myeline_<True|False>/RawData/threshold_amp_orient0.txt
Writes  cell_id, myelin, freq1_Hz, freq2_Hz, amp_threshold (carrier amplitude, V/m)

    python collect_thresholds.py --root path/Activation --out thresholds_freq2_2020.csv --freq2 2020
"""
import argparse
import re
from pathlib import Path

import pandas as pd

FOLDER_RE = re.compile(r"^Cell_(\d+)_freq_([\d.]+)\+([\d.]+)_myeline_(True|False)$")
VALUE_RE = re.compile(r"Activation threshold:\s*([-+0-9.eE]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="path/Activation", help="output_dir of Activation_threshold.py")
    ap.add_argument("--out", default="thresholds_freq2_2020.csv")
    ap.add_argument("--freq2", type=float, default=None, help="keep only this second carrier frequency")
    args = ap.parse_args()

    rows, missing = [], []
    for folder in sorted(Path(args.root).iterdir()):
        m = FOLDER_RE.match(folder.name) if folder.is_dir() else None
        if not m:
            continue
        txt = folder / "RawData" / "threshold_amp_orient0.txt"
        v = VALUE_RE.search(txt.read_text()) if txt.is_file() else None
        if v is None:
            missing.append(folder.name)
            continue
        rows.append({"cell_id": int(m.group(1)), "myelin": m.group(4) == "True",
                     "freq1_Hz": float(m.group(2)), "freq2_Hz": float(m.group(3)),
                     "amp_threshold": float(v.group(1))})

    df = pd.DataFrame(rows, columns=["cell_id", "myelin", "freq1_Hz", "freq2_Hz", "amp_threshold"])
    if args.freq2 is not None:
        df = df[df.freq2_Hz == args.freq2]
    df = df.sort_values(["cell_id", "myelin"]).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} thresholds -> {args.out}")
    if missing:
        print(f"no threshold found in {len(missing)} folders: {missing}")


if __name__ == "__main__":
    main()
