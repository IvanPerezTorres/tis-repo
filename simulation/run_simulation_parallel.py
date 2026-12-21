"""
Sets the stimulation amplitude of one cell and launches Simulation_TIS_parallel.py.

  1. Read the thresholds CSV (thresholds_freq2_2020.csv, made by collect_thresholds.py) and select the
     row of --cell_id / --myelin (and --freq2 if given).
  2. Amplitude per carrier = amp_threshold x --amp_multiplier, or, with --abs_peak, the same absolute
     TIS peak field for every cell: amplitude per carrier = abs_peak / --peak_per_amp (2.0).
  3. Output goes to <output_dir>/multiplier_<m>/target_fr_<fr>/... or <output_dir>/abs_peak_<P>/target_fr_<fr>/...
     (multiplier_0.00 = unstimulated baseline).
  4. Simulation_TIS_parallel.py is launched with --min_amp = --max_amp = that amplitude and --n_amp 1.
     Arguments this wrapper does not use (e.g. --conditions TIS, --show_plots false) are forwarded unchanged.

Amplitude convention: the amplitude passed on (--min_amp/--max_amp, the Amp_<value> folder) is that of one
carrier. With two equal collinear carriers the TIS peak is 2 x that value, and the RMS-matched HFS amplitude
is sqrt(2) x that value. --abs_peak is the TIS peak.

Examples
--------
# cell 12, 0.8 x threshold, 10 Hz target rate, TIS
python run_simulation_parallel.py --cell_id 12 --myelin true --amp_multiplier 0.8 --target_fr 10 \
    --conditions TIS --thresholds_csv ../data/thresholds_freq2_2020.csv --output_dir path/Output_parallel

# same cell, HFS at an absolute TIS peak of 5 V/m (carrier 2.5 V/m)
python run_simulation_parallel.py --cell_id 12 --myelin true --abs_peak 5 --target_fr 10 \
    --conditions nonTIS --thresholds_csv ../data/thresholds_freq2_2020.csv --output_dir path/Output_parallel_abs
"""

import argparse
import json
import subprocess
import sys
import os
import pandas as pd


# Arguments not defined here are forwarded to Simulation_TIS_parallel.py.
wrapper_parser = argparse.ArgumentParser(
    description="Threshold-based amplitude wrapper for Simulation_TIS_parallel.py",
    add_help=True,
)

wrapper_parser.add_argument(
    "--thresholds_csv",
    type=str,
    default="thresholds_freq2_2020.csv",
    help="Path to the thresholds CSV (default: thresholds_freq2_2020.csv)",
)
wrapper_parser.add_argument(
    "--cell_id",
    type=int,
    required=True,
    help="Cell ID to simulate (must exist in thresholds CSV)",
)
wrapper_parser.add_argument(
    "--myelin",
    type=lambda x: x.lower() == "true",
    required=True,
    help="Myelination condition: true or false",
)
wrapper_parser.add_argument(
    "--results_root",
    type=str,
    default="path/SurrogateOptimizationResults_NN_opt4",
    help="Folder with Cell_<id>/Target_<fr>Hz/.../best_bioscore_metadata.json (forwarded)",
)
wrapper_parser.add_argument(
    "--json_name",
    type=str,
    default="best_bioscore_metadata.json",
    help="Tuning result file name (forwarded)",
)
wrapper_parser.add_argument(
    "--freq2",
    type=float,
    default=None,
    help="Keep only thresholds with this second carrier frequency (Hz)",
)
wrapper_parser.add_argument(
    "--amp_multiplier",
    type=float,
    default=1.0,
    help="Carrier amplitude as a multiple of the threshold",
)
wrapper_parser.add_argument(
    "--abs_peak",
    type=float,
    default=None,
    help="TIS peak field (V/m), same for every cell; carrier amplitude = abs_peak / peak_per_amp",
)
wrapper_parser.add_argument(
    "--peak_per_amp",
    type=float,
    default=2.0,
    help="TIS peak / carrier amplitude (2 for two equal collinear carriers)",
)
wrapper_parser.add_argument(
    "--dry_run",
    action="store_true",
    help="Print the command and exit",
)
wrapper_parser.add_argument(
    "--target_fr",
    type=float,
    required=True,
    help="Target firing rate passed to Simulation_TIS_parallel.py",
)
wrapper_parser.add_argument(
    "--output_dir",
    type=str,
    default=None,
    help="Base output folder; multiplier_<m>/target_fr_<fr>/ is appended",
)
wrapper_parser.add_argument(
    "--simulation_script",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "Simulation_TIS_parallel.py"),
    help="Path to Simulation_TIS_parallel.py",
)

wrapper_args, passthrough_args = wrapper_parser.parse_known_args()


# Thresholds
csv_path = wrapper_args.thresholds_csv
if not os.path.isfile(csv_path):
    print(f"[ERROR] Thresholds CSV not found: {csv_path}", file=sys.stderr)
    sys.exit(1)

print(f"[INFO] Loading thresholds from: {csv_path}")
df = pd.read_csv(csv_path)

required_cols = {"cell_id", "myelin", "amp_threshold"}
missing = required_cols - set(df.columns)
if missing:
    print(
        f"[ERROR] Required columns missing from CSV: {missing}\n"
        f"        Found columns: {df.columns.tolist()}",
        file=sys.stderr,
    )
    sys.exit(1)


# Row of this cell
mask = (df["cell_id"] == wrapper_args.cell_id) & (df["myelin"] == wrapper_args.myelin)
if wrapper_args.freq2 is not None:
    mask &= (df["freq2_Hz"] == wrapper_args.freq2)
matches = df[mask]

if matches.empty:
    myelin_str = "myelinated" if wrapper_args.myelin else "unmyelinated"
    available_ids = sorted(df["cell_id"].unique().tolist())
    available_conditions = sorted(df["myelin"].unique().tolist())
    available_freq2 = sorted(df["freq2_Hz"].unique().tolist())
    freq2_str = f", freq2_Hz={wrapper_args.freq2}" if wrapper_args.freq2 is not None else ""
    print(
        f"[ERROR] No entry found for cell_id={wrapper_args.cell_id}, "
        f"myelin={wrapper_args.myelin} ({myelin_str}){freq2_str}.\n"
        f"        Available cell IDs  : {available_ids}\n"
        f"        Available myelin    : {available_conditions}\n"
        f"        Available freq2_Hz  : {available_freq2}",
        file=sys.stderr,
    )
    sys.exit(1)

if len(matches) > 1:
    freq2_str = f", freq2_Hz={wrapper_args.freq2}" if wrapper_args.freq2 is not None else ""
    print(
        f"[WARNING] Multiple rows found for cell_id={wrapper_args.cell_id}, "
        f"myelin={wrapper_args.myelin}{freq2_str}. Using the first match.",
        file=sys.stderr,
    )

row = matches.iloc[0]
amp_threshold = float(row["amp_threshold"])


# Carrier amplitude
use_abs = wrapper_args.abs_peak is not None
if use_abs:
    if wrapper_args.abs_peak <= 0 or wrapper_args.peak_per_amp <= 0:
        print("[ERROR] --abs_peak and --peak_per_amp must be > 0 "
              "(the unstimulated baseline is the multiplier_0.00 run).", file=sys.stderr)
        sys.exit(1)
    if wrapper_args.amp_multiplier != 1.0:
        print("[ERROR] Give either --abs_peak or --amp_multiplier, not both.", file=sys.stderr)
        sys.exit(1)
    final_amp = wrapper_args.abs_peak / wrapper_args.peak_per_amp       # amplitude of ONE carrier
    effective_multiplier = final_amp / amp_threshold if amp_threshold > 0 else float("nan")
    multiplier_label = f"abs_peak_{wrapper_args.abs_peak:g}"
else:
    final_amp = amp_threshold * wrapper_args.amp_multiplier
    effective_multiplier = wrapper_args.amp_multiplier
    multiplier_label = f"multiplier_{wrapper_args.amp_multiplier:.2f}"

myelin_label = "myelinated" if wrapper_args.myelin else "unmyelinated"
fr_label = f"target_fr_{int(wrapper_args.target_fr)}"

print(
    f"\n{'='*60}\n"
    f"  Cell ID          : {wrapper_args.cell_id}\n"
    f"  Condition        : {myelin_label}\n"
    f"  Threshold (amp)  : {amp_threshold:.6f}\n"
    f"  Mode             : {'absolute TIS peak' if use_abs else 'multiple of threshold'}\n"
    + (f"  TIS peak field   : {wrapper_args.abs_peak:g} V/m "
       f"(peak / per-carrier amplitude = {wrapper_args.peak_per_amp:g})\n" if use_abs else "")
    + f"  Multiplier       : {effective_multiplier:.6g}  "
    f"({effective_multiplier * 100:.3f}% of threshold"
    f"{', derived' if use_abs else ''})\n"
    f"  Final amplitude  : {final_amp:.6f}  (per carrier)\n"
    f"  Target FR        : {wrapper_args.target_fr}\n"
    f"  Output subfolder : {multiplier_label}/{fr_label}/\n"
    f"{'='*60}\n"
)


# Command for Simulation_TIS_parallel.py
sim_script = wrapper_args.simulation_script
if not os.path.isfile(sim_script):
    print(f"[ERROR] Simulation script not found: {sim_script}", file=sys.stderr)
    sys.exit(1)

base_output_dir = (
    wrapper_args.output_dir
    if wrapper_args.output_dir is not None
    else "path/Output_parallel"
)

stamped_output_dir = os.path.join(base_output_dir, multiplier_label, fr_label)

print(f"[INFO] Output directory   : {stamped_output_dir}")

# a single amplitude: --min_amp = --max_amp, --n_amp 1
injected_args = [
    "--output_dir",    stamped_output_dir,
    "--target_fr",     str(int(wrapper_args.target_fr)),
    "--min_amp",       f"{final_amp}",
    "--max_amp",       f"{final_amp}",
    "--n_amp",         "1",
    "--cell_id",       str(wrapper_args.cell_id),
    "--myelin",        str(wrapper_args.myelin),
    "--results_root",  wrapper_args.results_root,
    "--json_name",     wrapper_args.json_name,
]

def _strip_flag(args, flag):
    """Remove all occurrences of `flag VALUE` from a flat arg list."""
    clean, skip = [], False
    for tok in args:
        if skip:
            skip = False
            continue
        if tok == flag:
            skip = True
        elif tok.startswith(flag + "="):
            pass  # drop key=value form
        else:
            clean.append(tok)
    return clean

clean_passthrough = passthrough_args
for flag in ("--output_dir",):
    clean_passthrough = _strip_flag(clean_passthrough, flag)

cmd = [sys.executable, sim_script] + clean_passthrough + injected_args

print(f"[INFO] Launching simulation with command:\n  {' '.join(cmd)}\n")

if wrapper_args.dry_run:
    print("[INFO] --dry_run set; not launching.")
    sys.exit(0)

# amplitude record, one file per cell
os.makedirs(stamped_output_dir, exist_ok=True)
with open(os.path.join(stamped_output_dir,
                       f"amplitude_provenance_cell{wrapper_args.cell_id}_{myelin_label}.json"), "w") as f:
    json.dump({
        "cell_id": wrapper_args.cell_id,
        "myelin": wrapper_args.myelin,
        "mode": "abs_peak" if use_abs else "multiplier",
        "field_orientation": "parallel to the main axon (model frame)",
        "forwarded_args": clean_passthrough,
        "abs_peak_V_per_m": wrapper_args.abs_peak,
        "peak_per_amp": wrapper_args.peak_per_amp if use_abs else None,
        "amp_threshold_per_carrier": amp_threshold,
        "amp_multiplier": effective_multiplier,
        "final_amp_per_carrier": final_amp,
        "target_fr": wrapper_args.target_fr,
        "thresholds_csv": os.path.abspath(csv_path),
    }, f, indent=2)


result = subprocess.run(cmd)
sys.exit(result.returncode)
