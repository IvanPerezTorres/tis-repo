"""
One cell, one target firing rate, one amplitude: TIS (2000 + 2020 Hz, two collinear carriers of amplitude A)
and/or HFS (2000 Hz, amplitude A*sqrt(2), RMS-matched), with the background synapses found by the baseline
tuning (best_bioscore_metadata.json). Normally launched by run_simulation_parallel.py.

* Field orientation: the field vector is the main-axon direction expressed in the rotated frame that
  _set_xtra_param() uses, so the applied field is parallel to the main axon. The applied angle is measured
  and saved for every run.
* One condition per process (--conditions TIS or --conditions nonTIS): a second simulation in the same
  Python process can receive a different random synaptic input than the first, so every condition, and the
  unstimulated baseline (TIS at amplitude 0), runs in its own process.
* np.random is re-seeded with the synaptic seed just before the synapses are created.
* A provenance JSON (field vector, angle to the axon, seed, conditions) is written for every run.
"""
import os
import argparse
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
import time
import glob
import re

# NEURON setup
assert('neuron' not in sys.modules)
from neuron import h

from Neuron_model_metrics_complete_axon import NeuronSim_myelin
from elec_field import UniformField
from pulse_train import PulseTrain_TI, PulseTrain_Sinusoid

# Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument("--output_dir", type=str,
                    default="path/Output_parallel")

parser.add_argument("--cell_id", type=int, required=True)
parser.add_argument("--target_fr", type=str, required=True)

parser.add_argument(
    "--results_root",
    type=str,
    default="path/SurrogateOptimizationResults_NN_opt4",
    help="Root folder containing Cell_<id>/Target_<fr>Hz/.../best_bioscore_metadata.json"
)
parser.add_argument(
    "--json_name",
    type=str,
    default="best_bioscore_metadata.json",
    help="Tuning result file name"
)

# Simulation amplitude sweep
parser.add_argument("--min_amp", type=float, default=0)
parser.add_argument("--max_amp", type=float, default=0)
parser.add_argument("--n_amp", type=int, default=1)

# Synapse counts and baseline drive
parser.add_argument("--n_exc", type=int, default=0)
parser.add_argument("--n_inh", type=int, default=0)
parser.add_argument("--freq_exc", type=float, default=0)
parser.add_argument("--freq_inh", type=float, default=0)

# Model/environment
parser.add_argument("--myelin", type=lambda x: x.lower() == 'true', default=True)
parser.add_argument("--show_plots", type=lambda x: x.lower() == 'true', default=True)
parser.add_argument("--total_time", type=float, default=60000.0)
parser.add_argument("--sampling_rate", type=float, default=100_000)
parser.add_argument("--temp", type=float, default=34.0)
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--conditions", type=str, default="TIS,nonTIS",
                    help="TIS, nonTIS or both (one per process is recommended); "
                         "the baseline is TIS at amplitude 0")



args = parser.parse_args()

CONDITIONS = [c.strip() for c in args.conditions.split(",") if c.strip()]
if not CONDITIONS or any(c not in ("TIS", "nonTIS") for c in CONDITIONS):
    sys.exit(f"[ERROR] --conditions must be a subset of TIS,nonTIS; got {args.conditions!r}")
if len(CONDITIONS) > 1:
    print("[WARNING] more than one condition in this process: the second simulation may receive a "
          "different random synaptic input than the first. Run one condition per process.", file=sys.stderr)

# Helper Functions
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_metrics_csv(rows, filename):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    ensure_dir(Path(filename).parent)
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def plot_wave_full_and_zoom(time_ms, wave, title, out_full, out_zoom,
                            zoom_window_ms=10.0, lw=1.0):
    plt.figure(figsize=(9, 3))
    plt.plot(time_ms, wave, lw=lw)
    plt.title(title)
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(out_full)
    plt.close()

    total_ms = max(1e-12, time_ms[-1] - time_ms[0])
    n = len(time_ms)
    zoom_n = int(max(2, round(zoom_window_ms / total_ms * n)))

    plt.figure(figsize=(9, 3))
    plt.plot(time_ms[:zoom_n], wave[:zoom_n], lw=lw)
    plt.title(title + f"  (0–{zoom_window_ms:g} ms)")
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(out_zoom)
    plt.close()

def plot_soma_and_dends_separately(
    t_ms,
    soma_v,
    dend_far_v=None,
    dend_mid_v=None,
    out_dir=".",
    base_name="trace",
    show=False,
    zoom_window_ms=10.0,
    lw=0.9
):
    ensure_dir(out_dir)

    def _plot_one(y, label, fname_prefix):
        if y is None:
            return

        plt.figure(figsize=(10, 3))
        plt.plot(t_ms, y, lw=lw)
        plt.title(f"{label} – Full")
        plt.xlabel("Time (ms)"); plt.ylabel("Voltage (mV)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{fname_prefix}_full.png"))
        if show:
            plt.show()
        plt.close()

        total_ms = max(1e-12, t_ms[-1] - t_ms[0])
        n = len(t_ms)
        zoom_n = int(max(2, round(zoom_window_ms / total_ms * n)))

        plt.figure(figsize=(10, 3))
        plt.plot(t_ms[:zoom_n], y[:zoom_n], lw=lw)
        plt.title(f"{label} – 0–{zoom_window_ms:g} ms")
        plt.xlabel("Time (ms)"); plt.ylabel("Voltage (mV)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{fname_prefix}_zoom.png"))
        if show:
            plt.show()
        plt.close()

    _plot_one(soma_v,      "Soma",          f"{base_name}_soma")
    _plot_one(dend_far_v,  "Dendrite (far)", f"{base_name}_dend_far")
    _plot_one(dend_mid_v,  "Dendrite (mid)", f"{base_name}_dend_mid")

def save_stimulus_csv(time_ms, amp_array, out_csv_path, meta=None):
    """CSV with columns time_ms, amplitude; `meta` is written as '# key' rows above the header."""
    ensure_dir(Path(out_csv_path).parent)
    with open(out_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        if meta:
            for k, v in meta.items():
                w.writerow([f"# {k}", v])
        w.writerow(["time_ms", "amplitude"])
        for t, a in zip(time_ms, amp_array):
            w.writerow([f"{t:.6f}", f"{a:.9g}"])

def normalize_target_label(target_fr: str) -> str:
    """'10' or '10Hz' -> '10Hz'."""
    target_fr = str(target_fr).strip()
    if target_fr.lower().endswith("hz"):
        return target_fr
    return f"{target_fr}Hz"

def find_syn_json(results_root: str, cell_id: int, target_fr: str, json_name: str) -> str:
    """Find results_root/Cell_<cell_id>/Target_<target_fr>Hz/.../<json_name>."""
    results_root = Path(results_root).expanduser().resolve()
    target_label = normalize_target_label(target_fr)

    cell_dir = results_root / f"Cell_{cell_id}"
    if not cell_dir.exists():
        raise FileNotFoundError(f"Cell folder not found: {cell_dir}")

    preferred_target_dir = cell_dir / f"Target_{target_label}"
    matches = []

    # exact target folder first, then case-insensitive, then any path containing it
    if preferred_target_dir.exists():
        matches = list(preferred_target_dir.rglob(json_name))

    if not matches:
        for p in cell_dir.iterdir():
            if p.is_dir() and p.name.startswith("Target_"):
                if p.name[len("Target_"):].lower() == target_label.lower():
                    matches.extend(list(p.rglob(json_name)))

    if not matches:
        for p in cell_dir.rglob(json_name):
            if f"target_{target_label}".lower() in [part.lower() for part in p.parts]:
                matches.append(p)

    matches = sorted(set(m.resolve() for m in matches))

    if not matches:
        raise FileNotFoundError(
            f"No '{json_name}' found under '{cell_dir}' for target '{target_label}'.\n"
            f"Expected something like:\n"
            f"  {cell_dir}/Target_{target_label}/.../{json_name}"
        )

    if len(matches) > 1:
        matches = sorted(matches, key=lambda x: (len(x.parts), str(x)))
        print("[WARNING] Multiple matching JSON files found. Using the shortest path:")
        for m in matches:
            print(f"  - {m}")

    return str(matches[0])


def load_synaptic_params_from_json(json_path: str):
    """
    Synaptic parameters from best_bioscore_metadata.json:
      {
        "best_parameters": {
          "n_total":     <float>,
          "freq_exc":    <float>,
          "freq_inh":    <float>,
          "weight_exc":  <float>,
          "weight_inh":  <float>
        },
        "simulation_seed": <int>   # optional, default 123
      }
    n_exc / n_inh = 80/20 split of n_total.
    """
    import json

    json_path = Path(json_path).expanduser().resolve()
    if not json_path.is_file():
        raise FileNotFoundError(f"Synaptic JSON not found: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    if "best_parameters" not in data:
        raise KeyError(
            f"'best_parameters' key missing from JSON: {json_path}\n"
            f"  Found keys: {list(data.keys())}"
        )

    bp = data["best_parameters"]
    required = {"n_total", "freq_exc", "freq_inh", "weight_exc", "weight_inh"}
    missing = required - set(bp.keys())
    if missing:
        raise KeyError(
            f"Missing keys in 'best_parameters': {missing}\n"
            f"  Found keys: {list(bp.keys())}"
        )

    n_total    = int(round(float(bp["n_total"])))
    freq_exc   = float(bp["freq_exc"])
    freq_inh   = float(bp["freq_inh"])
    weight_exc = float(bp["weight_exc"])
    weight_inh = float(bp["weight_inh"])
    seed       = int(data.get("simulation_seed", 123))

    n_exc = int(round(0.8 * n_total))
    n_inh = n_total - n_exc

    syn_params = {
        "n_total":    n_total,
        "n_exc":      n_exc,
        "n_inh":      n_inh,
        "freq_exc":   freq_exc,
        "freq_inh":   freq_inh,
        "weight_exc": weight_exc,
        "weight_inh": weight_inh,
        "seed":       seed,
    }

    return syn_params, data

# Field orientation (parallel to the main axon)
# _set_xtra_param() rotates every segment before the field is evaluated, so the
# field vector is given in that rotated frame.

def axon_dir_in_model_frame(v):
    """Main-axon direction after the rotation that _set_xtra_param() applies
    (same formulas as in Neuron_model_metrics_complete_axon.py, angle=[0,0])."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    theta, phi = np.arccos(v[2]), np.arctan2(v[1], v[0])
    x = v[0] * np.cos(-phi) - v[1] * np.sin(-phi)
    y = v[0] * np.sin(-phi) + v[1] * np.cos(-phi)
    z = v[2]
    a = -(np.pi - theta)
    out = np.array([z * np.sin(a) + x * np.cos(a), y, z * np.cos(a) - x * np.sin(a)])
    return out / np.linalg.norm(out)

def applied_field_angle_deg(axon_dir_original):
    """Angle (0-90 deg) between the applied field and the main axon, from a fit
    es = E.x + c over all xtra segments (original coordinates xtra.x/y/z)."""
    xyz, es = [], []
    for sec in h.allsec():
        if h.ismembrane('xtra', sec=sec):
            for seg in sec:
                xyz.append([seg.xtra.x, seg.xtra.y, seg.xtra.z])
                es.append(seg.xtra.es)
    A = np.c_[np.array(xyz) * 1e-3, np.ones(len(es))]          # um -> mm
    E = np.linalg.lstsq(A, np.array(es), rcond=None)[0][:3]     # V/m per unit amplitude
    cos_ang = abs(E @ axon_dir_original) / (np.linalg.norm(E) * np.linalg.norm(axon_dir_original))
    return float(np.degrees(np.arccos(np.clip(cos_ang, 0.0, 1.0)))), float(np.linalg.norm(E))

# Output folders
BASE_SAVE_DIR = args.output_dir
ensure_dir(BASE_SAVE_DIR)

CELL_DIR = os.path.join(BASE_SAVE_DIR, f"Cell_{args.cell_id}")
ensure_dir(CELL_DIR)

# Synaptic parameters
TARGET_LABEL = args.target_fr

try:
    syn_json_path = find_syn_json(
        results_root=args.results_root,
        cell_id=args.cell_id,
        target_fr=args.target_fr,
        json_name=args.json_name,
    )

    print(f"[INFO] Using synaptic JSON: {syn_json_path}")

    syn_params, json_data = load_synaptic_params_from_json(syn_json_path)

    syn_n_total    = syn_params["n_total"]
    syn_n_exc      = syn_params["n_exc"]
    syn_n_inh      = syn_params["n_inh"]
    syn_freq_exc   = syn_params["freq_exc"]
    syn_freq_inh   = syn_params["freq_inh"]
    syn_weight_exc = syn_params["weight_exc"]
    syn_weight_inh = syn_params["weight_inh"]

    best_params_dir = str(Path(syn_json_path).resolve().parent)

    print(
        f"[INFO] Synaptic parameters loaded:\n"
        f"         n_total    = {syn_n_total}  (exc={syn_n_exc}, inh={syn_n_inh})\n"
        f"         freq_exc   = {syn_freq_exc}\n"
        f"         freq_inh   = {syn_freq_inh}\n"
        f"         weight_exc = {syn_weight_exc}\n"
        f"         weight_inh = {syn_weight_inh}\n"
        f"         seed       = {syn_params['seed']}"
    )

except Exception as e:
    print(f"[ERROR] Could not load synaptic parameters from JSON: {e}", file=sys.stderr)
    sys.exit(1)

INTENSITY_FOLDERS = [TARGET_LABEL]
weight_cache = {TARGET_LABEL: [(syn_weight_exc, syn_weight_inh)]}

# Simulation amplitudes
sim_amps = np.linspace(args.min_amp, args.max_amp, args.n_amp)

# Simulation parameters
SEED = syn_params["seed"]
np.random.seed(SEED)
human_or_mice = 1
temp = args.temp
dt = args.dt
total_time = args.total_time
sampling_rate = args.sampling_rate
SHOW_PLOTS = args.show_plots
freq1, freq2 = 2000, 2020

# Main Loop
for amp in sim_amps:
    AMP_DIR = os.path.join(CELL_DIR, f"Amp_{amp:.2f}")
    ensure_dir(AMP_DIR)

    for intensity in (TARGET_LABEL,):

        GROUP_DIR = os.path.join(AMP_DIR, intensity)
        ensure_dir(GROUP_DIR)

        weight_pairs = weight_cache.get(intensity, [])
        if not weight_pairs:
            print(f"No weights found for {intensity}")
            continue

        for weight_exc, weight_inh in weight_pairs:

            SIM_PATH = os.path.join(
                GROUP_DIR,
                f"exc_{weight_exc:.4f}_inh_{weight_inh:.4f}_from_best_params"
            )
            ensure_dir(SIM_PATH)

            PAIR_CSV_DIR = os.path.join(SIM_PATH, "CSV")
            ensure_dir(PAIR_CSV_DIR)

            print(f"\n--- Running simulations: Amp={amp:.1f}, {intensity}, exc={weight_exc}, inh={weight_inh} ---")

            # temporary neuron to get the main-axon direction
            neuron_tmp = NeuronSim_myelin(
                human_or_mice=human_or_mice,
                cell_id=args.cell_id,
                temp=temp, dt=dt,
                elec_field=None,
                myelin=args.myelin,
                path=SIM_PATH,
                orientation_idx=0,
                orientation_vec=np.array([0, 0, 1])
            )
            axon_dir, *_ = neuron_tmp.cell._get_reference_loc()
            axon_dir = np.asarray(axon_dir, dtype=float)
            axon_dir /= (np.linalg.norm(axon_dir) + 1e-12)
            neuron_tmp.close()
            del neuron_tmp
            h('forall delete_section()')

            # field parallel to the main axon, in the frame used by _set_xtra_param()
            orientations = np.array([axon_dir_in_model_frame(axon_dir)])

            # stimulus waveforms (HFS amplitude A*sqrt(2))
            pti = PulseTrain_TI()
            psin = PulseTrain_Sinusoid()

            amp_array_ti, time_array = pti.amp_train(
                amp1=amp, amp2=amp,
                freq1=freq1, freq2=freq2,
                total_time=total_time,
                sampling_rate=sampling_rate
            )
            amp_array_non, _ = psin.amp_train(
                amp=amp * np.sqrt(2), freq=freq1,
                total_time=total_time,
                sampling_rate=sampling_rate
            )

            WAVES_DIR = os.path.join(SIM_PATH, f"StimWaves_orient0")
            ensure_dir(WAVES_DIR)

            np.save(os.path.join(WAVES_DIR, f"time_ms_amp_{amp:.2f}.npy"), time_array)
            np.save(os.path.join(WAVES_DIR, f"amp_TIS_{amp:.2f}.npy"), amp_array_ti)
            np.save(os.path.join(WAVES_DIR, f"amp_nonTIS_{amp:.2f}.npy"), amp_array_non)

            save_stimulus_csv(
                time_ms=time_array,
                amp_array=amp_array_ti,
                out_csv_path=os.path.join(WAVES_DIR, f"stimulus_TIS_amp_{amp:.2f}.csv"),
                meta={
                    "condition": "TIS",
                    "cell_id": args.cell_id,
                    "target_folder": best_params_dir,
                    "weights": f"exc={weight_exc:.6g}, inh={weight_inh:.6g}",
                    "amp": f"{amp:.6g}",
                    "freq1_Hz": f"{freq1}",
                    "freq2_Hz": f"{freq2}",
                    "total_time_ms": f"{total_time}",
                    "sampling_rate_Hz": f"{sampling_rate}"
                }
            )
            save_stimulus_csv(
                time_ms=time_array,
                amp_array=amp_array_non,
                out_csv_path=os.path.join(WAVES_DIR, f"stimulus_nonTIS_amp_{amp:.2f}.csv"),
                meta={
                    "condition": "nonTIS",
                    "cell_id": args.cell_id,
                    "target_folder": best_params_dir,
                    "weights": f"exc={weight_exc:.6g}, inh={weight_inh:.6g}",
                    "amp": f"{amp:.6g}",
                    "freq1_Hz": f"{freq1}",
                    "total_time_ms": f"{total_time}",
                    "sampling_rate_Hz": f"{sampling_rate}"
                }
            )

            plot_wave_full_and_zoom(
                time_array, amp_array_ti,
                title=f"TIS (2000 + {freq2} Hz), Amp={amp:.2f}",
                out_full=os.path.join(WAVES_DIR, f"TIS_full_{amp:.2f}.png"),
                out_zoom=os.path.join(WAVES_DIR, f"TIS_zoom_{amp:.2f}.png"),
                zoom_window_ms=10.0, lw=0.9
            )
            plot_wave_full_and_zoom(
                time_array, amp_array_non,
                title=f"non-TIS (2000 Hz), Amp={amp:.2f}",
                out_full=os.path.join(WAVES_DIR, f"nonTIS_full_{amp:.2f}.png"),
                out_zoom=os.path.join(WAVES_DIR, f"nonTIS_zoom_{amp:.2f}.png"),
                zoom_window_ms=10.0, lw=0.9
            )

            plt.figure(figsize=(9, 3))
            n_overlay = min(len(time_array), 20000)
            plt.plot(time_array[:n_overlay], amp_array_ti[:n_overlay], label=f"TIS (2000+{freq2})", lw=0.9)
            plt.plot(time_array[:n_overlay], amp_array_non[:n_overlay], label="non-TIS (2000)", lw=0.9, alpha=0.9)
            plt.title(f"Overlay (first ~{n_overlay} samples) | Amp={amp:.2f}")
            plt.xlabel("Time (ms)"); plt.ylabel("Amplitude")
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(WAVES_DIR, f"overlay_zoom_{amp:.2f}.png"))
            plt.close()

            # one orientation (index 0): parallel to the main axon
            for l, e_field_vec in enumerate(orientations):
                metrics_rows = []

                for condition, amp_arr in (("TIS", amp_array_ti),
                                           ("nonTIS", amp_array_non)):
                    if condition not in CONDITIONS:
                        continue

                    CONDITION_DIR = os.path.join(SIM_PATH, condition)
                    ensure_dir(CONDITION_DIR)
                    DATA_DIR = os.path.join(CONDITION_DIR, "Data", f"orient{l}")
                    CSV_DIR = os.path.join(CONDITION_DIR, "CSV")
                    PLOTS_DIR = os.path.join(CONDITION_DIR, "Plots", f"orient{l}")
                    for d in (DATA_DIR, CSV_DIR, PLOTS_DIR):
                        ensure_dir(d)

                    print(f"\n--- Cell {args.cell_id} | {condition} | Amp={amp:.2f} | orient={l} ---")

                    neuron = NeuronSim_myelin(
                        human_or_mice=human_or_mice,
                        cell_id=args.cell_id,
                        temp=temp, dt=dt,
                        elec_field=UniformField(unit_vec=e_field_vec),
                        myelin=args.myelin,
                        path=CONDITION_DIR,
                        orientation_idx=l,
                        orientation_vec=e_field_vec
                    )

                    neuron._set_xtra_param(angle=np.array([0, 0]),
                                           pos_neuron=np.array([0, 0, 0]))

                    # angle between the applied field and the main axon (logged only)
                    field_angle_deg, field_mag = applied_field_angle_deg(axon_dir)
                    print(f"[FIELD] angle to main axon = {field_angle_deg:.2f} deg, "
                          f"|E| = {field_mag:.3f} V/m per unit amplitude")

                    # same synaptic realization in every process: re-seed right before the synapses
                    np.random.seed(SEED)
                    neuron.cell.add_random_synapses(
                        n_exc= int(syn_n_total * 0.8),
                        n_inh= int(syn_n_total * 0.2),
                        freq_exc=syn_freq_exc,
                        freq_inh=syn_freq_inh,
                        weight_exc=syn_weight_exc,
                        weight_inh=syn_weight_inh,
                        seed=SEED
                    )

                    t0 = time.perf_counter()
                    soma_v, spike_count, t_ms = neuron.stimulate(
                        time_array=time_array,
                        amp_array=amp_arr,
                        scale1=1,
                        sampling_rate=sampling_rate,
                        delay_init=1,
                        delay_final=1,
                        l=l,
                        myelin=args.myelin,
                        use_savestate=False
                    )
                    t1 = time.perf_counter()
                    solve_s = t1 - t0
                    print(f"[TIME] {condition} | Amp={amp:.2f} | orient={l} | solve={solve_s:.3f}s")


                    sim_metrics = neuron.get_voltage_metrics()
                    stim_csv_name = f"stimulus_{condition}_amp_{amp:.2f}_orient{l}.csv"
                    stim_csv_full = os.path.join(CSV_DIR, stim_csv_name)
                    save_stimulus_csv(
                        time_ms=time_array,
                        amp_array=amp_arr,
                        out_csv_path=stim_csv_full,
                        meta={
                            "condition": condition,
                            "cell_id": args.cell_id,
                            "target_folder": best_params_dir,
                            "weights": f"exc={weight_exc:.6g}, inh={weight_inh:.6g}",
                            "amp": f"{amp:.6g}",
                            "freq1_Hz": f"{freq1}",
                            "freq2_Hz": f"{freq2 if condition=='TIS' else 'NA'}",
                            "total_time_ms": f"{total_time}",
                            "sampling_rate_Hz": f"{sampling_rate}",
                            "orientation_idx": f"{l}"
                        }
                    )

                    sim_metrics.update({
                        'condition': condition,
                        'orientation_idx': l,
                        'orientation_vec': e_field_vec.tolist(),
                        'amplitude': float(amp),
                        'intensity': intensity,
                        'weight_exc': float(weight_exc),
                        'weight_inh': float(weight_inh),
                        'temp_C': float(temp),
                        'dt_ms': float(dt),
                        'total_time_ms': float(total_time),
                        'sampling_rate_Hz': float(sampling_rate),
                        'stimulus_csv': stim_csv_full,
                        'axon_dir_original': axon_dir.tolist(),
                        'field_axon_angle_deg': field_angle_deg,
                        'field_magnitude_per_unit_amp': field_mag
                    })

                    # dendrite recording sites
                    dn_far = getattr(neuron.cell, "_dend_name", None)
                    dl_far = getattr(neuron.cell, "_dend_loc", None)
                    dp_far = getattr(neuron.cell, "_dend_path_um", None)
                    dn_mid = getattr(neuron.cell, "_dend_mid_name", None)
                    dl_mid = getattr(neuron.cell, "_dend_mid_loc", None)
                    dp_mid = getattr(neuron.cell, "_dend_mid_path_um", None)

                    if dn_far is not None:
                        sim_metrics.update({
                            "dend_far_section": dn_far,
                            "dend_far_loc_0to1": dl_far,
                            "dend_far_path_from_soma_um": dp_far
                        })
                    if dn_mid is not None:
                        sim_metrics.update({
                            "dend_mid_section": dn_mid,
                            "dend_mid_loc_0to1": dl_mid,
                            "dend_mid_path_from_soma_um": dp_mid
                        })

                    metrics_rows.append(sim_metrics)

                    # raw traces
                    np.save(os.path.join(DATA_DIR, f'soma_v_amp_{amp:.1f}.npy'), neuron.cell.soma_recording)
                    np.save(os.path.join(DATA_DIR, f'time_ms_amp_{amp:.1f}.npy'), neuron.cell.t)

                    if getattr(neuron.cell, "dend_recording", None) is not None:
                        np.save(os.path.join(DATA_DIR, f'dend_far_v_amp_{amp:.1f}.npy'),
                                neuron.cell.dend_recording)

                    if getattr(neuron.cell, "dend_mid_recording", None) is not None:
                        np.save(os.path.join(DATA_DIR, f'dend_mid_v_amp_{amp:.1f}.npy'),
                                neuron.cell.dend_mid_recording)

                    neuron.plot_soma_and_dendrite(
                        show=SHOW_PLOTS,
                        delay_init=1,
                        save_name=f"soma_dend_mid_amp_{amp:.1f}_orient{l}.png"
                    )

                    plot_soma_and_dends_separately(
                        t_ms=neuron.cell.t,
                        soma_v=neuron.cell.soma_recording,
                        dend_far_v=getattr(neuron.cell, "dend_recording", None),
                        dend_mid_v=getattr(neuron.cell, "dend_mid_recording", None),
                        out_dir=PLOTS_DIR,
                        base_name=f"{condition}_amp_{amp:.1f}_orient{l}",
                        show=SHOW_PLOTS,
                        zoom_window_ms=10.0,
                        lw=0.9
                    )

                    with open(os.path.join(CONDITION_DIR, f"provenance_{condition}_amp_{amp:.2f}_orient{l}.json"), "w") as fp:
                        json.dump({"condition": condition, "amp_per_carrier": float(amp), "cell_id": args.cell_id,
                                   "target_fr": args.target_fr, "seed": int(SEED),
                                   "conditions_in_this_process": CONDITIONS,
                                   "field_vec_model_frame": [float(x) for x in e_field_vec],
                                   "axon_dir_original": [float(x) for x in axon_dir],
                                   "field_axon_angle_deg": field_angle_deg,
                                   "synaptic_json": syn_json_path}, fp, indent=2)

                    neuron.close()
                    del neuron
                    h('forall delete_section()')

                save_metrics_csv(
                    metrics_rows,
                    os.path.join(PAIR_CSV_DIR, f'metrics_pair_amp_{amp:.1f}_orient{l}.csv')
                )

print("\nDone.")
