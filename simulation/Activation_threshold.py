"""
TIS activation threshold of one quiescent cell (myelinated axons, no synaptic input).

The field is the one of the main simulations (Simulation_TIS_parallel.py): uniform, parallel to the main
axon, two collinear carriers (freq1, freq2) of amplitude A each, TIS peak 2A. Each trial lasts 5 s and
the first 500 ms are excluded from the firing rate.

  1. Quiescent rate: one trial at zero field.
  2. Coarse search: carrier amplitudes 1, 3, 9, 27, ... V/m until the rate exceeds the quiescent
     rate by at least 2 Hz.
  3. Bisection of the last bracket [last failing, first passing] until it is narrower than 0.25 V/m.
     The upper end is the threshold (carrier amplitude A, V/m).

Output: <output_dir>/Cell_<id>_freq_<f1>+<f2>_myeline_<myelin>/RawData/threshold_amp_orient0.txt
(collected into one CSV by collect_thresholds.py), plus every trial in metrics_threshold_orient0.csv.

    python Activation_threshold.py --cell_id 1 --freq1 2000 --freq2 2020 --myelin true

Run from the cell-model folder (the hoc files are loaded from the working directory).
"""
import sys
assert('neuron' not in sys.modules)
import os
nrn_options = "-nogui -NSTACK 100000 -NFRAME 20000"
os.environ["NEURON_MODULE_OPTIONS"] = nrn_options
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

from Neuron_model_metrics_complete_axon import NeuronSim_myelin
from elec_field import UniformField
from pulse_train import PulseTrain_TI
from neuron import h

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--cell_id", type=int, default=1)
parser.add_argument("--myelin", type=lambda x: x.lower() == 'true', default=True)
parser.add_argument("--freq1", type=float, default=2000)
parser.add_argument("--freq2", type=float, default=2020)
parser.add_argument("--start_amp", type=float, default=1.0)       # first carrier amplitude (V/m)
parser.add_argument("--growth", type=float, default=3.0)          # coarse search: amplitude x growth
parser.add_argument("--max_amp", type=float, default=25000.0)     # largest carrier amplitude tried (V/m)
parser.add_argument("--resolution", type=float, default=0.25)     # bisection stops below this bracket width (V/m)
parser.add_argument("--delta_rate", type=float, default=2.0)      # required rate increase over quiescent (Hz)
parser.add_argument("--output_dir", type=str, default="path/Activation")
args = parser.parse_args()

# Helper Functions
def save_metrics_csv(metrics, filename):
    if len(metrics) == 0:
        print("No metrics to save.")
        return
    keys = sorted({k for m in metrics for k in m.keys()})
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def axon_dir_in_model_frame(v):
    """Main-axon direction after the rotation that _set_xtra_param() applies
    (same function as in Simulation_TIS_parallel.py, angle=[0,0])."""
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
    """Angle (0-90 deg) between the field the neuron receives and the main axon
    (same function as in Simulation_TIS_parallel.py)."""
    xyz, es = [], []
    for sec in h.allsec():
        if h.ismembrane('xtra', sec=sec):
            for seg in sec:
                xyz.append([seg.xtra.x, seg.xtra.y, seg.xtra.z])
                es.append(seg.xtra.es)
    A = np.c_[np.array(xyz) * 1e-3, np.ones(len(es))]
    E = np.linalg.lstsq(A, np.array(es), rcond=None)[0][:3]
    cos_ang = abs(E @ axon_dir_original) / (np.linalg.norm(E) * np.linalg.norm(axon_dir_original))
    return float(np.degrees(np.arccos(np.clip(cos_ang, 0.0, 1.0))))

# Simulation Setup
human_or_mice = 1
temp = 34.0
dt = 0.01

angle_pyr = np.array([0, 0])
loc_pyr = np.array([0, 0, 0])
l = 0
freq1, freq2 = args.freq1, args.freq2
total_time, sampling_rate = 5000, 1e6
IGNORE_MS = 500.0                      # transient excluded from the firing rate
delay_init, delay_final = 5, 1

cell_id = args.cell_id
myelin = args.myelin

# Saving paths
Simulationpath = os.path.join(
    args.output_dir,
    f"Cell_{cell_id}_freq_{freq1:g}+{freq2:g}_myeline_{myelin}"
)
SAVE_PATH_rawdata = os.path.join(Simulationpath, "RawData")
os.makedirs(SAVE_PATH_rawdata, exist_ok=True)

# Temporary neuron to extract the main-axon direction
neuron_tmp = NeuronSim_myelin(
    human_or_mice=human_or_mice,
    cell_id=cell_id,
    temp=temp, dt=dt,
    elec_field=None,
    myelin=myelin,
    path=Simulationpath,
    orientation_idx=0,
    orientation_vec=np.array([0, 0, 1])
)
axon_dir, *_ = neuron_tmp.cell._get_reference_loc()
axon_dir = np.asarray(axon_dir, dtype=float)
axon_dir /= np.linalg.norm(axon_dir)

# Morphology with the main-axon direction
all_coords = np.array([[seg.xtra.x, seg.xtra.y, seg.xtra.z] for sec in h.allsec() for seg in sec])
soma_loc = all_coords.mean(axis=0)
scale = np.max(np.linalg.norm(all_coords, axis=1)) * 0.7
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(all_coords[:, 0], all_coords[:, 1], all_coords[:, 2], color='gray', s=5, alpha=0.6, label='Neuron sections')
ax.scatter(*soma_loc, color='k', s=50, label='Soma')
ax.quiver(*soma_loc, *(axon_dir * scale), color='r', linewidth=3, label='Field (parallel to main axon)',
          arrow_length_ratio=0.1)
ax.set_xlabel('X (µm)')
ax.set_ylabel('Y (µm)')
ax.set_zlabel('Z (µm)')
ax.set_title(f'Neuron Morphology (Cell {cell_id}, Freq {freq1:g}+{freq2:g} Hz, Myelin {myelin})', fontsize=16)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(Simulationpath, f"Neuron_Cell{cell_id}_Freq{freq1:g}+{freq2:g}_Myelin{myelin}.png"), dpi=300)
plt.close()

neuron_tmp.close()
del neuron_tmp
h('forall delete_section()')

# Threshold search
# Field vector in the rotated frame used by _set_xtra_param(): applied field parallel to the main axon.
e_field_vec = axon_dir_in_model_frame(axon_dir)

neuron = NeuronSim_myelin(
    human_or_mice=human_or_mice,
    cell_id=cell_id,
    temp=temp, dt=dt,
    elec_field=UniformField(unit_vec=e_field_vec),
    myelin=myelin,
    path=Simulationpath,
    orientation_idx=l,
    orientation_vec=e_field_vec
)
neuron._set_xtra_param(angle=angle_pyr, pos_neuron=loc_pyr)
field_angle_deg = applied_field_angle_deg(axon_dir)
print(f"[FIELD] angle to main axon = {field_angle_deg:.2f} deg")
neuron.cell.add_random_synapses(n_exc=0, n_inh=0, seed=42)     # quiescent cell: no synaptic input

# Two collinear carriers of amplitude 1 (scaled by the trial amplitude)
unit_wave, time_array = PulseTrain_TI().amp_train(amp1=1.0, amp2=1.0, freq1=freq1, freq2=freq2,
                                                  total_time=total_time, sampling_rate=sampling_rate)
effective_duration_sec = (total_time - IGNORE_MS) / 1000.0
metrics = []


def rate_at(amp, phase):
    neuron.stimulate(
        time_array=time_array,
        amp_array=amp * unit_wave,
        sampling_rate=sampling_rate,
        delay_init=delay_init,
        delay_final=delay_final,
        l=l,
        myelin=myelin
    )
    sim_metrics = neuron.get_voltage_metrics()
    spike_times = np.array(sim_metrics["spike_times_ms"])
    firing_rate = np.sum(spike_times >= IGNORE_MS) / effective_duration_sec
    metrics.append({"phase": phase, "amplitude": amp, "firing_rate_Hz": firing_rate,
                    "n_spikes": int(np.sum(spike_times >= IGNORE_MS)),
                    "field_axon_angle_deg": field_angle_deg})
    print(f"[{phase}] carrier {amp:.6g} V/m -> FR = {firing_rate:.2f} Hz")
    return firing_rate


base_rate = rate_at(0.0, "quiescent")

# Coarse search: 1, 3, 9, ... until the rate rises by delta_rate
low, amp = 0.0, args.start_amp
high = None
while amp <= args.max_amp:
    if rate_at(amp, "coarse") - base_rate >= args.delta_rate:
        high = amp
        break
    low, amp = amp, amp * args.growth

# Bisection of [low, high]; the upper end is the threshold
amp_threshold = None
if high is not None:
    while high - low >= args.resolution:
        mid = (low + high) / 2
        if rate_at(mid, "bisection") - base_rate >= args.delta_rate:
            high = mid
        else:
            low = mid
    amp_threshold = high
    print(f"\nActivation threshold = {amp_threshold!r} V/m per carrier (TIS peak {2 * amp_threshold:.3f} V/m)")

neuron.close()

# Save results
save_metrics_csv(metrics, os.path.join(SAVE_PATH_rawdata, f"metrics_threshold_orient{l}.csv"))
if amp_threshold is not None:
    with open(os.path.join(SAVE_PATH_rawdata, f"threshold_amp_orient{l}.txt"), 'w') as f:
        f.write(f"Activation threshold: {amp_threshold!r} V/m\n")
else:
    print("Threshold not found within the given amplitude range.")

# Firing rate vs amplitude
amp_tested = [m["amplitude"] for m in metrics]
fr_observed = [m["firing_rate_Hz"] for m in metrics]
plt.figure(figsize=(7, 5))
plt.plot(amp_tested, fr_observed, 'o', label='Observed FR')
if amp_threshold is not None:
    plt.axvline(amp_threshold, color='r', linestyle='--', label=f'Threshold = {amp_threshold:.2f} V/m')
plt.axhline(base_rate + args.delta_rate, color='gray', linestyle=':', label='Quiescent rate + 2 Hz')
plt.xscale('symlog', linthresh=1.0)
plt.xlabel("Carrier amplitude (V/m)")
plt.ylabel("Firing Rate (Hz)")
plt.title(f"Activation Threshold Search (Cell {cell_id})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_PATH_rawdata, f"ThresholdPlot_orient{l}.png"), dpi=300)
plt.close()
