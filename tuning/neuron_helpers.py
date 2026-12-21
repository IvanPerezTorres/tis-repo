"""NEURON backend of the baseline tuning: one simulation per parameter set (run_simulation, run_job),
cell-type aware validation of the firing features (validate_row, including burst checks for the
types where bursting is expected), and conversion of metrics to plain Python types."""
import os
import json
import numpy as np
import pandas as pd

# must be set before importing neuron
os.environ["NEURON_MODULE_OPTIONS"] = "-nogui -NSTACK 10000000 -NFRAME 20000000"

from Neuron_model_metrics_complete_axon import NeuronSim_myelin
from elec_field import UniformField
from neuron import h
# Mechanisms are loaded from the working directory; set this only when running elsewhere,
# e.g. "path/x86_64/libnrnmech.so".
MECHANISMS_LIB = None
if MECHANISMS_LIB:
    h.nrn_load_dll(MECHANISMS_LIB)

# cell names, indexed by cell_id - 1
NEURON_TYPES = [
    "L1_NGC-DA_bNAC219_1", "L1_NGC-DA_bNAC219_2", "L1_NGC-DA_bNAC219_3",
    "L1_NGC-DA_bNAC219_4", "L1_NGC-DA_bNAC219_5",
    "L23_PC_cADpyr229_1", "L23_PC_cADpyr229_2", "L23_PC_cADpyr229_3",
    "L23_PC_cADpyr229_4", "L23_PC_cADpyr229_5",
    "L4_LBC_cACint209_1", "L4_LBC_cACint209_2", "L4_LBC_cACint209_3",
    "L4_LBC_cACint209_4", "L4_LBC_cACint209_5",
    "L5_TTPC2_cADpyr232_1", "L5_TTPC2_cADpyr232_2", "L5_TTPC2_cADpyr232_3",
    "L5_TTPC2_cADpyr232_4", "L5_TTPC2_cADpyr232_5",
    "L6_TPC_L4_cADpyr231_1", "L6_TPC_L4_cADpyr231_2", "L6_TPC_L4_cADpyr231_3",
    "L6_TPC_L4_cADpyr231_4", "L6_TPC_L4_cADpyr231_5",
    "L23_ChC_cACint209_1", "L23_ChC_cACint209_2", "L23_ChC_cACint209_3",
    "L23_ChC_cACint209_4", "L23_ChC_cACint209_5",
    "L23_LBC_bNAC219_1",
    "L23_LBC_cNAC187_1", "L23_LBC_cNAC187_2", "L23_LBC_cNAC187_3",
    "L23_LBC_cNAC187_4", "L23_LBC_cNAC187_5",
    "L5_TTPC1_cADpyr232_1", "L5_TTPC1_cADpyr232_2", "L5_TTPC1_cADpyr232_3",
    "L5_TTPC1_cADpyr232_4", "L5_TTPC1_cADpyr232_5",
]

# cell prefix -> electrophysiological class
PROFILE_MAP = {
    "L1_NGC-DA_bNAC219": "ngc",
    "L23_PC_cADpyr229": "pyramidal",
    "L4_LBC_cACint209": "fast_spiking",
    "L5_TTPC2_cADpyr232": "pyramidal",
    "L6_TPC_L4_cADpyr231": "pyramidal",
    "L23_ChC_cACint209": "fast_spiking",
    "L23_LBC_bNAC219": "nac",
    "L23_LBC_cNAC187": "nac",
    "L5_TTPC1_cADpyr232": "pyramidal",
}

def get_neuron_prefix(cell_id):
    full = NEURON_TYPES[cell_id - 1]
    return "_".join(full.split("_")[:-1])

# accepted ranges per class
VALIDATION_PROFILES = {
    "pyramidal": {
        "cv_isi": (0.7, 1.5),
        "ap_amp": (60, 120),
        "ap_hw": (0.6, 1.5),
        "thr": (-65, -30),
        "ahp": (3, 20),
        "vm_mu": (-75, -50),
        "vm_sd": (0.5, 7),
        "rin": (50, 300),
        "tau": (10, 40),
        "fi": (20, 400),
    },
    "fast_spiking": {
        "cv_isi": (0.1, 0.5),
        "ap_amp": (50, 120),
        "ap_hw": (0.15, 0.5),
        "thr": (-55, -30),
        "ahp": (2, 15),
        "vm_mu": (-75, -55),
        "vm_sd": (0.5, 8),
        "rin": (50, 200),
        "tau": (2, 12),
        "fi": (100, 400),
    },
    "ngc": {
        "cv_isi": (0.5, 1.2),
        "ap_amp": (50, 120),
        "ap_hw": (0.4, 1.5),
        "thr": (-65, -35),
        "ahp": (5, 20),
        "vm_mu": (-80, -55),
        "vm_sd": (0.5, 6),
        "rin": (150, 600),
        "tau": (10, 60),
        "fi": (10, 200),
    },
    "nac": {
        "cv_isi": (0.3, 1.0),
        "ap_amp": (50, 120),
        "ap_hw": (0.3, 0.8),
        "thr": (-60, -35),
        "ahp": (3, 15),
        "vm_mu": (-75, -55),
        "vm_sd": (0.5, 7),
        "rin": (100, 400),
        "tau": (4, 20),
        "fi": (50, 450),
    },
}

# burst checks
# Burst metrics (n_bursts, burst_fraction) come from NeuronSim_myelin.get_voltage_metrics().
# They are checked only where "check" is True; rules are set per electrophysiology class
# (class_defaults) and can be overridden per neuron prefix (prefix_overrides).
BURST_VALIDATION = {
    "class_defaults": {
        "pyramidal": {"check": False, "burst_fraction": (0.0, 1.0), "min_n_bursts": 0},
        "fast_spiking": {"check": True, "burst_fraction": (0.0, 1.0), "min_n_bursts": 1},
        "ngc": {"check": False, "burst_fraction": (0.0, 0.6), "min_n_bursts": 0},
        "nac": {"check": False, "burst_fraction": (0.0, 0.6), "min_n_bursts": 0},
    },
    "prefix_overrides": {
        # L5 thick-tufted pyramidal cells can burst intrinsically.
        "L5_TTPC1_cADpyr232": {"check": True,  "burst_fraction": (0.10, 1.0), "min_n_bursts": 1},
        "L5_TTPC2_cADpyr232": {"check": True,  "burst_fraction": (0.10, 1.0), "min_n_bursts": 1},
    },
}

RATE_TOL_HZ = 3.0

def sanitize_value(v):
    """NumPy scalars/arrays -> Python types (for CSV/JSON)."""
    if isinstance(v, (np.integer, np.int32, np.int64)):
        return int(v)
    if isinstance(v, (np.floating, np.float32, np.float64)):
        return float(v)
    if isinstance(v, np.ndarray):
        return [sanitize_value(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [sanitize_value(x) for x in v]
    return v


def sanitize_metrics_dict(metrics):
    """sanitize_value on every value of a dict."""
    clean = {}
    for k, v in metrics.items():
        clean[k] = sanitize_value(v)
    return clean

def _get_burst_rule(cell_id: int):
    prefix = get_neuron_prefix(cell_id)
    cls = PROFILE_MAP[prefix]
    rule = dict(BURST_VALIDATION["class_defaults"].get(cls, {}))
    if prefix in BURST_VALIDATION["prefix_overrides"]:
        rule.update(BURST_VALIDATION["prefix_overrides"][prefix])
    rule.setdefault("check", False)
    rule.setdefault("burst_fraction", (0.0, 1.0))
    rule.setdefault("min_n_bursts", 0)
    return rule

def validate_row(row: pd.Series, target_rate: float, cell_id: int) -> dict:
    prefix = get_neuron_prefix(cell_id)
    profile = VALIDATION_PROFILES[PROFILE_MAP[prefix]]
    checks = {}

    fr = row.get("firing_rate_Hz", np.nan)
    checks["rate_within_tol"] = abs(fr - target_rate) <= RATE_TOL_HZ if np.isfinite(fr) else np.nan

    cv = row.get("cv_isi", np.nan)
    checks["cv_isi_ok"] = profile["cv_isi"][0] <= cv <= profile["cv_isi"][1] if np.isfinite(cv) else np.nan

    amp = row.get("ap_amplitude_mV", np.nan)
    hw = row.get("ap_halfwidth_ms", np.nan)
    thr = row.get("ap_threshold_mV", np.nan)
    ahp = row.get("ahp_amplitude_mV", np.nan)

    checks["ap_amp_ok"] = profile["ap_amp"][0] <= amp <= profile["ap_amp"][1] if np.isfinite(amp) else np.nan
    checks["ap_hw_ok"] = profile["ap_hw"][0] <= hw <= profile["ap_hw"][1] if np.isfinite(hw) else np.nan
    checks["ap_thr_ok"] = profile["thr"][0] <= thr <= profile["thr"][1] if np.isfinite(thr) else np.nan
    checks["ahp_ok"] = profile["ahp"][0] <= ahp <= profile["ahp"][1] if np.isfinite(ahp) else np.nan

    vm_mu = row.get("vm_mean_mV", np.nan)
    vm_sd = row.get("vm_std_mV", np.nan)
    checks["vm_mu_ok"] = profile["vm_mu"][0] <= vm_mu <= profile["vm_mu"][1] if np.isfinite(vm_mu) else np.nan
    checks["vm_sd_ok"] = profile["vm_sd"][0] <= vm_sd <= profile["vm_sd"][1] if np.isfinite(vm_sd) else np.nan

    rin = row.get("rin_MOhm", np.nan)
    tau = row.get("tau_m_ms", np.nan)
    fi = row.get("fi_slope_Hz_per_nA", np.nan)
    checks["rin_ok"] = profile["rin"][0] <= rin <= profile["rin"][1] if np.isfinite(rin) else np.nan
    checks["tau_ok"] = profile["tau"][0] <= tau <= profile["tau"][1] if np.isfinite(tau) else np.nan
    checks["fi_ok"] = profile["fi"][0] <= fi <= profile["fi"][1] if np.isfinite(fi) else np.nan

    # burst checks
    burst_rule = _get_burst_rule(cell_id)
    if burst_rule.get("check", False):
        bf = row.get("burst_fraction", np.nan)
        nb = row.get("n_bursts", np.nan)
        lo, hi = burst_rule.get("burst_fraction", (0.0, 1.0))
        checks["burst_frac_ok"] = (lo <= bf <= hi) if np.isfinite(bf) else np.nan
        if np.isfinite(nb):
            checks["n_bursts_ok"] = (nb >= burst_rule.get("min_n_bursts", 0))
        else:
            checks["n_bursts_ok"] = np.nan

    values = [v for v in checks.values() if not (isinstance(v, float) and np.isnan(v))]
    checks["VALID"] = all(values) if values else np.nan
    return checks

def run_simulation(params, save_dir, cell_id, sim_time_ms):
    """One unstimulated simulation with the given synaptic parameters; returns the metrics."""
    elec_field = UniformField(unit_vec=np.array([0, 0, 1]))
    neuron = NeuronSim_myelin(
        human_or_mice=1,
        cell_id=cell_id,
        temp=34.0,
        dt=0.01,
        elec_field=elec_field,
        myelin=True,
        path=save_dir,
        orientation_idx=0,
        orientation_vec=np.array([0, 0, 1]),
    )
    neuron._set_xtra_param()

    # fixed 80/20 excitatory/inhibitory split of n_total
    n_total = int(params["n_total"])
    n_exc = int(0.80 * n_total)
    n_inh = int(0.20 * n_total)

    neuron.cell.add_random_synapses(
        n_exc=n_exc,
        n_inh=n_inh,
        freq_exc=params["freq_exc"],
        freq_inh=params["freq_inh"],
        weight_exc=params["weight_exc"],
        weight_inh=params["weight_inh"],
        seed=params["seed"],
    )

    t = np.linspace(0, sim_time_ms, int(sim_time_ms * 1e5 * 1e-3))
    amp = np.zeros_like(t)

    neuron.stimulate(
        time_array=t,
        amp_array=amp,
        sampling_rate=1e5,
        delay_init=0,
        delay_final=0,
        myelin=True,
    )

    metrics = neuron.get_voltage_metrics()
    metrics = sanitize_metrics_dict(metrics)

    # burst rate
    try:
        nb = float(metrics.get("n_bursts", 0.0))
        metrics["bursts_per_sec"] = 1000.0 * nb / float(sim_time_ms)
    except Exception:
        metrics["bursts_per_sec"] = np.nan

    try:
        del neuron.cell
        del neuron
        h("forall delete_section()")
    except Exception:
        pass

    return metrics

def run_job(job):
    """
    job = {
        "params": {...},
        "save_dir": "...",
        "cell_id": int,
        "sim_time_ms": float
    }
    """
    params = job["params"]
    save_dir = job["save_dir"]
    cell_id = job["cell_id"]
    sim_time_ms = job["sim_time_ms"]
    metrics = run_simulation(params, save_dir, cell_id, sim_time_ms)
    return {**params, **metrics}
