"""Paths and parameters of the table and figure scripts."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TIS_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("TIS_RESULTS_DIR", ROOT / "results"))

THRESHOLDS_CSV = DATA_DIR / "thresholds_freq2_2020.csv"  # carrier amplitude A (TIS peak 2A), myelinated rows
SYNAPTIC_PARAMS_CSV = DATA_DIR / "synaptic_params.csv"

# Cell identifiers follow the order of cellChooser.hoc (1-based).
CELL_NAMES = [
    "L1_NGC-DA_bNAC219_1", "L1_NGC-DA_bNAC219_2", "L1_NGC-DA_bNAC219_3", "L1_NGC-DA_bNAC219_4", "L1_NGC-DA_bNAC219_5",
    "L23_PC_cADpyr229_1", "L23_PC_cADpyr229_2", "L23_PC_cADpyr229_3", "L23_PC_cADpyr229_4", "L23_PC_cADpyr229_5",
    "L4_LBC_cACint209_1", "L4_LBC_cACint209_2", "L4_LBC_cACint209_3", "L4_LBC_cACint209_4", "L4_LBC_cACint209_5",
    "L5_TTPC2_cADpyr232_1", "L5_TTPC2_cADpyr232_2", "L5_TTPC2_cADpyr232_3", "L5_TTPC2_cADpyr232_4", "L5_TTPC2_cADpyr232_5",
    "L6_TPC_L4_cADpyr231_1", "L6_TPC_L4_cADpyr231_2", "L6_TPC_L4_cADpyr231_3", "L6_TPC_L4_cADpyr231_4", "L6_TPC_L4_cADpyr231_5",
    "L23_ChC_cACint209_1", "L23_ChC_cACint209_2", "L23_ChC_cACint209_3", "L23_ChC_cACint209_4", "L23_ChC_cACint209_5",
    "L23_LBC_bNAC219_1",
    "L23_LBC_cNAC187_1", "L23_LBC_cNAC187_2", "L23_LBC_cNAC187_3", "L23_LBC_cNAC187_4", "L23_LBC_cNAC187_5",
    "L5_TTPC1_cADpyr232_1", "L5_TTPC1_cADpyr232_2", "L5_TTPC1_cADpyr232_3", "L5_TTPC1_cADpyr232_4", "L5_TTPC1_cADpyr232_5",
]
STUDY_CELL_IDS = [i for i in range(1, 42) if i != 31]
EXCLUDED_FROM_ANALYSIS = [23]  # L6 TPC (L4) cADpyr231_3, threshold ~10x its type

_TYPE_BY_PREFIX = {
    "L1_NGC-DA": "L1 NGC-DA", "L23_PC": "L2/3 PC", "L4_LBC": "L4 LBC", "L5_TTPC2": "L5 TTPC2",
    "L6_TPC_L4": "L6 TPC (L4)", "L23_ChC": "L2/3 ChC", "L23_LBC": "L2/3 LBC", "L5_TTPC1": "L5 TTPC1",
}
INHIBITORY_TYPES = {"L1 NGC-DA", "L2/3 ChC", "L2/3 LBC", "L4 LBC"}


def cell_name(cell_id):
    return CELL_NAMES[cell_id - 1]


def cell_prefix(cell_id):
    return cell_name(cell_id).rsplit("_", 1)[0]


def cell_type(cell_id):
    name = cell_name(cell_id)
    for prefix in sorted(_TYPE_BY_PREFIX, key=len, reverse=True):
        if name.startswith(prefix + "_"):
            return _TYPE_BY_PREFIX[prefix]
    raise KeyError(name)


# Stimulation (as in simulation/Simulation_TIS_parallel.py)
F1_HZ = 2000.0
F2_HZ = 2020.0
HFS_AMPLITUDE_FACTOR = np.sqrt(2.0)  # HFS amplitude = factor x carrier amplitude A (RMS match)
PAD_START_MS = 1   # stimulus starts at PAD_START_MS + 2 ms of simulated time
SIM_DURATION_MS = 60000.0
TARGET_RATES_HZ = [5, 10, 30]
THRESHOLD_MULTIPLIERS = [0.25, 0.5, 0.8, 1.0]
FIXED_TIS_PEAKS_V_PER_M = [1.0, 5.0, 10.0]

# Figures and tables
FIG_VM_MEASURE = "vm_coherent_amp_mV"   # 20 Hz lock-in Vm amplitude (column of records.csv)
FIG_FORMATS = ("pdf", "png")
FIG_DPI = 300
