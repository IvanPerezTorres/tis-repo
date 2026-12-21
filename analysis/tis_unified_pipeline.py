r"""
Analysis of the TIS/HFS simulations, in six stages:

  1  Select     multiplier 0 = baseline. For each (cell, target_fr) the exc/inh synaptic combination whose baseline
                firing rate is closest to the target is kept, with every file of every multiplier that used it.
  2  Store      selected_data_manifest.csv and selection reports.
  3  Build H5   spike_phase_data.h5, spectrogram_data.h5, spectrogram_data_despiked.h5, spike_phase_summary.csv,
                processing_coverage_report.csv.
  4  Spectral   baseline vs HFS (nonTIS) vs TIS: PSD and band power (dB), dominant frequency, vector strength,
                firing rate, 20 Hz Vm modulation depth in mV (spike-removed Vm), tables, figures, QC.
                Also tables/spike_cycle_metrics.csv (one row per recording): spikes per beat cycle (fraction of cycles
                with 0 / 1 / >=2 spikes), ISI statistics, 20 Hz Vm amplitude in spike-free beat cycles and build-up
                of locking after onset.
  5  Merge      merged/merged_records.csv: one row per recording with all record-level tables joined (rate, vector
                strength, dominant frequency, band power, paired dB changes, mV amplitude and paired mV excess, rate
                ratio vs baseline; beat-cycle columns with prefix cy_). merged/merged_results.xlsx: every CSV of
                stages 1-4 as a sheet.
  6  Extended   extended_analysis/ (tables/, figures/, extended_summary.txt). Reads only merged_records.csv, so it can
                be run alone (--only_extended). Paired rate/PLV/PPC tests, peak-matched TIS vs HFS, locked spike rate
                and beat-cycle occupancy, spike-train spectrum, preferred phase, share of the 20 Hz Vm modulation
                explained by locked spikes, locking-onset field (sigmoid fit, bootstrap CI) and matched absolute
                fields, predictors of the onset field, locking vs baseline rate, mixed-effects models (statsmodels),
                build-up of locking after onset.

Studies (same stages for both; only the data layout and the amplitude variable differ):
  relative  amplitude = multiple of each cell's threshold: <ROOT_STIM>/multiplier_{m}/target_fr_{f}/Cell_{N}/Amp_{a}/...
  abs       same TIS peak field (V/m) for every cell: <ROOT_ABS>/abs_peak_{P}/target_fr_{f}/Cell_{N}/Amp_{a}/...
            (Amp_a = P / 2 per carrier); baselines are the <ROOT_STIM>/multiplier_0.00/... runs (same synaptic seed).
  In the abs study the column `multiplier` holds the TIS peak field in V/m (0 = baseline) and labels read "5 V/m"
  instead of "x0.5". Per-cell thresholds (for field / threshold) come from the relative study's merged_records.csv
  or a thresholds CSV. Outputs go to OUTPUT_DIR_ABS.

Input files (run_simulation_parallel.py + Simulation_TIS_parallel.py):
  * Voltage: .../{TIS|nonTIS}/Data/orient0/soma_v_amp_<a>.npy (+ time_ms_amp_<a>.npy) or
    .../AllData/data_orient<k>/*_soma_voltage.csv. If a recording exists in both formats, VOLTAGE_FORMAT_PREFERENCE
    selects one.
  * Stimulus: StimWaves_orient0/*.npy when present, else the CSV (whose header gives freq1/freq2). A waveform shorter
    than its header's total_time_ms is rejected (TIS and HFS processes write to the same StimWaves folder).
  * Provenance: each recording is joined with provenance_<cond>_amp_<a>_orient<k>.json (field-to-axon angle,
    conditions in the process, seed, per-carrier amplitude) and amplitude_provenance_cell<N>_*.json (threshold per
    carrier, mode, abs peak). Checks are written to selection_provenance_report.csv and only flagged: angle >
    MAX_FIELD_AXON_ANGLE_DEG, more than one condition per process, amplitude != threshold x multiplier (relative) or
    peak / 2 (abs). The columns are carried into merged_records.csv.
  * Thresholds in stage 6: amp_threshold_per_carrier from the provenance when available, else Amp_ value / multiplier.
  * Phase: spike times are shifted by STIM_SHIFT_MS (3 ms, stimulus onset in the simulation), so phase 0 = maximum of
    the applied envelope. This changes preferred phases, not PLV/PPC (--stim_shift_ms 0 to disable).
  * PHASE_METHOD: "hilbert" (envelope phase, used for the paper) or "fixed_frequency" (20 Hz reference).
  * EXCLUDE_CELL_IDS: L6_TPC_L4_cADpyr231_3 (activation threshold ~10x the other L6 TPC cells).

Baseline regimes (target_fr): 1, 5, 10, 30 Hz (see REGIME_TARGETS / EXCLUDE_DC_FROM_BANDS). Multipliers: 0 (baseline),
0.25, 0.5, 0.8, 1.0, 1.2, 1.5; below threshold = 0.25, 0.5, 0.8 (reference 1.0). Stage 6 reports multipliers <=
EXT_REPORT_MAX_MULT and leaves out the regimes in EXT_EXCLUDE_TARGET_FR (1 Hz by default).

Output folders:  <OUTPUT_DIR>/                     stages 1-3
                 <OUTPUT_DIR>/spectral_analysis/   stage 4 (tables/, figures/, quality_control/)
                 <OUTPUT_DIR>/merged/              stage 5
                 <OUTPUT_DIR>/extended_analysis/   stage 6

Expected tree:
  root/multiplier_{m}/target_fr_{f}/Cell_{N}/Amp_{a}/{f}/
      exc_{e}_inh_{i}_from_best_params/{TIS|nonTIS}/AllData/data_orient{k}/*_soma_voltage.csv
      exc_{e}_inh_{i}_from_best_params/StimWaves_orient{k}/*.csv

Usage
-----
  python tis_unified_pipeline.py --root_stim path/Output_parallel --output_dir path/Output_parallel/analysis
  (or edit the configuration block below and run the file)
  --study {relative,abs}   with --root_abs, --abs_peaks 1 5 10, --thresholds_csv (abs only)
  --skip_selection   reuse selected_data_manifest.csv (skip stages 1-2)
  --skip_build       reuse spike_phase_summary.csv / H5 files (skip stage 3)
  --skip_spectral    skip stage 4          --skip_merge   skip stage 5
  --only_merge       run stage 5 on existing outputs
  --skip_extended    skip stage 6          --only_extended   run stage 6 on existing merged_records.csv
  --no_spectrograms  --no_despiked_spectrogram  --spectrogram_png  --max_error_hz 3
Requires numpy, scipy, pandas, matplotlib, h5py (xlsxwriter or openpyxl for the workbook; statsmodels for stage 6.10).
"""

import argparse
import logging
import os
import re
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy import signal, stats
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import matplotlib
matplotlib.use("Agg")                       # figures are saved, never shown
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Configuration: shared
ROOT_STIM  = "path/Output_parallel"
OUTPUT_DIR = "path/Output_parallel/analysis"      # stages 1-3 outputs + parent of 4-5
SPECTRAL_SUBDIR, MERGED_SUBDIR, EXTENDED_SUBDIR = "spectral_analysis", "merged", "extended_analysis"

N_JOBS            = 4
RANDOM_SEED       = 0
SPIKE_THRESH      = 0.0                  # mV, upward threshold-crossing detector (stages 3 and 4)
SPIKE_THRESH_MV   = SPIKE_THRESH
DESPIKE_PRE_MS    = 1.0                  # blanked interval before each threshold crossing (H5 spectrogram and stage 4)
DESPIKE_POST_MS   = 4.0                  # blanked interval after each threshold crossing

# study
STUDY = "relative"                  # "relative" = multiples of threshold | "abs" = absolute TIS peak field (V/m)
RELATIVE_OUTPUT_DIR = OUTPUT_DIR         # relative-study outputs (thresholds for the abs study)
# abs study only:
ROOT_ABS        = "path/Output_parallel_abs"      # contains abs_peak_<P>/...
OUTPUT_DIR_ABS  = "path/Output_parallel_abs/analysis"
ABS_PEAKS       = [1, 5, 10]             # TIS peak fields simulated (V/m); must match the abs_peak_<P> folder names
ABS_BASELINE_REFERENCE_PEAK = 5.0        # abs_peak whose TIS waveform is used to phase the baseline spikes
ABS_REP_PEAK    = 10.0                   # peak used for the representative-trace figures
ABS_EXCLUDE_CELL_IDS = ["L6_TPC_L4_cADpyr231_3"]   # same 39 cells as the relative study
ABS_THRESHOLDS_CSV = None                # e.g. "path/thresholds_freq2_2020.csv" (columns cell_id [= Cell_<N> number], myelin, amp_threshold, freq2_Hz)
ABS_THRESHOLD_FREQ2_HZ = 2020.0
ABS_THRESHOLD_MYELIN = True

# input format and provenance checks
VOLTAGE_FORMAT_PREFERENCE = "npy"        # "npy" or "csv": copy used when a recording exists in both formats
MAX_FIELD_AXON_ANGLE_DEG  = 2.5          # provenance check: larger measured angles are flagged (not excluded)
AMP_CHECK_REL_TOL         = 0.01         # provenance check: relative tolerance of the per-carrier amplitude
STIM_SHIFT_MS             = 3.0          # stimulus onset inside the simulation; spike phase is read at t - shift
WAVE_MIN_DURATION_FRAC    = 0.99         # a stimulus waveform shorter than this x total_time_ms is rejected

# stages to run (CLI flags override)
RUN_SELECTION, RUN_BUILD_H5, RUN_SPECTRAL, RUN_MERGE, RUN_EXTENDED = True, True, True, True, True

# stage 5
MAKE_MERGED_XLSX  = True                 # also write merged_results.xlsx (one sheet per CSV)
INCLUDE_PSD_SHEETS = True                # the three wide linear-PSD tables (large) as sheets

# Configuration: stages 1-3 (select, store, build H5)
MULTIPLIERS = [0.0, 0.25, 0.5, 0.8, 1.0]             # 0.0 = baseline; 1.2 and 1.5 not analysed
BASELINE_REFERENCE_MULTIPLIER = 1.0              # TIS waveform used to phase baseline spikes

SAMPLING_RATE_HZ_DEFAULT = 100000.0
MAX_SELECTION_ERROR_HZ = None     # None = keep the best combo whatever its error

MAKE_SPECTROGRAMS = True
MAKE_SPECTROGRAM_PNGS = False
PNG_DPI = 150
SPEC_FREQ_MIN_HZ = 0.0
SPEC_FREQ_MAX_HZ = 100.0
SPEC_NPERSEG = 20000
SPEC_NOVERLAP_FRAC = 0.95
SPEC_WINDOW = "hann"
SPEC_DB_FLOOR = -120.0
MAKE_DESPIKED_SPECTROGRAM = True

VOLTAGE_TIME_COL_CANDIDATES = ["time_ms", "t_ms", "time"]
VOLTAGE_VM_COL_CANDIDATES = ["soma_mV", "vm_mV", "soma_voltage", "vm"]
STIMWAVE_TIME_COL_CANDIDATES = ["time_ms", "t_ms", "time"]
STIMWAVE_AMP_COL_CANDIDATES = ["amplitude", "amp", "stim_amplitude"]


# Cell_N folder -> cell name / type (Cell_1..Cell_41)
CELL_IDS = [
    "L1_NGC-DA_bNAC219_1",  "L1_NGC-DA_bNAC219_2",  "L1_NGC-DA_bNAC219_3",
    "L1_NGC-DA_bNAC219_4",  "L1_NGC-DA_bNAC219_5",
    "L23_PC_cADpyr229_1",   "L23_PC_cADpyr229_2",   "L23_PC_cADpyr229_3",
    "L23_PC_cADpyr229_4",   "L23_PC_cADpyr229_5",
    "L4_LBC_cACint209_1",   "L4_LBC_cACint209_2",   "L4_LBC_cACint209_3",
    "L4_LBC_cACint209_4",   "L4_LBC_cACint209_5",
    "L5_TTPC2_cADpyr232_1", "L5_TTPC2_cADpyr232_2", "L5_TTPC2_cADpyr232_3",
    "L5_TTPC2_cADpyr232_4", "L5_TTPC2_cADpyr232_5",
    "L6_TPC_L4_cADpyr231_1", "L6_TPC_L4_cADpyr231_2", "L6_TPC_L4_cADpyr231_3",
    "L6_TPC_L4_cADpyr231_4", "L6_TPC_L4_cADpyr231_5",
    "L23_ChC_cACint209_1",  "L23_ChC_cACint209_2",  "L23_ChC_cACint209_3",
    "L23_ChC_cACint209_4",  "L23_ChC_cACint209_5",
    "L23_LBC_bNAC219_1",
    "L23_LBC_cNAC187_1",    "L23_LBC_cNAC187_2",    "L23_LBC_cNAC187_3",
    "L23_LBC_cNAC187_4",    "L23_LBC_cNAC187_5",
    "L5_TTPC1_cADpyr232_1", "L5_TTPC1_cADpyr232_2", "L5_TTPC1_cADpyr232_3",
    "L5_TTPC1_cADpyr232_4", "L5_TTPC1_cADpyr232_5",
]
CELL_TYPES = {
    "L1_NGC-DA": range(0, 5),   "L23_PC": range(5, 10),   "L4_LBC": range(10, 15),
    "L5_TTPC2": range(15, 20),  "L6_TPC_L4": range(20, 25), "L23_ChC": range(25, 30),
    "L23_LBC": range(30, 36),   "L5_TTPC1": range(36, 41),
}
IDX_TO_TYPE = {i: ct for ct, rng in CELL_TYPES.items() for i in rng}


# Configuration: stage 4 (spectral and subthreshold analysis)
# units / columns
TIME_UNIT_IS_MS = True                      # voltage/stimwave time columns are in ms
VOLTAGE_UNIT    = "mV"
VOLT_TIME_COLS  = ["time_ms", "t_ms", "time"]
VOLT_VM_COLS    = ["soma_mV", "vm_mV", "soma_voltage", "vm"]
WAVE_TIME_COLS  = ["time_ms", "t_ms", "time"]
WAVE_AMP_COLS   = ["amplitude", "amp", "stim_amplitude"]

# design
BEAT_HZ         = 20.0
BASELINE_LABEL, HFS_LABEL, TIS_LABEL = "baseline", "nonTIS", "TIS"
CONDITIONS      = [BASELINE_LABEL, HFS_LABEL, TIS_LABEL]
COND_NAME       = {BASELINE_LABEL: "Baseline", HFS_LABEL: "HFS", TIS_LABEL: "TIS"}
AMPLITUDE_ORDER = [0.25, 0.5, 0.8, 1.0]                      # stimulation multipliers (0 = baseline)
#CELLTYPE_ORDER  = ["L1_NGC-DA", "L23_ChC", "L23_LBC", "L23_PC",
#                   "L4_LBC", "L5_TTPC", "L6_TPC_L4"]            # L5_TTPC = L5_TTPC1 + L5_TTPC2 merged
CELLTYPE_ORDER = ["L1_NGC-DA", "L23_ChC", "L23_LBC", "L23_PC",
                  "L4_LBC", "L5_TTPC1", "L5_TTPC2", "L6_TPC_L4"]
# cell exclusion / cell-type merging (applied after the manifest is read)
# Excluded cells are dropped from all conditions and regimes. An id matches the cell_id string or its trailing
# integer (e.g. "L5_TTPC1_31" -> 31). L6_TPC_L4_cADpyr231_3: activation threshold ~3323 V/m, ~10x the other
# L6 TPC cells (255-320 V/m).
EXCLUDE_CELL_IDS = ["L6_TPC_L4_cADpyr231_3"]
# cell_type -> merged cell_type (after exclusion)
#MERGE_CELL_TYPES = {"L5_TTPC1": "L5_TTPC", "L5_TTPC2": "L5_TTPC"}
MERGE_CELL_TYPES = {}
REGIME_TARGETS  = {1: [1, 5, 10, 20, 40, 60], 5: [5, 10, 15, 20, 40, 60], 10: [10, 20, 30, 40, 60], 30: [20, 30, 40, 60]}
# The DC bin is excluded from every target band (band_mean); this only affects f0 <= TARGET_HALF_BW_HZ (1 Hz regime).
EXCLUDE_DC_FROM_BANDS = True

# stimulation timing / analysis intervals
# onset/offset = first/last sample of the stimulus above WAVE_REL_THRESHOLD*max|amp|, unless STIM_* are set (s)
STIM_FROM_WAVEFORM   = True
WAVE_REL_THRESHOLD   = 0.01
STIM_ONSET_S         = None
STIM_OFFSET_S        = None
TRANSIENT_S          = 1.0        # excluded after onset; steady state = [onset+TRANSIENT_S, offset]
# used only when no timing is available (seconds):
FALLBACK_STEADY_START_S = 1.0
FALLBACK_STEADY_END_S   = None    # None = end of recording
MIN_STEADY_WINDOWS      = 2       # steady interval must fit >= this many PSD windows

# spikes
SPIKE_REFRACTORY_MS  = 0.0        # 0 = no merging: every upward crossing counts as one spike


RATE_SMOOTH_MS       = 25.0       # Gaussian sigma, instantaneous-rate display only
# Beat phase for vector strength:
#   "hilbert"         : double-Hilbert instantaneous envelope phase, as in spike_phase_data.h5 (used for the paper).
#                       Not uniform in time for a rectified beat envelope, which biases vector strength upward.
#   "fixed_frequency" : phase = 2*pi*f_beat*t + psi, psi = phase of the envelope's fundamental in the stimulus
#                       waveform. Uniform in time, so random spikes give vector strength ~ 0.
PHASE_METHOD         = "hilbert"

# spectral estimation (identical for baseline, HFS and TIS)
PSD_FS_HZ    = 1000.0             # signals are band-limited/resampled to this rate first
PSD_METHOD   = "multitaper"       # "multitaper" (DPSS, sliding windows averaged) or "welch"
PSD_WINDOW_S = 2.0
PSD_OVERLAP  = 0.5
MT_NW        = 2.0                # time-half-bandwidth product; half-bandwidth W = NW/window = 1 Hz
MT_K         = 3                  # tapers
FREQ_RANGE   = (0.0, 80.0)
TARGET_HALF_BW_HZ = 1.0           # band = f0 +/- this; must be >= resolution/2 (checked and reported)
EPS          = 1e-12              # added to linear power before log10 (reported in QC)
SPEC_WINDOW_S, SPEC_HOP_S = 1.0, 0.25
SPEC_EDGE_S  = 0.25               # frames closer than this to the recording edges are NaN
SMOOTH_FRAMES = 3                 # identical smoothing for the power-over-time figure
DOMINANT_RANGE_HZ = (3.0, 45.0)

# signals
SIGNALS         = ["vm_raw", "vm_despiked", "spike_rate"]
SIGNAL_LABEL    = {"vm_raw": "raw Vm", "vm_despiked": "spike-removed Vm", "spike_rate": "spike-train rate"}
PRIMARY_SIGNAL  = "vm_despiked"
HEATMAP_SIGNALS = ["vm_despiked", "spike_rate"]
FIG_SIGNALS     = ["vm_despiked", "vm_raw", "spike_rate"]   # signals for Figs 3-5, 7

# subthreshold Vm modulation depth (mV) at the beat
MAKE_MODULATION_DEPTH   = True
MD_HALF_BW_HZ           = TARGET_HALF_BW_HZ   # band for the 20 Hz amplitude; +/-1 Hz recovers a pure tone to <1% (multitaper, W = 1 Hz)
SUBTHRESHOLD_MAX_MULT   = 0.8                 # multipliers <= this are "below threshold amplitude"; larger ones are reference
MD_MAX_REMOVED_FRACTION = 0.25                # flag records with more than this fraction of the trace blanked by despiking

# beat-cycle metrics (stage 4, tables/spike_cycle_metrics.csv)
MAKE_CYCLE_METRICS     = True
ISI_BEAT_TOL_MS        = 5.0      # an ISI counts as a "beat multiple" if within this of k x beat period (chance = 2*tol/period)
SPIKEFREE_GUARD_CYCLES = 1        # a beat cycle is "spike-free" if it and this many preceding cycles contain no spike
SPIKEFREE_MIN_CYCLES   = 20       # fewer spike-free cycles than this -> no spike-free amplitude for the recording
BUILDUP_EDGES_S        = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]   # windows after stimulation onset for the build-up of locking

# stage 6: extended analyses (read merged_records.csv only)
EXT_REPORT_MAX_MULT   = 1.0       # amplitudes reported (0.25, 0.5, 0.8 below threshold + 1.0 as reference)
EXT_FIT_MAX_MULT      = 1.0       # amplitudes used for the sigmoid fit of PLV vs field (PLV falls again above
                                  # threshold in many cells)
EXT_EXCLUDE_TARGET_FR = [1]       # regimes left out of stage 6 ([] = keep all)
TIS_PEAK_PER_AMP      = 2.0       # peak total field / Amp_ folder value: TIS = two carriers of amplitude Amp each
HFS_PEAK_PER_AMP      = float(np.sqrt(2.0))   # HFS is RMS-matched: one carrier of amplitude sqrt(2) x Amp
MATCHED_FIELDS_VM     = [50, 100, 150, 200, 250]   # absolute TIS peak fields (V/m) for the cross-cell-type comparison
MATCHED_MIN_CELLS     = 3         # a cell-type mean at a matched field is reported with at least this many cells
ONSET_PLV             = 0.5       # locking-onset criterion
LOW_LOCKED_RATE_HZ    = 1.0       # "almost no locked spiking": rate x PLV below this
N_BOOT                = 2000      # bootstrap resamples (cells) for the onset-field CI

# statistics
AGG_ORIENTATION_FOR_STATS = True  # unit of analysis = cell (mean over orientations)
MIN_N_TEST = 6                    # two-sided Wilcoxon cannot reach p<0.05 with n<6
ALPHA      = 0.05

# representative figures
REP_CELL_TYPE, REP_CELL_ID, REP_MULTIPLIER = None, None, 1.0     # None = first complete set
REP_WINDOW_LEN_S, REP_WINDOW_OFFSET_S = 1.0, 1.0                 # window starts this long after steady start

# plotting
FIG_FORMATS = ("png", "svg")
DPI = 300
COLORS = {BASELINE_LABEL: "#4d4d4d", HFS_LABEL: "#0072B2", TIS_LABEL: "#D55E00"}
CELLTYPE_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
DIVERGING_CMAP = "RdBu_r"
SHOW_INDIVIDUAL_MAX = 80          # draw individual curves when there are at most this many
BAND_STAT = "ci"                  # "ci" (mean +/- 95% CI) or "iqr" (median + IQR)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})


# derived paths (re-derived in run_all() when OUTPUT_DIR is overridden)
MANIFEST_CSV = os.path.join(OUTPUT_DIR, "selected_data_manifest.csv")
SPIKE_SUMMARY_CSV = os.path.join(OUTPUT_DIR, "spike_phase_summary.csv")
SPECTRAL_DIR = os.path.join(OUTPUT_DIR, SPECTRAL_SUBDIR)
MERGED_DIR = os.path.join(OUTPUT_DIR, MERGED_SUBDIR)
EXTENDED_DIR = os.path.join(OUTPUT_DIR, EXTENDED_SUBDIR)


def _derive_paths():
    global MANIFEST_CSV, SPIKE_SUMMARY_CSV, SPECTRAL_DIR, MERGED_DIR, EXTENDED_DIR
    EXTENDED_DIR = os.path.join(OUTPUT_DIR, EXTENDED_SUBDIR)
    MANIFEST_CSV = os.path.join(OUTPUT_DIR, "selected_data_manifest.csv")
    SPIKE_SUMMARY_CSV = os.path.join(OUTPUT_DIR, "spike_phase_summary.csv")
    SPECTRAL_DIR = os.path.join(OUTPUT_DIR, SPECTRAL_SUBDIR)
    MERGED_DIR = os.path.join(OUTPUT_DIR, MERGED_SUBDIR)



# Stages 1-3 (select, store, build H5)
_REL_DEFAULTS = dict(MULTIPLIERS=list(MULTIPLIERS), BASELINE_REFERENCE_MULTIPLIER=BASELINE_REFERENCE_MULTIPLIER,
                     EXCLUDE_CELL_IDS=list(EXCLUDE_CELL_IDS), SUBTHRESHOLD_MAX_MULT=SUBTHRESHOLD_MAX_MULT,
                     EXT_REPORT_MAX_MULT=EXT_REPORT_MAX_MULT, EXT_FIT_MAX_MULT=EXT_FIT_MAX_MULT,
                     MATCHED_FIELDS_VM=list(MATCHED_FIELDS_VM), REP_MULTIPLIER=REP_MULTIPLIER, OUTPUT_DIR=OUTPUT_DIR)


def apply_study(study, abs_peaks=None):
    """Set the study-dependent settings (called before `cfg` is built, and again by run_all)."""
    global STUDY, MULTIPLIERS, BASELINE_REFERENCE_MULTIPLIER, EXCLUDE_CELL_IDS, SUBTHRESHOLD_MAX_MULT
    global EXT_REPORT_MAX_MULT, EXT_FIT_MAX_MULT, MATCHED_FIELDS_VM, REP_MULTIPLIER, OUTPUT_DIR
    if study not in ("relative", "abs"):
        raise SystemExit(f"STUDY must be 'relative' or 'abs', got {study!r}")
    STUDY = study
    if study == "abs":
        peaks = sorted(float(p) for p in (abs_peaks or ABS_PEAKS))
        MULTIPLIERS = [0.0] + peaks                       # in abs mode the 'multiplier' IS the TIS peak field (V/m)
        BASELINE_REFERENCE_MULTIPLIER = ABS_BASELINE_REFERENCE_PEAK if ABS_BASELINE_REFERENCE_PEAK in peaks else peaks[len(peaks) // 2]
        EXCLUDE_CELL_IDS = list(ABS_EXCLUDE_CELL_IDS)
        SUBTHRESHOLD_MAX_MULT = EXT_REPORT_MAX_MULT = EXT_FIT_MAX_MULT = float("inf")   # every simulated field is reported
        MATCHED_FIELDS_VM = list(peaks)
        REP_MULTIPLIER = ABS_REP_PEAK if ABS_REP_PEAK in peaks else peaks[-1]
        OUTPUT_DIR = OUTPUT_DIR_ABS
    else:
        MULTIPLIERS = list(_REL_DEFAULTS["MULTIPLIERS"])
        BASELINE_REFERENCE_MULTIPLIER = _REL_DEFAULTS["BASELINE_REFERENCE_MULTIPLIER"]
        EXCLUDE_CELL_IDS = list(_REL_DEFAULTS["EXCLUDE_CELL_IDS"])
        SUBTHRESHOLD_MAX_MULT = _REL_DEFAULTS["SUBTHRESHOLD_MAX_MULT"]
        EXT_REPORT_MAX_MULT = _REL_DEFAULTS["EXT_REPORT_MAX_MULT"]
        EXT_FIT_MAX_MULT = _REL_DEFAULTS["EXT_FIT_MAX_MULT"]
        MATCHED_FIELDS_VM = list(_REL_DEFAULTS["MATCHED_FIELDS_VM"])
        REP_MULTIPLIER = _REL_DEFAULTS["REP_MULTIPLIER"]
        OUTPUT_DIR = _REL_DEFAULTS["OUTPUT_DIR"]
    _derive_paths()


def amp_lab(m):
    return f"x{float(m):g}" if STUDY != "abs" else f"{float(m):g} V/m"


def amp_axis(relative_label="Amplitude multiplier"):
    return relative_label if STUDY != "abs" else "TIS peak field (V/m)"


def _amp_rule():
    if STUDY == "abs":
        return "all simulated absolute fields (TIS peak, V/m) - treated as below threshold amplitude"
    return f"multiplier <= {EXT_REPORT_MAX_MULT:g} (below threshold amplitude: <= {SUBTHRESHOLD_MAX_MULT:g})"


_EXC_INH_RE = re.compile(r"^exc_([\d.]+)_inh_([\d.]+)_from_best_params$", re.IGNORECASE)
_LOG = logging.getLogger("tis_final_pipeline")


# Small helpers
def _init_logger(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    _LOG.setLevel(logging.DEBUG)
    if not _LOG.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
        fh = logging.FileHandler(os.path.join(out_dir, "pipeline.log"), mode="a")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(fmt)
        _LOG.addHandler(fh)
        _LOG.addHandler(ch)


def _cell_num(cell_folder):
    m = re.search(r"(\d+)\s*$", str(cell_folder))
    return int(m.group(1)) if m else -1


def _orient(x):
    """int orientation, or None if missing / NaN."""
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        return int(x)
    except (TypeError, ValueError):
        return None


def _match_multiplier(value, multipliers):
    for m in multipliers:
        if abs(value - m) < 1e-6:
            return round(float(m), 4)
    return None


def _pick_column(columns, candidates, kind, path):
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"No expected column in {kind} file {path}. "
                     f"Looked for {candidates}, found {list(columns)}")


def run_parallel(fn, items, n_jobs, label):
    """Ordered thread-pool map with a simple progress line."""
    results = []
    n = len(items)
    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ex:
        for i, r in enumerate(ex.map(fn, items), start=1):
            results.append(r)
            if i % 50 == 0 or i == n:
                print(f"  {label}: {i}/{n}", end="\r")
    print()
    return results


# Tree scan + path parsing
def scan_tree(root, keep_top=None):
    """One walk of the tree. Returns (voltage_files, stimwave_files); each is
    a list of (full_path, parts_relative_to_root)."""
    volt, wave = [], []
    for dirpath, _dirs, files in os.walk(root):
        if keep_top is not None and dirpath == root:          # only descend into the wanted top-level folders
            _dirs[:] = [d for d in _dirs if keep_top(d)]
        rel = os.path.relpath(dirpath, root)
        parts = () if rel == "." else Path(rel).parts
        in_wave = any(p.lower().startswith("stimwaves_orient") for p in parts)
        in_data = "Data" in parts                               # Simulation_TIS_parallel.py NumPy traces
        for fn in files:
            if fn.endswith("soma_voltage.csv") or (in_data and is_npy_voltage(fn)):
                volt.append((os.path.join(dirpath, fn), parts))
            elif in_wave and fn.lower().endswith(".csv"):
                wave.append((os.path.join(dirpath, fn), parts))
    return volt, wave


def _parse_common(parts, multipliers):
    """Fields shared by voltage and stimwave paths. Returns (dict, None) or
    (None, reason)."""
    def first(prefix):
        return next((p for p in parts if p.startswith(prefix)), None)

    mult_s, abs_s, fr_s, cell_s = first("multiplier_"), first("abs_peak_"), first("target_fr_"), first("Cell_")
    if (mult_s is None and abs_s is None) or fr_s is None or cell_s is None:
        return None, "unparseable_path"
    is_abs = abs_s is not None
    try:
        mult = float((abs_s if is_abs else mult_s).rsplit("_", 1)[-1])
        fr = float(fr_s.rsplit("_", 1)[-1])
    except ValueError:
        return None, "unparseable_path"
    # abs study = abs_peak_<P> folders (multiplier := P in V/m) + the multiplier_0 baselines; a relative
    # multiplier_1.00 is not read as 1 V/m, and abs_peak folders are ignored in the relative study.
    if STUDY == "abs":
        if not is_abs and mult > 1e-9:
            return None, "relative_multiplier_ignored_in_abs_study"
        if is_abs and mult <= 1e-9:
            return None, "abs_peak_not_positive"
    elif is_abs:
        return None, "abs_peak_folder_ignored_in_relative_study"

    m = _match_multiplier(mult, multipliers)
    if m is None:
        return None, "multiplier_not_requested"

    cell_num = _cell_num(cell_s)
    if cell_num < 1 or cell_num > len(CELL_IDS):
        return None, "unknown_cell"

    exc_inh = exc = inh = None
    for p in parts:
        mm = _EXC_INH_RE.match(p)
        if mm:
            exc_inh, exc, inh = p, float(mm.group(1)), float(mm.group(2))
            break
    if exc_inh is None:
        return None, "no_exc_inh_folder"

    amp_s = first("Amp_")
    stim_amp = None
    if amp_s:
        try:
            stim_amp = float(amp_s.rsplit("_", 1)[-1])
        except ValueError:
            pass

    orientation = None
    for p in parts:
        mo = re.search(r"orient(\d+)\s*$", p, flags=re.IGNORECASE)
        if mo:
            orientation = int(mo.group(1))
            break

    idx = cell_num - 1
    return dict(cell_folder=cell_s, cell_idx=idx, cell_id=CELL_IDS[idx],
                cell_type=IDX_TO_TYPE.get(idx, "unknown"), multiplier=m,
                target_fr_hz=fr, stim_amp=stim_amp, exc=exc, inh=inh,
                exc_inh=exc_inh, orientation=orientation), None


MULT_LIST = list(MULTIPLIERS)   # rebound in run() when the multipliers are overridden


def _top_is_zero_multiplier(d):
    if not d.startswith("multiplier_"):
        return False
    try:
        return abs(float(d.rsplit("_", 1)[-1])) < 1e-9
    except ValueError:
        return False


def parse_voltage_file(path, parts):
    common, reason = _parse_common(parts, MULT_LIST)
    if common is None:
        return None, reason
    # Amp_0 folders are only legitimate baselines inside multiplier_0.
    if common["multiplier"] > 1e-9 and (common["stim_amp"] is None or abs(common["stim_amp"]) < 1e-6):
        return None, "amp0_folder_under_nonzero_multiplier"
    data_dir = "Data" if path.endswith(".npy") else "AllData"           # NumPy traces live under Data/orient<k>
    if data_dir not in parts or parts.index(data_dir) == 0:
        return None, f"no_{data_dir}_folder"
    common["condition"] = parts[parts.index(data_dir) - 1]
    common["voltage_format"] = "npy" if path.endswith(".npy") else "csv"
    common["path"] = path
    return common, None


# Voltage loading + spikes
_VOLT_COLS = set(VOLTAGE_TIME_COL_CANDIDATES + VOLTAGE_VM_COL_CANDIDATES)
_NPY_SOMA_RE = re.compile(r"^soma_v_amp_(.+)\.npy$")


def is_npy_voltage(fn):
    """Soma trace written by Simulation_TIS_parallel.py (Data/orient<k>/soma_v_amp_<a>.npy)."""
    return bool(_NPY_SOMA_RE.match(os.path.basename(fn)))


def load_trace(path):
    """(time_ms, vm_mV) as float64 for either trace format. .npy soma traces are paired with the
    time_ms_amp_<a>.npy file in the same folder."""
    if path.endswith(".npy"):
        d, fn = os.path.split(path)
        tpath = os.path.join(d, "time_ms_amp_" + _NPY_SOMA_RE.match(fn).group(1) + ".npy")
        if not os.path.isfile(tpath):
            raise FileNotFoundError(f"time file missing for {path} (expected {tpath})")
        v = np.asarray(np.load(path), np.float64).ravel()
        t = np.asarray(np.load(tpath), np.float64).ravel()
        if len(t) != len(v):
            raise ValueError(f"time ({len(t)}) and voltage ({len(v)}) lengths differ in {path}")
        return t, v
    df = pd.read_csv(path, usecols=lambda c: c in _VOLT_COLS)
    tcol = _pick_column(df.columns, VOLTAGE_TIME_COL_CANDIDATES, "voltage", path)
    vcol = _pick_column(df.columns, VOLTAGE_VM_COL_CANDIDATES, "voltage", path)
    return df[tcol].to_numpy(np.float64), df[vcol].to_numpy(np.float64)


_WAVE_CSV_RE = re.compile(r"^stimulus_(TIS|nonTIS)_amp_(.+?)\.csv$")


def load_stimwave(path):
    """(time_ms, amplitude, header) of a StimWaves_orient<k>/stimulus_<cond>_amp_<a>.csv file.
    The NumPy copies written next to it (amp_<cond>_<a>.npy, time_ms_amp_<a>.npy) are used when present and
    readable; a waveform shorter than WAVE_MIN_DURATION_FRAC x the header's total_time_ms is rejected."""
    h = _read_stimwave_header(path)
    t = a = None
    m = _WAVE_CSV_RE.match(os.path.basename(path))
    if m:
        d = os.path.dirname(path)
        pa, pt = os.path.join(d, f"amp_{m.group(1)}_{m.group(2)}.npy"), os.path.join(d, f"time_ms_amp_{m.group(2)}.npy")
        if os.path.isfile(pa) and os.path.isfile(pt):
            try:
                t, a = np.asarray(np.load(pt), np.float64).ravel(), np.asarray(np.load(pa), np.float64).ravel()
                if len(t) != len(a):
                    t = a = None
            except Exception:
                t = a = None
    if t is None:
        df = pd.read_csv(path, comment="#", usecols=lambda c: c in set(STIMWAVE_TIME_COL_CANDIDATES + STIMWAVE_AMP_COL_CANDIDATES))
        t = df[_pick_column(df.columns, STIMWAVE_TIME_COL_CANDIDATES, "stimwave", path)].to_numpy(np.float64)
        a = df[_pick_column(df.columns, STIMWAVE_AMP_COL_CANDIDATES, "stimwave", path)].to_numpy(np.float64)
    tot = h.get("total_time_ms")
    if tot is not None and len(t) > 1:
        try:
            tot = float(tot)
        except ValueError:
            tot = None
        if tot and (t[-1] - t[0]) < WAVE_MIN_DURATION_FRAC * tot - 1.0:
            raise ValueError(f"stimulus waveform covers {t[-1] - t[0]:.0f} ms of {tot:.0f} ms (truncated?): {path}")
    return t, a, h


def s1_load_voltage(path):
    return load_trace(path)


def detect_spike_indices(vm, thresh):
    return np.where((vm[:-1] < thresh) & (vm[1:] >= thresh))[0] + 1


def _firing_rate_one(args):
    path, thresh = args
    try:
        t, v = s1_load_voltage(path)
        if len(t) < 20:
            raise ValueError("trace shorter than 20 samples")
        dur = (t[-1] - t[0]) / 1000.0
        if dur <= 0:
            raise ValueError("non-positive duration")
        n = len(detect_spike_indices(v, thresh))
        return n / dur, n, ""
    except Exception as exc:
        return np.nan, np.nan, f"{type(exc).__name__}: {exc}"


# Stages 1-2: select and store the data
REC_KEY = ["cell_folder", "target_fr_hz", "multiplier", "exc_inh", "condition", "orientation"]
PROV_COLS = ["prov_found", "amp_per_carrier", "field_axon_angle_deg", "n_conditions_in_process", "sim_seed",
             "amp_threshold_per_carrier", "amp_mode", "thresholds_csv_used",
             "flag_field_angle", "flag_multi_condition_process", "flag_amplitude_mismatch"]


def dedupe_voltage_formats(df, out):
    """One row per recording when the same run is present as both .npy (Data/) and .csv (AllData/)."""
    if "voltage_format" not in df or df["voltage_format"].nunique() < 2:
        return df
    k = df[REC_KEY].astype(str).agg("|".join, axis=1)
    pref = (df["voltage_format"] != VOLTAGE_FORMAT_PREFERENCE).astype(int)
    order = np.lexsort((df["path"].to_numpy(), pref.to_numpy()))
    keep = ~k.iloc[order].duplicated(keep="first")
    keep_idx = df.index[order][keep.to_numpy()]
    dropped = df.drop(index=keep_idx)
    dropped.assign(reason=f"same recording also present as .{VOLTAGE_FORMAT_PREFERENCE}").to_csv(
        os.path.join(out, "selection_duplicate_formats_report.csv"), index=False)
    _LOG.info(f"  {len(dropped)} recordings exist in both formats; the .{VOLTAGE_FORMAT_PREFERENCE} copy is used "
              f"(selection_duplicate_formats_report.csv).")
    return df.loc[sorted(keep_idx)].reset_index(drop=True)


@lru_cache(maxsize=None)
def _read_json(path):
    import json
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _condition_provenance(path, condition, orientation):
    """provenance_<cond>_amp_<a>_orient<k>.json written by Simulation_TIS_parallel.py next to Data/."""
    parts = Path(path).parts
    data_dir = "Data" if path.endswith(".npy") else "AllData"
    if data_dir not in parts:
        return None
    cond_dir = Path(*parts[:parts.index(data_dir)])
    o = _orient(orientation)
    hits = sorted(cond_dir.glob(f"provenance_{condition}_amp_*_orient{o if o is not None else '*'}.json"))
    return _read_json(str(hits[0])) if hits else None


def _wrapper_provenance(path, cell_folder):
    """amplitude_provenance_cell<N>_<myelin>.json written by run_simulation_parallel.py in target_fr_<f>/."""
    p = Path(path).parent
    while p.name and not p.name.startswith("target_fr_"):
        if p.parent == p:
            return None
        p = p.parent
    if not p.name:
        return None
    want = "myelinated" if ABS_THRESHOLD_MYELIN else "unmyelinated"
    hits = sorted(p.glob(f"amplitude_provenance_cell{_cell_num(cell_folder)}_*.json"))
    hits = [h for h in hits if h.stem.endswith("_" + want)] or hits
    return _read_json(str(hits[0])) if hits else None


def attach_provenance(sel, cfg):
    """Provenance columns and flags (no recording is dropped). Report: selection_provenance_report.csv."""
    study = getattr(cfg, "study", "relative")
    rows = []
    for r in sel.itertuples(index=False):
        cp = _condition_provenance(r.path, r.condition, r.orientation) or {}
        wp = _wrapper_provenance(r.path, r.cell_folder) or {}
        conds = cp.get("conditions_in_this_process")
        rows.append(dict(
            prov_found=bool(cp) or bool(wp),
            amp_per_carrier=cp.get("amp_per_carrier", wp.get("final_amp_per_carrier", np.nan)),
            field_axon_angle_deg=cp.get("field_axon_angle_deg", np.nan),
            n_conditions_in_process=len(conds) if isinstance(conds, list) else np.nan,
            sim_seed=cp.get("seed", np.nan),
            amp_threshold_per_carrier=wp.get("amp_threshold_per_carrier", np.nan),
            amp_mode=wp.get("mode", ""), thresholds_csv_used=wp.get("thresholds_csv", "")))
    P = pd.DataFrame(rows, index=sel.index)
    for c in ("amp_per_carrier", "field_axon_angle_deg", "n_conditions_in_process", "sim_seed", "amp_threshold_per_carrier"):
        P[c] = pd.to_numeric(P[c], errors="coerce")
    sel = pd.concat([sel.drop(columns=[c for c in PROV_COLS if c in sel.columns]), P], axis=1)
    if not P.prov_found.any():
        _LOG.info("  no provenance JSON found (original-orientation runs): provenance columns left empty.")
        for c in ("flag_field_angle", "flag_multi_condition_process", "flag_amplitude_mismatch"):
            sel[c] = False
        return sel

    amp = sel.amp_per_carrier.fillna(sel.stim_amp.astype(float))
    m = sel.multiplier.astype(float)
    if study == "abs":
        expected = np.where(m > 1e-9, m / TIS_PEAK_PER_AMP, 0.0)
    else:
        expected = m * sel.amp_threshold_per_carrier
    expected = pd.Series(expected, index=sel.index, dtype=float)
    mis = np.where(expected > 0, (amp - expected).abs() > AMP_CHECK_REL_TOL * expected, amp.abs() > 1e-9)
    sel["flag_amplitude_mismatch"] = pd.Series(mis, index=sel.index) & amp.notna() & expected.notna()
    sel["flag_field_angle"] = sel.field_axon_angle_deg > MAX_FIELD_AXON_ANGLE_DEG
    sel["flag_multi_condition_process"] = sel.n_conditions_in_process > 1
    flags = ["flag_field_angle", "flag_multi_condition_process", "flag_amplitude_mismatch"]
    rep = sel.assign(expected_amp_per_carrier=expected, no_provenance=~sel.prov_found)
    rep = rep[rep[flags].any(axis=1) | rep.no_provenance]
    rep[["cell_id", "target_fr_hz", "multiplier", "condition", "group_condition", "orientation", "amp_per_carrier",
         "expected_amp_per_carrier", "amp_threshold_per_carrier", "field_axon_angle_deg", "n_conditions_in_process",
         "no_provenance"] + flags + ["path"]].to_csv(os.path.join(cfg.output_dir, "selection_provenance_report.csv"), index=False)
    ang = sel.field_axon_angle_deg
    _LOG.info(f"  provenance: {int(sel.prov_found.sum())}/{len(sel)} recordings; field-axon angle median {ang.median():.3f}, "
              f"max {ang.max():.3f} deg")
    for f, what in ((flags[0], f"field-to-axon angle > {MAX_FIELD_AXON_ANGLE_DEG:g} deg"),
                    (flags[1], "more than one condition in the same process (synaptic input may differ)"),
                    (flags[2], f"per-carrier amplitude differs > {100 * AMP_CHECK_REL_TOL:g}% from the expected value")):
        n = int(sel[f].sum())
        if n:
            _LOG.warning(f"  FLAG {n} recordings: {what} (kept; see selection_provenance_report.csv)")
    if (~sel.prov_found).any():
        _LOG.warning(f"  {int((~sel.prov_found).sum())} recordings have no provenance JSON (see selection_provenance_report.csv)")
    return sel


def select_data(volt_files, cfg):
    out = cfg.output_dir
    print("\n[Stage 1/3] Selecting the correct data ...")

    parsed, reasons = [], Counter()
    for path, parts in volt_files:
        meta, reason = parse_voltage_file(path, parts)
        if meta is None:
            reasons[reason] += 1
        else:
            parsed.append(meta)
    _LOG.info(f"  {len(volt_files)} voltage files found; {len(parsed)} usable.")
    for reason, n in reasons.most_common():
        _LOG.info(f"    skipped {n:>6}  {reason}")
    if not parsed:
        raise SystemExit("No usable voltage files found. Check --root_stim and the folder layout.")

    all_df = pd.DataFrame(parsed)
    _LOG.info(f"  conditions found: {sorted(all_df['condition'].unique())}")
    all_df = dedupe_voltage_formats(all_df, out)

    # baseline = multiplier 0: firing rate of every baseline file
    base = all_df[all_df["multiplier"] < 1e-9].copy()
    if base.empty:
        raise SystemExit("No multiplier_0 files found, so there is no baseline to select from.")
    if getattr(cfg, "study", "relative") == "abs":
        # baselines come from the relative study; only (cell, target_fr, exc/inh) combos also simulated at
        # absolute fields can be paired (same synaptic parameters), so the baseline is chosen among those
        stim_t = all_df[all_df["multiplier"] >= 1e-9]
        if stim_t.empty:
            raise SystemExit("No abs_peak_* voltage files could be parsed (check --root_abs, ABS_PEAKS and the folder names).")
        stim_triples = set(zip(stim_t["cell_folder"], stim_t["target_fr_hz"], stim_t["exc_inh"]))
        keep = [t in stim_triples for t in zip(base["cell_folder"], base["target_fr_hz"], base["exc_inh"])]
        n0 = len(base)
        base = base[keep].copy()
        _LOG.info(f"  ABS study: {len(base)}/{n0} baseline files belong to a (cell, target_fr, exc/inh) simulated at absolute fields "
                  f"({len(set(zip(base['cell_folder'], base['target_fr_hz'])))} cell x regime groups).")
        no_base = sorted({c for c, f, e in stim_triples} - set(base["cell_folder"]), key=_cell_num)
        if no_base:
            _LOG.warning("  Abs-field cells with NO matching baseline (same exc/inh): " + ", ".join(no_base))
        if base.empty:
            raise SystemExit("No baseline matches the abs_peak runs (exc/inh folders differ?).")
    print(f"  Computing firing rate of {len(base)} multiplier-0 (baseline) files ...")
    fr = run_parallel(_firing_rate_one, [(p, cfg.spike_thresh) for p in base["path"]],
                      cfg.n_jobs, "baseline firing rate")
    base["actual_firing_rate_hz"] = [r[0] for r in fr]
    base["n_spikes"] = [r[1] for r in fr]
    base["load_error"] = [r[2] for r in fr]
    n_bad = int((base["load_error"] != "").sum())
    if n_bad:
        _LOG.warning(f"  {n_bad} baseline file(s) could not be read; e.g. {base.loc[base['load_error'] != '', 'load_error'].iloc[0]}")
    base_ok = base.dropna(subset=["actual_firing_rate_hz"]).copy()
    base_ok["fr_error_hz"] = (base_ok["actual_firing_rate_hz"] - base_ok["target_fr_hz"]).abs()

    # pick the winning exc/inh combo per (cell, target_fr)
    keys = ["cell_folder", "target_fr_hz"]
    combo = (base_ok.groupby(keys + ["exc_inh"], as_index=False)
             .agg(combo_mean_error_hz=("fr_error_hz", "mean"),
                  mean_baseline_fr_hz=("actual_firing_rate_hz", "mean"),
                  n_baseline_files=("fr_error_hz", "size")))
    combo["n_variants"] = combo.groupby(keys)["exc_inh"].transform("count")
    combo["_cellnum"] = combo["cell_folder"].map(_cell_num)
    combo = combo.sort_values(["_cellnum", "target_fr_hz", "combo_mean_error_hz", "exc_inh"],
                              kind="stable").reset_index(drop=True)
    combo["_rank"] = combo.groupby(keys).cumcount()
    best = combo.groupby(keys)["combo_mean_error_hz"].transform("min")
    combo["_at_best"] = np.isclose(combo["combo_mean_error_hz"], best)
    combo["n_tied_at_best"] = combo.groupby(keys)["_at_best"].transform("sum")
    combo["kept"] = combo["_rank"] == 0
    combo["dropped_reason"] = np.where(combo["kept"], "", "worse baseline error than winner")
    if cfg.max_error_hz is not None:
        too_far = combo["kept"] & (combo["combo_mean_error_hz"] > cfg.max_error_hz)
        combo.loc[too_far, "kept"] = False
        combo.loc[too_far, "dropped_reason"] = f"best combo still > {cfg.max_error_hz} Hz from target"
    combo = combo.drop(columns=["_rank", "_at_best", "_cellnum"])
    combo.to_csv(os.path.join(out, "selection_candidates_report.csv"), index=False)

    winners = combo[combo["kept"]]
    n_groups = combo.groupby(keys).ngroups
    _LOG.info(f"  {n_groups} (cell, target_fr) groups with baseline data; "
              f"{len(winners)} selected; {int((combo['n_variants'] > 1).groupby([combo[k] for k in keys]).any().sum())} had >1 exc/inh candidate.")
    ties = winners[winners["n_tied_at_best"] > 1]
    if len(ties):
        _LOG.warning(f"  {len(ties)} group(s) had a tie for best combo (alphabetical exc_inh won); see selection_candidates_report.csv")
    amb = combo[combo["n_variants"] > 1]
    for (cf, fr_t), g in amb.groupby(keys, sort=False):
        print(f"    {cf} @ {fr_t:.0f} Hz: " + " | ".join(
            f"{'KEPT' if r.kept else 'drop'} {r.exc_inh} (err {r.combo_mean_error_hz:.2f} Hz)"
            for r in g.itertuples()))

    # keep every file (all multipliers) that used a winning combo
    win_keys = winners[keys + ["exc_inh"]]
    sel = all_df.merge(win_keys, on=keys + ["exc_inh"], how="inner")

    # baseline: one file per (cell, target_fr, exc_inh, orientation); prefer the TIS-run folder
    is_base = sel["multiplier"] < 1e-9
    b = sel[is_base].copy()
    b["_pref"] = (b["condition"] == "TIS").astype(int)
    b = b.sort_values(["_pref", "path"], ascending=[False, True], kind="stable")
    b = b.drop_duplicates(subset=keys + ["exc_inh", "orientation"], keep="first").drop(columns="_pref")
    sel = pd.concat([sel[~is_base], b], ignore_index=True)

    # attach the baseline firing rate already computed for multiplier-0 rows
    sel = sel.merge(base[["path", "actual_firing_rate_hz", "n_spikes"]], on="path", how="left")
    sel["group_condition"] = np.where(sel["multiplier"] < 1e-9, "baseline", sel["condition"])

    sel = attach_provenance(sel, cfg)                     # no-op columns (NaN) when no provenance JSON exists
    cols = ["cell_folder", "cell_id", "cell_type", "multiplier", "target_fr_hz", "stim_amp",
            "exc", "inh", "exc_inh", "condition", "group_condition", "orientation",
            "actual_firing_rate_hz", "n_spikes", "voltage_format"] + PROV_COLS + ["path"]
    sel["_cellnum"] = sel["cell_folder"].map(_cell_num)
    sel = sel.sort_values(["_cellnum", "target_fr_hz", "orientation", "multiplier", "group_condition"],
                          kind="stable").drop(columns="_cellnum")[cols].reset_index(drop=True)

    # reports: what was lost and what is missing
    stim_all = all_df[all_df["multiplier"] >= 1e-9]
    stim_sel_paths = set(sel["path"])
    lost = stim_all[~stim_all["path"].isin(stim_sel_paths)].copy()
    have_baseline = set(zip(winners["cell_folder"], winners["target_fr_hz"]))
    lost["reason"] = [
        "exc_inh differs from the selected baseline combo" if (c, f) in have_baseline
        else "no multiplier-0 baseline for this cell/target_fr"
        for c, f in zip(lost["cell_folder"], lost["target_fr_hz"])]
    lost_rep = (lost.groupby(["cell_folder", "target_fr_hz", "exc_inh", "reason"]).size()
                .reset_index(name="n_stim_files_dropped"))
    lost_rep.to_csv(os.path.join(out, "selection_dropped_stim_report.csv"), index=False)

    expected = []
    for cf, fr_t in sorted(have_baseline, key=lambda x: (_cell_num(x[0]), x[1])):
        for m in cfg.multipliers:
            labels = ["baseline"] if m < 1e-9 else ["TIS", "nonTIS"]
            for lab in labels:
                n = int(((sel["cell_folder"] == cf) & (sel["target_fr_hz"] == fr_t)
                         & np.isclose(sel["multiplier"], m) & (sel["group_condition"] == lab)).sum())
                if n == 0:
                    expected.append(dict(cell_folder=cf, target_fr_hz=fr_t, multiplier=m, condition=lab))
    pd.DataFrame(expected, columns=["cell_folder", "target_fr_hz", "multiplier", "condition"]).to_csv(
        os.path.join(out, "selection_missing_report.csv"), index=False)

    cells_tree = set(all_df["cell_folder"])
    cells_sel = set(sel["cell_folder"])
    _LOG.info(f"  Selected {len(sel)} files from {len(cells_sel)} cells "
              f"(tree has {len(cells_tree)} cells with usable voltage files).")
    if cells_tree - cells_sel:
        _LOG.warning("  Cells with NO selected data: "
                     + ", ".join(sorted(cells_tree - cells_sel, key=_cell_num)))
    _LOG.info(f"  Missing expected (cell, target_fr, multiplier, condition) entries: {len(expected)} "
              f"-> selection_missing_report.csv")
    _LOG.info(f"  Stimulation files dropped by the selection: {len(lost)} -> selection_dropped_stim_report.csv")

    manifest_path = os.path.join(out, "selected_data_manifest.csv")
    sel.to_csv(manifest_path, index=False)
    print(f"\n[Stage 2/3] Selected-data manifest -> {manifest_path}  ({len(sel)} rows)")
    return sel


# Stimulus waveform discovery + phase (same method as the validated pipeline)
def _read_stimwave_header(path):
    meta = {}
    with open(path, "r", newline="") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("#"):
                break
            line = line.lstrip("#").strip()
            if "," not in line:
                continue
            key, _, val = line.partition(",")
            meta[key.strip()] = val.strip().strip('"')
    return meta


def _wkey(cell_folder, multiplier, target_fr, exc_inh, orientation):
    return (cell_folder, round(float(multiplier), 4), float(target_fr), exc_inh, _orient(orientation))


def discover_waves(wave_files, manifest, cfg):
    """Index the TIS waveforms of the selected combos, keyed by
    (cell, multiplier, target_fr, exc_inh, orientation)."""
    triples = set(zip(manifest["cell_folder"], manifest["target_fr_hz"].astype(float), manifest["exc_inh"]))
    cands = []
    for path, parts in wave_files:
        common, _ = _parse_common(parts, cfg.multipliers)
        if common is None:
            continue
        if (common["cell_folder"], common["target_fr_hz"], common["exc_inh"]) in triples:
            cands.append((path, common))
    _LOG.info(f"  {len(cands)} stimulus-waveform files belong to the selected combos.")

    def _one(item):
        path, c = item
        try:
            h = _read_stimwave_header(path)
        except Exception:
            return None
        if h.get("condition") != "TIS":
            return None
        f1 = float(h["freq1_Hz"]) if "freq1_Hz" in h else None
        f2 = float(h["freq2_Hz"]) if "freq2_Hz" in h else None
        fs = float(h["sampling_rate_Hz"]) if "sampling_rate_Hz" in h else None
        key = _wkey(c["cell_folder"], c["multiplier"], c["target_fr_hz"], c["exc_inh"], c["orientation"])
        return key, dict(path=path, freq1_hz=f1, freq2_hz=f2, sampling_rate_hz=fs)

    lookup, n_dup = {}, 0
    for res in run_parallel(_one, cands, cfg.n_jobs, "reading waveform headers"):
        if res is None:
            continue
        key, meta = res
        if key in lookup:
            n_dup += 1
        lookup[key] = meta
    _LOG.info(f"  {len(lookup)} TIS waveforms indexed.")
    if n_dup:
        _LOG.warning(f"  {n_dup} waveform file(s) shared a key with another; the last one scanned was used.")
    return lookup


def s1_hilbert(x):
    n = len(x)
    nfast = sfft.next_fast_len(n)          # avoids slow / memory-heavy FFTs on awkward lengths
    return signal.hilbert(x) if nfast == n else signal.hilbert(x, N=nfast)[:n]


def compute_stimulus_phase(amp, f1, f2):
    """Double-Hilbert envelope phase for two carriers, direct Hilbert otherwise."""
    x = amp.astype(np.float64) - np.mean(amp)
    if f1 is not None and f2 is not None and abs(f2 - f1) > 1e-9:
        env = np.abs(s1_hilbert(x))
        env = env - np.mean(env)
        return np.angle(s1_hilbert(env))
    return np.angle(s1_hilbert(x))


@lru_cache(maxsize=8)
def _wave_phase_cached(path, f1, f2):
    if f1 is None or f2 is None:
        raise ValueError(f"freq1_Hz/freq2_Hz missing in stimwave header: {path}")
    t, amp, _ = load_stimwave(path)       # NumPy copy when present, truncation check
    flat = bool(np.ptp(amp) < 1e-12)       # an all-zero (no-stimulation) waveform has no phase
    return t, compute_stimulus_phase(amp, f1, f2), flat


def resolve_wave(rec, lookup, cfg):
    """Pick the TIS waveform used to phase this record. Returns (meta, multiplier_used)."""
    m0 = float(rec["multiplier"])
    if m0 > 1e-9:
        candidates = [m0]
    else:
        nonzero = sorted([m for m in cfg.multipliers if m > 1e-9],
                         key=lambda m: (abs(m - cfg.baseline_reference_multiplier), m))
        candidates = [0.0] + nonzero
    for m in candidates:
        meta = lookup.get(_wkey(rec["cell_folder"], m, rec["target_fr_hz"], rec["exc_inh"], rec["orientation"]))
        if meta is None:
            continue
        _, _, flat = _wave_phase_cached(meta["path"], meta["freq1_hz"], meta["freq2_hz"])
        if not flat:
            return meta, m
    raise ValueError(f"no usable TIS stimwave for {rec['cell_folder']} fr={rec['target_fr_hz']:.0f} "
                     f"mult={m0} {rec['exc_inh']} orient={_orient(rec['orientation'])}")


def phase_at_times(t_ms, phase, fs_hz, query_ms):
    if len(query_ms) == 0:
        return np.array([])
    query_ms = np.asarray(query_ms, float) - STIM_SHIFT_MS        # phase of the applied envelope
    if fs_hz:
        idx = np.round((query_ms - t_ms[0]) * fs_hz / 1000.0).astype(int)
    else:
        idx = np.searchsorted(t_ms, query_ms)
    return phase[np.clip(idx, 0, len(phase) - 1)]


def phase_stats(phases):
    if len(phases) == 0:
        return np.nan, np.nan
    mz = np.mean(np.exp(1j * phases))
    return float(np.abs(mz)), float(np.angle(mz) % (2 * np.pi))


def rayleigh_p(R, n):
    if n == 0 or np.isnan(R):
        return np.nan
    Z = n * R ** 2
    p = np.exp(-Z) * (1 + (2 * Z - Z ** 2) / (4 * n)
                      - (24 * Z - 132 * Z ** 2 + 76 * Z ** 3 - 9 * Z ** 4) / (288 * n ** 2))
    return float(np.clip(p, 0.0, 1.0))


# Spectrogram
def compute_spectrogram(vm, fs_hz, cfg):
    x = np.asarray(vm, dtype=np.float64)
    x = x - np.mean(x)
    nperseg = int(min(cfg.spec_nperseg, len(x)))
    if nperseg < 8:
        raise ValueError("trace too short for a spectrogram")
    noverlap = min(int(nperseg * cfg.spec_noverlap_frac), nperseg - 1)
    freqs, times, sxx = signal.spectrogram(x, fs=fs_hz, window=SPEC_WINDOW, nperseg=nperseg,
                                           noverlap=noverlap, scaling="density", mode="psd")
    mask = (freqs >= cfg.spec_fmin) & (freqs <= cfg.spec_fmax)
    floor = 10 ** (SPEC_DB_FLOOR / 10.0)
    return freqs[mask], times, 10 * np.log10(np.maximum(sxx[mask, :], floor)), nperseg


def despike_trace(t_ms, vm, spike_idx, pre_ms, post_ms):
    """Return a copy of vm with a short window around each spike blanked and
    linearly interpolated across, so the spectrogram computed from it
    reflects subthreshold membrane dynamics rather than spike waveforms.

    spike_idx are sample indices into vm/t_ms (as returned by
    detect_spike_indices). pre_ms / post_ms set how much is cut out before /
    after each threshold crossing; tune these to the actual spike width for
    these cell models if the default over- or under-trims.
    """
    vm = np.asarray(vm, dtype=np.float64)
    if len(spike_idx) == 0:
        return vm.copy()
    dt = np.median(np.diff(t_ms))
    if not (dt > 0):
        return vm.copy()
    pre_n = max(1, int(round(pre_ms / dt)))
    post_n = max(1, int(round(post_ms / dt)))

    mask = np.zeros(len(vm), dtype=bool)
    for idx in spike_idx:
        lo = max(0, int(idx) - pre_n)
        hi = min(len(vm), int(idx) + post_n + 1)
        mask[lo:hi] = True

    if not mask.any():
        return vm.copy()
    if mask.all():
        # pathological (e.g. extremely high firing rate): nothing left to
        # interpolate from, so fall back to the unmodified trace.
        return vm.copy()

    x = np.arange(len(vm))
    out = vm.copy()
    out[mask] = np.interp(x[mask], x[~mask], vm[~mask])
    return out


def plot_spectrogram_png(freqs, times, sxx_db, title, out_path, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pcm = ax.pcolormesh(times, freqs, sxx_db, shading="auto", cmap="viridis")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(cfg.spec_fmin, cfg.spec_fmax)
    ax.set_title(title, fontsize=9)
    fig.colorbar(pcm, ax=ax).set_label("Power (dB)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=PNG_DPI)
    plt.close(fig)


# Stage 3: per-record processing and H5 files
def _process_record(rec, cfg, lookup):
    res = dict(spike_status="ok", spike_error="", spec_status="skipped", spec_error="",
               spec_despiked_status="skipped", spec_despiked_error="")
    try:
        t_ms, vm = s1_load_voltage(rec["path"])
        if len(t_ms) < 20:
            raise ValueError("trace shorter than 20 samples")
        dur_s = (t_ms[-1] - t_ms[0]) / 1000.0
        if dur_s <= 0:
            raise ValueError("non-positive duration")
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        res.update(spike_status="FAILED", spike_error=err)
        if cfg.make_spectrograms:
            res.update(spec_status="FAILED", spec_error=err)
        if cfg.make_despiked_spectrogram:
            res.update(spec_despiked_status="FAILED", spec_despiked_error=err)
        return res

    spike_idx = detect_spike_indices(vm, cfg.spike_thresh)
    spike_times = t_ms[spike_idx]
    res.update(n_spikes=len(spike_times), firing_rate_hz=len(spike_times) / dur_s)

    try:
        meta, used_m = resolve_wave(rec, lookup, cfg)
        wt, wphase, _ = _wave_phase_cached(meta["path"], meta["freq1_hz"], meta["freq2_hz"])
        phases = phase_at_times(wt, wphase, meta["sampling_rate_hz"] or cfg.sampling_rate_hz, spike_times)
        R, pref = phase_stats(phases)
        res.update(phases=phases, phase_R=R, preferred_phase_rad=pref,
                   rayleigh_p=rayleigh_p(R, len(phases)), stimwave_path=meta["path"],
                   ref_multiplier_used=used_m)
    except Exception as exc:
        res.update(spike_status="FAILED", spike_error=f"{type(exc).__name__}: {exc}")

    dt = np.median(np.diff(t_ms))
    fs = 1000.0 / dt if dt > 0 else cfg.sampling_rate_hz

    if cfg.make_spectrograms:
        try:
            freqs, times, sxx_db, nper = compute_spectrogram(vm, fs, cfg)
            res.update(spec_status="ok", spec_freqs=freqs, spec_times=times, spec_db=sxx_db,
                       spec_fs=fs, spec_nperseg_eff=nper)
        except Exception as exc:
            res.update(spec_status="FAILED", spec_error=f"{type(exc).__name__}: {exc}")

    if cfg.make_despiked_spectrogram:
        try:
            vm_despiked = despike_trace(t_ms, vm, spike_idx, cfg.despike_pre_ms, cfg.despike_post_ms)
            freqs_d, times_d, sxx_db_d, nper_d = compute_spectrogram(vm_despiked, fs, cfg)
            res.update(spec_despiked_status="ok", spec_despiked_freqs=freqs_d, spec_despiked_times=times_d,
                       spec_despiked_db=sxx_db_d, spec_despiked_fs=fs, spec_despiked_nperseg_eff=nper_d,
                       n_spikes_removed=len(spike_idx))
        except Exception as exc:
            res.update(spec_despiked_status="FAILED", spec_despiked_error=f"{type(exc).__name__}: {exc}")
    return res


def assign_group_names(df):
    """H5 group names. Records that would share a name (e.g. two orientations) get a suffix."""
    base = [f"{r.cell_id}__{r.group_condition}__fr{int(round(r.target_fr_hz))}__mult{round(float(r.multiplier), 4)}"
            for r in df.itertuples()]
    df = df.copy()
    df["group_name"] = base
    dup = df.duplicated("group_name", keep=False)
    if dup.any():
        _LOG.warning(f"  {int(dup.sum())} records share a group name; adding __orient / __rep suffixes.")
        for name, g in df[dup].groupby("group_name"):
            g = g.sort_values(["orientation", "path"], kind="stable")
            orients = [_orient(o) for o in g["orientation"]]
            unique_orient = len(set(orients)) == len(orients) and None not in orients
            for j, (idx, o) in enumerate(zip(g.index, orients)):
                df.at[idx, "group_name"] = f"{name}__orient{o}" if unique_orient else f"{name}__rep{j}"
    return df


def build_h5(manifest, wave_lookup, cfg):
    out = cfg.output_dir
    print(f"\n[Stage 3/3] Building H5 files for {len(manifest)} selected records ...")
    df = assign_group_names(manifest)
    recs = df.to_dict("records")
    results = run_parallel(lambda r: _process_record(r, cfg, wave_lookup), recs, cfg.n_jobs, "processing")

    spike_h5 = os.path.join(out, "spike_phase_data.h5")
    spec_h5 = os.path.join(out, "spectrogram_data.h5")
    spec_despiked_h5 = os.path.join(out, "spectrogram_data_despiked.h5")
    png_dir = os.path.join(out, "spectrogram_plots")
    png_dir_despiked = os.path.join(out, "spectrogram_plots_despiked")
    if cfg.make_spectrograms and cfg.spectrogram_png:
        os.makedirs(png_dir, exist_ok=True)
    if cfg.make_despiked_spectrogram and cfg.spectrogram_png:
        os.makedirs(png_dir_despiked, exist_ok=True)

    summary, coverage = [], []
    hf_spike = h5py.File(spike_h5, "w")
    hf_spec = h5py.File(spec_h5, "w") if cfg.make_spectrograms else None
    hf_spec_despiked = h5py.File(spec_despiked_h5, "w") if cfg.make_despiked_spectrogram else None
    try:
        for rec, res in zip(recs, results):
            gname = rec["group_name"]
            common_attrs = dict(
                cell_id=str(rec["cell_id"]), cell_type=str(rec["cell_type"]),
                condition=str(rec["group_condition"]), multiplier=float(rec["multiplier"]),
                target_fr=int(round(rec["target_fr_hz"])), orientation=_orient(rec["orientation"]) if _orient(rec["orientation"]) is not None else -1,
                exc_inh=str(rec["exc_inh"]))

            if res["spike_status"] == "ok":
                g = hf_spike.create_group(gname)
                for k, v in common_attrs.items():
                    g.attrs[k] = v
                g.attrs["n_spikes"] = int(res["n_spikes"])
                g.attrs["phase_R"] = float(res["phase_R"])
                g.attrs["preferred_phase_rad"] = float(res["preferred_phase_rad"])
                g.attrs["rayleigh_p"] = float(res["rayleigh_p"])
                g.attrs["firing_rate_hz"] = float(res["firing_rate_hz"])
                g.attrs["reference_multiplier_used"] = float(res["ref_multiplier_used"])
                g.create_dataset("spike_phases_rad", data=res["phases"])
                summary.append(dict(
                    cell_id=rec["cell_id"], cell_type=rec["cell_type"], condition=rec["group_condition"],
                    multiplier=rec["multiplier"], target_fr=int(round(rec["target_fr_hz"])),
                    orientation=_orient(rec["orientation"]), exc_inh=rec["exc_inh"],
                    n_spikes=res["n_spikes"], firing_rate_hz=res["firing_rate_hz"],
                    phase_R=res["phase_R"], preferred_phase_rad=res["preferred_phase_rad"],
                    rayleigh_p=res["rayleigh_p"], reference_multiplier_used=res["ref_multiplier_used"],
                    cell_folder=rec["cell_folder"],
                    source_voltage_path=rec["path"], source_stimwave_path=res["stimwave_path"]))
            else:
                _LOG.warning(f"  [spike-phase SKIPPED] {gname}: {res['spike_error']}")

            if hf_spec is not None and res["spec_status"] == "ok":
                g = hf_spec.create_group(gname)
                for k, v in common_attrs.items():
                    g.attrs[k] = v
                g.attrs["sampling_rate_hz"] = float(res["spec_fs"])
                g.attrs["freq_min_hz"] = float(cfg.spec_fmin)
                g.attrs["freq_max_hz"] = float(cfg.spec_fmax)
                g.attrs["nperseg"] = int(res["spec_nperseg_eff"])
                g.attrs["noverlap_frac"] = float(cfg.spec_noverlap_frac)
                for name, arr in (("spec_freqs_hz", res["spec_freqs"]), ("spec_times_s", res["spec_times"]),
                                  ("spec_power_db", res["spec_db"])):
                    g.create_dataset(name, data=arr, compression="gzip", compression_opts=4)
                if cfg.spectrogram_png:
                    plot_spectrogram_png(res["spec_freqs"], res["spec_times"], res["spec_db"], gname,
                                         os.path.join(png_dir, f"{gname}.png"), cfg)
            elif hf_spec is not None and res["spec_status"] == "FAILED":
                _LOG.warning(f"  [spectrogram SKIPPED] {gname}: {res['spec_error']}")

            if hf_spec_despiked is not None and res["spec_despiked_status"] == "ok":
                g = hf_spec_despiked.create_group(gname)
                for k, v in common_attrs.items():
                    g.attrs[k] = v
                g.attrs["sampling_rate_hz"] = float(res["spec_despiked_fs"])
                g.attrs["freq_min_hz"] = float(cfg.spec_fmin)
                g.attrs["freq_max_hz"] = float(cfg.spec_fmax)
                g.attrs["nperseg"] = int(res["spec_despiked_nperseg_eff"])
                g.attrs["noverlap_frac"] = float(cfg.spec_noverlap_frac)
                g.attrs["despike_pre_ms"] = float(cfg.despike_pre_ms)
                g.attrs["despike_post_ms"] = float(cfg.despike_post_ms)
                g.attrs["n_spikes_removed"] = int(res["n_spikes_removed"])
                for name, arr in (("spec_freqs_hz", res["spec_despiked_freqs"]),
                                  ("spec_times_s", res["spec_despiked_times"]),
                                  ("spec_power_db", res["spec_despiked_db"])):
                    g.create_dataset(name, data=arr, compression="gzip", compression_opts=4)
                if cfg.spectrogram_png:
                    plot_spectrogram_png(res["spec_despiked_freqs"], res["spec_despiked_times"],
                                         res["spec_despiked_db"], f"{gname} (despiked)",
                                         os.path.join(png_dir_despiked, f"{gname}.png"), cfg)
            elif hf_spec_despiked is not None and res["spec_despiked_status"] == "FAILED":
                _LOG.warning(f"  [despiked spectrogram SKIPPED] {gname}: {res['spec_despiked_error']}")

            coverage.append(dict(
                group_name=gname, cell_id=rec["cell_id"], condition=rec["group_condition"],
                multiplier=rec["multiplier"], target_fr=int(round(rec["target_fr_hz"])),
                orientation=_orient(rec["orientation"]), source_voltage_path=rec["path"],
                spike_phase_status=res["spike_status"], spike_phase_error=res["spike_error"],
                spectrogram_status=res["spec_status"], spectrogram_error=res["spec_error"],
                spectrogram_despiked_status=res["spec_despiked_status"],
                spectrogram_despiked_error=res["spec_despiked_error"]))
    finally:
        hf_spike.close()
        if hf_spec is not None:
            hf_spec.close()
        if hf_spec_despiked is not None:
            hf_spec_despiked.close()

    # summary CSV (with the multiplier-0 firing rate as each cell's baseline)
    sdf = pd.DataFrame(summary)
    if not sdf.empty:
        bl = (sdf[sdf["condition"] == "baseline"].groupby(["cell_id", "target_fr"])["firing_rate_hz"].mean())
        sdf["baseline_firing_rate_hz"] = [bl.get((c, f), np.nan) for c, f in zip(sdf["cell_id"], sdf["target_fr"])]
    sdf.to_csv(os.path.join(out, "spike_phase_summary.csv"), index=False)
    cov = pd.DataFrame(coverage)
    cov.to_csv(os.path.join(out, "processing_coverage_report.csv"), index=False)

    n_ok = int((cov["spike_phase_status"] == "ok").sum())
    print(f"\n  Wrote {spike_h5}")
    if cfg.make_spectrograms:
        print(f"  Wrote {spec_h5}")
    if cfg.make_despiked_spectrogram:
        print(f"  Wrote {spec_despiked_h5}")
    status_bits = [f"Spike-phase groups: {n_ok}/{len(cov)} ok"]
    if cfg.make_spectrograms:
        status_bits.append(f"spectrograms (with spikes): {int((cov['spectrogram_status'] == 'ok').sum())}/{len(cov)} ok")
    if cfg.make_despiked_spectrogram:
        status_bits.append(f"spectrograms (despiked): {int((cov['spectrogram_despiked_status'] == 'ok').sum())}/{len(cov)} ok")
    print("  " + "; ".join(status_bits))
    if not sdf.empty:
        print(f"  Unique cells in spike_phase_data.h5: {sdf['cell_id'].nunique()}")
        print("\n  Mean PLV (phase_R) by condition x multiplier:")
        print(sdf.pivot_table(index="condition", columns="multiplier", values="phase_R", aggfunc="mean").round(3).to_string())
    print("\nDone.")


# Main
def run(cfg):
    global MULT_LIST
    MULT_LIST = list(cfg.multipliers)
    _init_logger(cfg.output_dir)
    print("=" * 70)
    print("  Stages 1-3: select -> store -> build H5")
    print("=" * 70)
    print(f"  root_stim = {cfg.root_stim}\n  output_dir = {cfg.output_dir}\n  multipliers = {cfg.multipliers}\n"
          f"  stim shift = {STIM_SHIFT_MS:g} ms; preferred voltage format = {VOLTAGE_FORMAT_PREFERENCE}")

    if getattr(cfg, "study", "relative") == "abs":
        print(f"\n  ABS study. Scanning baselines (multiplier_0 only) in {cfg.root_stim}\n"
              f"                      and absolute-field runs (abs_peak_*) in {cfg.root_abs} ...")
        vb, wb = scan_tree(cfg.root_stim, keep_top=_top_is_zero_multiplier)
        va, wa = scan_tree(cfg.root_abs, keep_top=lambda d: d.startswith("abs_peak_"))
        _LOG.info(f"  baseline root: {len(vb)} voltage files; abs root: {len(va)} voltage files")
        if not va:
            raise SystemExit(f"No abs_peak_* voltage files found under {cfg.root_abs}.")
        volt_files, wave_files = vb + va, wb + wa
    else:
        print("\n  Scanning the simulation tree (one pass) ...")
        volt_files, wave_files = scan_tree(cfg.root_stim, keep_top=lambda d: d.startswith("multiplier_"))   # skip output folders
    _LOG.info(f"  {len(volt_files)} voltage files, {len(wave_files)} candidate stimwave files.")

    manifest_path = os.path.join(cfg.output_dir, "selected_data_manifest.csv")
    if cfg.skip_selection:
        if not os.path.isfile(manifest_path):
            raise SystemExit(f"--skip_selection given but {manifest_path} does not exist.")
        manifest = pd.read_csv(manifest_path)
        manifest["multiplier"] = manifest["multiplier"].round(4)
        print(f"\n[Stage 1-2/3] Skipped; using existing manifest ({len(manifest)} rows).")
    else:
        manifest = select_data(volt_files, cfg)
    if manifest.empty:
        raise SystemExit("Selection produced no rows.")

    if getattr(cfg, "skip_build", False):
        print("\n[Stage 3/5] Skipped (--skip_build); existing H5 files / spike_phase_summary.csv are used.")
        return
    wave_lookup = discover_waves(wave_files, manifest, cfg)
    build_h5(manifest, wave_lookup, cfg)


# Stage 4: spectral and subthreshold (mV) analysis
MARKER = ".tis_spectral_analysis_output"
ROLES = ["regime", "beat", "beat_h2", "beat_h3"]


# Small helpers
def _dirs():
    return (os.path.join(SPECTRAL_DIR, "figures"), os.path.join(SPECTRAL_DIR, "tables"),
            os.path.join(SPECTRAL_DIR, "quality_control"))


SUBDIRS = ["representative_traces", "spectrograms", "psd", "target_power", "amplitude_response",
           "heatmaps", "peak_frequency", "power_over_time", "phase_locking", "modulation_depth"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prepare_output():
    """Refuse to write into a non-empty folder this script did not create."""
    if os.path.isdir(SPECTRAL_DIR) and os.listdir(SPECTRAL_DIR) and not os.path.isfile(os.path.join(SPECTRAL_DIR, MARKER)):
        raise SystemExit(f"SPECTRAL_DIR {SPECTRAL_DIR} exists, is not empty and was not created by this script. "
                         "Choose an empty/new folder.")
    fig_dir, tab_dir, qc_dir = _dirs()
    for d in [tab_dir, qc_dir] + [os.path.join(fig_dir, s) for s in SUBDIRS]:
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(SPECTRAL_DIR, MARKER), "w") as f:
        f.write("created by tis_spectral_analysis.py\n")


def save_fig(fig, sub, name):
    fig_dir, _, qc_dir = _dirs()
    d = qc_dir if sub == "qc" else os.path.join(fig_dir, sub)
    for ext in FIG_FORMATS:
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fname(*parts):
    return "_".join(str(p).replace(" ", "").replace("/", "-") for p in parts)


def targets_for(fr):
    return REGIME_TARGETS.get(int(fr), [int(fr), 20, 40, 60])


def primary_freqs(fr):
    """regime frequency, beat, 2nd and 3rd harmonic of the beat"""
    return [float(fr), BEAT_HZ, 2 * BEAT_HZ, 3 * BEAT_HZ]


def role_of(f, fr):
    if f == fr:
        return "regime"
    return {BEAT_HZ: "beat", 2 * BEAT_HZ: "beat_h2", 3 * BEAT_HZ: "beat_h3"}.get(f, "other")


def ordered_celltypes(present):
    present = list(present)
    return [c for c in CELLTYPE_ORDER if c in present] + sorted(c for c in present if c not in CELLTYPE_ORDER)


def ct_color(ct, order):
    return CELLTYPE_COLORS[order.index(ct) % len(CELLTYPE_COLORS)]


def mean_ci(a, axis=0):
    a = np.asarray(a, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n = np.sum(np.isfinite(a), axis=axis)
        m = np.nanmean(a, axis=axis)
        sd = np.nanstd(a, axis=axis, ddof=1)
        h = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1))
    h = np.where(n >= 2, h, np.nan)
    return m, m - h, m + h, n


def band_summary(a, axis=0):
    """(center, lo, hi) following BAND_STAT."""
    if BAND_STAT == "iqr":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (np.nanmedian(a, axis), np.nanpercentile(a, 25, axis), np.nanpercentile(a, 75, axis))
    m, lo, hi, _ = mean_ci(a, axis)
    return m, lo, hi


def summarize(df, by, col):
    rows = []
    for k, g in df.groupby(by):
        x = g[col].dropna().to_numpy(float)
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(by, k))
        n = len(x)
        r["n"] = n
        if n:
            m, lo, hi, _ = mean_ci(x)
            q1, q3 = np.percentile(x, [25, 75])
            r.update(mean=float(m), median=float(np.median(x)), sd=float(np.std(x, ddof=1)) if n > 1 else np.nan,
                     q1=q1, q3=q3, iqr=q3 - q1, ci95_lo=float(lo), ci95_hi=float(hi))
        rows.append(r)
    return pd.DataFrame(rows)


def bh(p):
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    v = np.where(np.isfinite(p))[0]
    if not len(v):
        return out
    o = v[np.argsort(p[v])]
    m, run = len(o), 1.0
    for i in range(m - 1, -1, -1):
        run = min(run, p[o[i]] * m / (i + 1))
        out[o[i]] = run
    return out


def _ids(s):
    """rid column (possibly float with NaN) -> int array; NaN -> 0 (callers mask NaN afterwards)."""
    return s.fillna(0).astype(int).to_numpy()


def _pair_matrix(v, s):
    """values v (indexed by rid) for the baseline/HFS/TIS rids of pair table s; NaN where a rid is missing."""
    cols = ("rid_base", "rid_hfs", "rid_tis")
    Y = np.column_stack([v[_ids(s[c])] for c in cols])
    Y[s[list(cols)].isna().to_numpy()] = np.nan
    return Y


# Loading
def _pick(cols, cands, kind, path):
    for c in cands:
        if c in cols:
            return c
    raise ValueError(f"no {kind} column in {path}; looked for {cands}, found {list(cols)}")


def sa_load_voltage(path):
    t, v = load_trace(path)                                  # .csv or .npy
    return (t if TIME_UNIT_IS_MS else t * 1000.0), v


def _wave_header(path):
    meta = {}
    with open(path, "r", newline="") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("#"):
                break
            k, _, v = line.lstrip("#").strip().partition(",")
            meta[k.strip()] = v.strip().strip('"')
    return meta


def sa_hilbert(x):
    n = len(x)
    nf = next_fast_len(n)
    return signal.hilbert(x) if nf == n else signal.hilbert(x, N=nf)[:n]


@lru_cache(maxsize=32)
def wave_info(path):
    """Stimulus timing and beat phase (double-Hilbert method, as for spike_phase_data.h5)."""
    t, a, h = load_stimwave(path)                            # NumPy copy when present, truncation check
    if not TIME_UNIT_IS_MS:
        t = t * 1000.0
    mx = np.max(np.abs(a))
    idx = np.where(np.abs(a) >= WAVE_REL_THRESHOLD * mx)[0] if mx > 0 else []
    f1, f2 = h.get("freq1_Hz"), h.get("freq2_Hz")
    two_tone = f1 is not None and f2 is not None and abs(float(f2) - float(f1)) > 1e-9
    x = a - a.mean()
    if two_tone:
        env = np.abs(sa_hilbert(x))
        env_c = env - env.mean()
        beat = abs(float(f2) - float(f1))
    else:
        env_c, beat = x, BEAT_HZ
    out = dict(t0_ms=float(t[0]), dt_ms=float(np.median(np.diff(t))), flat=bool(mx <= 1e-12), beat_hz=beat,
               t_on_s=float(t[idx[0]] / 1000) if len(idx) else np.nan,
               t_off_s=float(t[idx[-1]] / 1000) if len(idx) else np.nan)
    if PHASE_METHOD == "hilbert":
        out["phase"] = np.angle(sa_hilbert(env_c)).astype(np.float32)
    if len(idx):                                             # psi is always available (beat-cycle metrics use it)
        sl = slice(idx[0], idx[-1] + 1)                      # fundamental of the envelope inside the stimulation window
        out["psi"] = float(np.angle(np.sum(env_c[sl] * np.exp(-2j * np.pi * beat * t[sl] / 1000.0))))
    else:
        out["psi"] = 0.0
    return out


def phase_at(w, spike_t_s):
    """Beat phase (rad, 0 = envelope peak) at the spike times."""
    if len(spike_t_s) == 0:
        return np.array([])
    spike_t_s = np.asarray(spike_t_s, float) - STIM_SHIFT_MS / 1000.0     # phase of the applied envelope
    if PHASE_METHOD == "hilbert":
        i = np.round((spike_t_s * 1000.0 - w["t0_ms"]) / w["dt_ms"]).astype(int)
        return w["phase"][np.clip(i, 0, len(w["phase"]) - 1)].astype(float)
    return (2 * np.pi * w["beat_hz"] * spike_t_s + w["psi"] + np.pi) % (2 * np.pi) - np.pi


def _cell_id_excluded(cid):
    """True if cell_id matches an entry of EXCLUDE_CELL_IDS (exact string, or trailing integer)."""
    import re
    c = str(cid).strip()
    tail = re.search(r"(\d+)\s*$", c)
    tail = int(tail.group(1)) if tail else None
    for e in EXCLUDE_CELL_IDS:
        if c == str(e).strip() or (tail is not None and isinstance(e, (int, np.integer)) and tail == int(e)):
            return True
    return False


def load_manifest():
    m = pd.read_csv(MANIFEST_CSV)
    need = ["cell_id", "cell_type", "multiplier", "target_fr_hz", "group_condition", "orientation", "exc_inh", "path"]
    miss = [c for c in need if c not in m.columns]
    if miss:
        raise SystemExit(f"Manifest lacks columns {miss}; found {list(m.columns)}")
    if EXCLUDE_CELL_IDS:
        drop = m["cell_id"].map(_cell_id_excluded)
        log(f"Excluding {int(drop.sum())} manifest rows from {m.loc[drop, 'cell_id'].nunique()} cell(s): "
            f"{sorted(m.loc[drop, 'cell_id'].astype(str).unique())}")
        m = m[~drop].reset_index(drop=True)
    if MERGE_CELL_TYPES:
        before = sorted(m["cell_type"].unique())
        m["cell_type"] = m["cell_type"].replace(MERGE_CELL_TYPES)
        log(f"Cell types merged: {before} -> {sorted(m['cell_type'].unique())}")
    m["multiplier"] = m["multiplier"].round(4)
    m["condition"] = m["group_condition"]
    m["target_fr"] = m["target_fr_hz"].round().astype(int)
    m["orientation"] = m["orientation"].fillna(-1).astype(int)
    m["source_stimwave_path"] = np.nan
    if SPIKE_SUMMARY_CSV and os.path.isfile(SPIKE_SUMMARY_CSV):
        s = pd.read_csv(SPIKE_SUMMARY_CSV)
        s["orientation"] = s["orientation"].fillna(-1).astype(int)
        s["multiplier"] = s["multiplier"].round(4)
        key = ["cell_id", "condition", "multiplier", "target_fr", "orientation", "exc_inh"]
        s = s[key + ["source_stimwave_path"]].drop_duplicates(key)
        m = m.drop(columns="source_stimwave_path").merge(s, on=key, how="left")
    else:
        log("WARNING: spike_phase_summary.csv not found -> no stimulus waveforms; timing falls back to config.")
    m.insert(0, "rid", np.arange(len(m)))
    return m


# Spikes
def detect_spikes(t_ms, vm):
    """Upward threshold crossings. Crossings within SPIKE_REFRACTORY_MS of the previous kept one are merged,
    SPIKE_REFRACTORY_MS = 0 disables merging (n_crossings_within_1ms in spike_removal_summary.csv counts
    crossings that would be merged)."""
    idx = np.where((vm[:-1] < SPIKE_THRESH_MV) & (vm[1:] >= SPIKE_THRESH_MV))[0] + 1
    if len(idx) < 2:
        return idx
    keep = [idx[0]]
    for i in idx[1:]:
        if t_ms[i] - t_ms[keep[-1]] >= SPIKE_REFRACTORY_MS:
            keep.append(i)
    return np.asarray(keep)


def despike(t_ms, vm, spike_idx):
    """Blank [idx-pre, idx+post] around every spike and interpolate linearly between the samples just
    outside each blanked run. Samples outside the runs are untouched.
    Returns (clean_vm, runs) where runs is an array of (start_ms, end_ms) of the merged removed intervals."""
    dt = float(np.median(np.diff(t_ms)))
    if len(spike_idx) == 0:
        return vm.copy(), np.zeros((0, 2))
    pre, post = max(1, int(round(DESPIKE_PRE_MS / dt))), max(1, int(round(DESPIKE_POST_MS / dt)))
    mask = np.zeros(len(vm), bool)
    for i in spike_idx:
        mask[max(0, i - pre):min(len(vm), i + post + 1)] = True
    if mask.all():
        return vm.copy(), np.array([[t_ms[0], t_ms[-1]]])
    x = np.arange(len(vm))
    out = vm.copy()
    out[mask] = np.interp(x[mask], x[~mask], vm[~mask])
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return out, np.column_stack([t_ms[s], t_ms[e]])


def inst_rate(spike_t_s, t0, t1, fs=1000.0):
    n = int(round((t1 - t0) * fs)) + 1
    b = np.zeros(n)
    i = np.clip(((spike_t_s - t0) * fs).astype(int), 0, n - 1)
    np.add.at(b, i, 1.0)
    return t0 + np.arange(n) / fs, b * fs


# Spectral estimation
def to_psd_fs(x, fs):
    if abs(fs - PSD_FS_HZ) < 1e-6:
        return np.asarray(x, float)
    r = Fraction(PSD_FS_HZ / fs).limit_denominator(1000)
    return signal.resample_poly(x, r.numerator, r.denominator)


@lru_cache(maxsize=8)
def _tapers(nwin, method, nw, k):
    if method == "welch":
        w = signal.get_window("hann", nwin)
        return (w / np.sqrt(np.sum(w ** 2)))[None, :], np.ones(1)
    tp, ratios = signal.windows.dpss(nwin, nw, Kmax=k, return_ratios=True)
    return tp, ratios


def psd_estimate(x, fs):
    """One-sided PSD (units^2/Hz): DPSS multitaper (or Welch/Hann) on sliding windows, averaged."""
    nwin = int(round(PSD_WINDOW_S * fs))
    step = max(1, int(round(nwin * (1 - PSD_OVERLAP))))
    if len(x) < nwin:
        raise ValueError("signal shorter than one PSD window")
    tp, w = _tapers(nwin, PSD_METHOD, MT_NW, MT_K)
    acc, n = 0.0, 0
    for s in range(0, len(x) - nwin + 1, step):
        seg = x[s:s + nwin] - np.mean(x[s:s + nwin])
        X = np.fft.rfft(seg[None, :] * tp, axis=1)
        acc = acc + (np.abs(X) ** 2 * w[:, None]).sum(0) / w.sum()
        n += 1
    p = acc / n / fs
    p[1:-1] *= 2.0
    return np.fft.rfftfreq(nwin, 1.0 / fs), p


def freq_resolution():
    if PSD_METHOD == "welch":
        w = signal.get_window("hann", int(round(PSD_WINDOW_S * PSD_FS_HZ)))
        return PSD_FS_HZ * np.sum(w ** 2) / np.sum(w) ** 2          # equivalent noise bandwidth
    return 2.0 * MT_NW / PSD_WINDOW_S                               # full multitaper bandwidth 2W


def band_mean(freqs, P, f0, hb=None):
    """Mean linear power in f0 +/- hb along the last axis of P (frequency)."""
    hb = TARGET_HALF_BW_HZ if hb is None else hb
    m = (freqs >= f0 - hb) & (freqs <= f0 + hb)
    if EXCLUDE_DC_FROM_BANDS and f0 - hb <= 0:
        m &= freqs > 0                                  # DC bin is ~0 after mean removal and would bias a 1 Hz band down
    if not m.any():
        m = np.zeros_like(freqs, bool)
        m[np.argmin(np.abs(freqs - f0))] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # all-NaN rows (e.g. spike-free recordings) -> NaN
        return np.nanmean(P[..., m], axis=-1)


# Subthreshold Vm modulation depth (mV) at the beat
def modulation_depth_metrics(freqs, psd, x):
    """20 Hz Vm modulation in mV for one record.
    freqs, psd : steady-state PSD of the spike-removed Vm (mV^2/Hz, one-sided) and its frequency axis
    x          : the same steady-state spike-removed Vm samples (mV) at PSD_FS_HZ
    """
    df = float(np.median(np.diff(freqs)))
    band = np.abs(freqs - BEAT_HZ) <= MD_HALF_BW_HZ + 1e-9
    power = float(np.sum(psd[band]) * df)                       # mV^2 in the beat band (= A^2 / 2 for a pure tone)
    amp = float(np.sqrt(2.0 * power))
    w = signal.windows.hann(len(x))
    xc = x - np.sum(w * x) / np.sum(w)
    ph = np.exp(-2j * np.pi * BEAT_HZ * np.arange(len(x)) / PSD_FS_HZ)
    amp_lock = float(2.0 * np.abs(np.sum(w * xc * ph)) / np.sum(w))
    return dict(md_power_mV2=power, md_amp_mV=amp, md_p2p_mV=2.0 * amp, md_amp_lockin_mV=amp_lock,
                md_coherent_fraction=(amp_lock ** 2 / amp ** 2) if amp > 0 else np.nan,
                md_vm_mean_mV=float(np.mean(x)), md_vm_sd_mV=float(np.std(x, ddof=1)))


# Beat-cycle metrics: cycle occupancy, ISI, spike-free-cycle Vm, build-up of locking
def beat_cycle_metrics(sp_t, w, s0, s1, x1k, t0, t_on):
    """All quantities use the fixed-frequency beat phase 2*pi*f*t + psi (0 = envelope peak), whatever PHASE_METHOD is.
    sp_t : all spike times (s);  s0, s1 : steady-state interval (s);  x1k : RAW Vm resampled to PSD_FS_HZ (the
    resampling low-pass removes the kHz carrier);  t0 : time of the first sample (s);  t_on : stimulation onset (s).
    A beat cycle runs from one envelope trough to the next, so it is centred on the envelope peak."""
    out = {}
    f, psi = float(w["beat_hz"]), float(w.get("psi", 0.0))
    two_pi = 2.0 * np.pi

    shift = STIM_SHIFT_MS / 1000.0                               # cycles of the applied envelope

    def unwrapped(t):                                            # 0 at an envelope trough
        return two_pi * f * (np.asarray(t, float) - shift) + psi + np.pi

    def cyc_of(t):
        return np.floor(unwrapped(t) / two_pi).astype(np.int64)
    G = int(SPIKEFREE_GUARD_CYCLES)
    c0, c1 = int(cyc_of(s0)) + 1 + G, int(cyc_of(s1)) - 1        # first / last complete cycle used
    ncy = c1 - c0 + 1
    if ncy < 5:
        return out
    k = (cyc_of(sp_t) - (c0 - G)) if len(sp_t) else np.zeros(0, np.int64)
    cnt_ext = np.bincount(k[(k >= 0) & (k < ncy + G)], minlength=ncy + G)
    cnt = cnt_ext[G:]
    out.update(cy_n_cycles=int(ncy), cy_frac_cycles_0=float(np.mean(cnt == 0)), cy_frac_cycles_1=float(np.mean(cnt == 1)),
               cy_frac_cycles_2plus=float(np.mean(cnt >= 2)),
               cy_spikes_per_active_cycle=float(cnt[cnt > 0].mean()) if np.any(cnt > 0) else np.nan)

    # inter-spike intervals in the steady state
    ss = sp_t[(sp_t >= s0) & (sp_t <= s1)]
    isi = np.diff(ss) * 1000.0
    if len(isi) >= 3:
        T = 1000.0 / f
        kk = np.round(isi / T)
        out.update(cy_isi_median_ms=float(np.median(isi)), cy_isi_cv=float(np.std(isi, ddof=1) / np.mean(isi)),
                   cy_isi_beat_multiple_fraction=float(np.mean((kk >= 1) & (np.abs(isi - kk * T) <= ISI_BEAT_TOL_MS))),
                   cy_isi_beat_multiple_chance=float(min(1.0, 2.0 * ISI_BEAT_TOL_MS / T)))

    # 20 Hz Vm amplitude in spike-free beat cycles (no blanking, no interpolation, no after-potentials)
    clean = cnt == 0
    for g in range(1, G + 1):
        clean &= cnt_ext[G - g:G - g + ncy] == 0
    out.update(cy_sf_n_cycles=int(clean.sum()), cy_sf_fraction_cycles=float(clean.mean()))
    if clean.sum() >= SPIKEFREE_MIN_CYCLES:
        ts = t0 + np.arange(len(x1k)) / PSD_FS_HZ
        u = unwrapped(ts)
        ci = np.floor(u / two_pi).astype(np.int64) - c0
        ok = (ci >= 0) & (ci < ncy)
        ok[ok] &= clean[ci[ok]]
        x, ci, phi = np.asarray(x1k, float)[ok], ci[ok], u[ok] - np.pi          # phi: 0 = envelope peak
        if len(x) > 10:
            sm = np.bincount(ci, weights=x, minlength=ncy)
            nn = np.bincount(ci, minlength=ncy)
            x = x - (sm / np.maximum(nn, 1))[ci]                                # remove each cycle's own mean (slow drift)
            z = np.mean(x * np.exp(-1j * phi))
            out.update(cy_sf_amp_mV=float(2.0 * np.abs(z)), cy_sf_phase_rad=float(-np.angle(z)))

    # build-up of locking after onset: projection on the steady-state preferred phase
    if np.isfinite(t_on) and len(ss) >= 5:
        mu = np.angle(np.mean(np.exp(1j * (unwrapped(ss) - np.pi))))
        for j in range(len(BUILDUP_EDGES_S) - 1):
            a, b = t_on + BUILDUP_EDGES_S[j], t_on + BUILDUP_EDGES_S[j + 1]
            q = sp_t[(sp_t >= a) & (sp_t < b)]
            out[f"cy_buildup_n_{j}"] = int(len(q))
            out[f"cy_buildup_lock_{j}"] = float(np.mean(np.cos(unwrapped(q) - np.pi - mu))) if len(q) else np.nan
    return out


# Per-record processing
def process_record(rec):
    out = dict(rid=rec["rid"], status="ok", reason="")

    def fail(reason):
        out.update(status="excluded", reason=reason)
        return out
    try:
        t_ms, vm = sa_load_voltage(rec["path"])
    except Exception as e:
        return fail(f"load_error: {type(e).__name__}: {e}")
    out["n_samples"] = len(t_ms)
    if len(t_ms) < 100:
        return fail("trace shorter than 100 samples")
    out["n_nan"] = int(np.isnan(vm).sum() + np.isnan(t_ms).sum())
    if out["n_nan"]:
        return fail(f"{out['n_nan']} NaN values in time/voltage")
    dt = np.diff(t_ms)
    dtm = float(np.median(dt))
    if not dtm > 0:
        return fail("non-positive time step")
    out["dt_ms"], out["fs_hz"] = dtm, 1000.0 / dtm
    out["dt_max_dev_rel"] = float(np.max(np.abs(dt - dtm)) / dtm)
    out["dt_constant"] = out["dt_max_dev_rel"] < 1e-3
    if not out["dt_constant"]:                                   # put on a uniform grid, flagged in QC
        tu = t_ms[0] + dtm * np.arange(int(round((t_ms[-1] - t_ms[0]) / dtm)) + 1)
        vm, t_ms = np.interp(tu, t_ms, vm), tu
    fs = 1000.0 / dtm
    t0, t1 = t_ms[0] / 1000.0, t_ms[-1] / 1000.0
    out.update(t_start_s=t0, t_end_s=t1, duration_s=t1 - t0)

    # stimulation timing and analysis intervals
    t_on = t_off = np.nan
    src = "fallback_common_interval"
    w = None
    if isinstance(rec.get("source_stimwave_path"), str):
        try:
            w = wave_info(rec["source_stimwave_path"])
        except Exception as e:
            out["wave_error"] = f"{type(e).__name__}: {e}"
    if STIM_ONSET_S is not None and STIM_OFFSET_S is not None:
        t_on, t_off, src = STIM_ONSET_S, STIM_OFFSET_S, "config"
    elif STIM_FROM_WAVEFORM and w is not None and np.isfinite(w["t_on_s"]) and not w["flat"]:
        t_on, t_off, src = w["t_on_s"] + STIM_SHIFT_MS / 1000.0, w["t_off_s"] + STIM_SHIFT_MS / 1000.0, "stimwave"
    if np.isfinite(t_on):
        s0, s1 = max(t_on + TRANSIENT_S, t0), min(t_off, t1)
    else:
        s0 = max(FALLBACK_STEADY_START_S, t0)
        s1 = t1 if FALLBACK_STEADY_END_S is None else min(FALLBACK_STEADY_END_S, t1)
    out.update(interval_source=src, stim_onset_s=t_on, stim_offset_s=t_off, steady_start_s=s0, steady_end_s=s1,
               steady_dur_s=s1 - s0, transient_s=TRANSIENT_S if np.isfinite(t_on) else np.nan,
               pre_dur_s=(t_on - t0) if np.isfinite(t_on) else np.nan,
               post_dur_s=(t1 - t_off) if np.isfinite(t_off) else np.nan)
    if s1 - s0 < MIN_STEADY_WINDOWS * PSD_WINDOW_S:
        return fail(f"steady interval {s1 - s0:.2f} s shorter than {MIN_STEADY_WINDOWS} PSD windows")

    # spikes, despiking
    sp_idx = detect_spikes(t_ms, vm)
    sp_t = t_ms[sp_idx] / 1000.0
    vm_clean, runs = despike(t_ms, vm, sp_idx)
    in_ss = (sp_t >= s0) & (sp_t <= s1)
    rem = float((runs[:, 1] - runs[:, 0] + dtm).sum()) if len(runs) else 0.0
    out.update(n_spikes_total=len(sp_idx), n_spikes_steady=int(in_ss.sum()),
               rate_total_hz=len(sp_idx) / (t1 - t0), rate_steady_hz=in_ss.sum() / (s1 - s0),
               n_removed_runs=len(runs), removed_ms_total=rem, removed_fraction=rem / (t_ms[-1] - t_ms[0]))
    # with SPIKE_REFRACTORY_MS = 0 nothing is merged, so report how many crossing pairs fall within 1 ms:
    # this is the number that shows whether one AP is ever counted twice (cycle-occupancy / burst results).
    out["n_crossings_within_1ms"] = int(np.sum(np.diff(t_ms[sp_idx]) < 1.0)) if len(sp_idx) > 1 else 0
    out["spike_t_s"] = sp_t
    out["phases_steady"] = phase_at(w, sp_t[in_ss]) if (w is not None and not w["flat"]) else np.array([])

    # steady-state PSDs
    ds_raw, ds_cln = to_psd_fs(vm, fs), to_psd_fs(vm_clean, fs)
    _, rate_hz = inst_rate(sp_t, t0, t1, PSD_FS_HZ)
    i0, i1 = int(round((s0 - t0) * PSD_FS_HZ)), int(round((s1 - t0) * PSD_FS_HZ))
    try:
        psd = {}
        for name, x in (("vm_raw", ds_raw), ("vm_despiked", ds_cln), ("spike_rate", rate_hz)):
            f, p = psd_estimate(x[i0:i1], PSD_FS_HZ)
            k = (f >= FREQ_RANGE[0]) & (f <= FREQ_RANGE[1])
            psd[name] = p[k]
        out["psd"], out["psd_freqs"] = psd, f[k]
    except Exception as e:
        return fail(f"psd_error: {type(e).__name__}: {e}")
    if MAKE_MODULATION_DEPTH:
        try:
            out.update(modulation_depth_metrics(out["psd_freqs"], out["psd"]["vm_despiked"], ds_cln[i0:i1]))
        except Exception as e:                                   # never lose the record for an add-on measure
            out["md_error"] = f"{type(e).__name__}: {e}"
    if MAKE_CYCLE_METRICS and w is not None and not w["flat"]:
        try:
            out.update(beat_cycle_metrics(sp_t, w, s0, s1, ds_raw, t0, t_on))
        except Exception as e:
            out["cy_error"] = f"{type(e).__name__}: {e}"

    # spectrogram of spike-removed Vm (same settings everywhere)
    nper = int(round(SPEC_WINDOW_S * PSD_FS_HZ))
    nov = nper - int(round(SPEC_HOP_S * PSD_FS_HZ))
    fq, tq, Sg = signal.spectrogram(ds_cln, fs=PSD_FS_HZ, window="hann", nperseg=nper, noverlap=nov,
                                    detrend="constant", scaling="density", mode="psd")
    k = (fq >= FREQ_RANGE[0]) & (fq <= FREQ_RANGE[1])
    Sg, fq = Sg[k].astype(np.float32), fq[k]
    tq = tq + t0
    edge = (tq - SPEC_WINDOW_S / 2 < t0 + SPEC_EDGE_S) | (tq + SPEC_WINDOW_S / 2 > t1 - SPEC_EDGE_S)
    Sg[:, edge] = np.nan
    steady_fr = (tq - SPEC_WINDOW_S / 2 >= s0) & (tq + SPEC_WINDOW_S / 2 <= s1) & ~edge
    tc = np.vstack([band_mean(fq, Sg.T, f0) for f0 in primary_freqs(rec["target_fr"])]).astype(np.float32)   # (4, T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out.update(spec_freqs=fq, spec_times=tq.astype(np.float32), spec=Sg, tc=tc,
                   spec_steady_mean=np.nanmean(Sg[:, steady_fr], axis=1) if steady_fr.any() else np.full(len(fq), np.nan),
                   tc_steady_mean=np.nanmean(tc[:, steady_fr], axis=1) if steady_fr.any() else np.full(4, np.nan))
    return out


# Data validation (tables + report)
def validate_manifest(m):
    _, tab_dir, qc_dir = _dirs()
    log("Validating experimental design ...")
    cnt = (m.groupby(["cell_type", "target_fr", "multiplier", "condition"]).size()
           .rename("n_recordings").reset_index())
    cnt.to_csv(os.path.join(tab_dir, "condition_counts.csv"), index=False)

    key = ["cell_id", "target_fr", "orientation", "multiplier", "condition"]
    m[m.duplicated(key, keep=False)].sort_values(key).to_csv(os.path.join(qc_dir, "duplicated_recordings.csv"), index=False)
    excl = [dict(rid=g["rid"], path=g["path"], reason="duplicate recording (same cell/fr/orientation/multiplier/condition)")
            for _, g in m[m.duplicated(key, keep="first")].iterrows()]
    n_dup = len(excl)
    m = m[~m.duplicated(key, keep="first")].copy()

    exp = []
    stim_mults = sorted(set(m.loc[m.multiplier > 0, "multiplier"]))
    for (cid, fr, ori), g in m.groupby(["cell_id", "target_fr", "orientation"]):
        want = [(0.0, BASELINE_LABEL)] + [(a, c) for a in stim_mults for c in (HFS_LABEL, TIS_LABEL)]
        have = set(zip(g["multiplier"], g["condition"]))
        for a, c in want:
            if (a, c) not in have:
                exp.append(dict(cell_id=cid, cell_type=g["cell_type"].iloc[0], target_fr=fr, orientation=ori,
                                multiplier=a, condition=c))
    pd.DataFrame(exp, columns=["cell_id", "cell_type", "target_fr", "orientation", "multiplier", "condition"]).to_csv(
        os.path.join(tab_dir, "missing_combinations.csv"), index=False)
    log(f"  {len(m)} unique recordings, {m.cell_id.nunique()} cells, {m.cell_type.nunique()} types, "
        f"regimes {sorted(m.target_fr.unique())}, multipliers {sorted(m.multiplier.unique())}, "
        f"orientations {sorted(m.orientation.unique())}")
    bl = m[m.condition == BASELINE_LABEL][["cell_id", "target_fr", "orientation"]].drop_duplicates()
    um = m[m.multiplier > 0].merge(bl, on=["cell_id", "target_fr", "orientation"], how="left", indicator=True)
    n_unm = int((um["_merge"] == "left_only").sum())
    log(f"  {n_dup} duplicate rows, {len(exp)} missing (cell, regime, orientation, multiplier, condition) combinations, "
        f"{n_unm} stimulation recordings without a matching baseline")
    return m, excl, exp, n_unm


# Assembly of matched tables
def build_pairs(meta):
    st = meta[meta.multiplier > 0]
    pv = st.pivot_table(index=["cell_id", "cell_type", "target_fr", "orientation", "multiplier"],
                        columns="condition", values="rid", aggfunc="first").reset_index()
    for c in (HFS_LABEL, TIS_LABEL):
        if c not in pv:
            pv[c] = np.nan
    pv = pv.rename(columns={HFS_LABEL: "rid_hfs", TIS_LABEL: "rid_tis"})
    bl = (meta[meta.condition == BASELINE_LABEL].drop_duplicates(["cell_id", "target_fr", "orientation"])
          .set_index(["cell_id", "target_fr", "orientation"])["rid"])
    pv["rid_base"] = [bl.get((c, f, o), np.nan) for c, f, o in zip(pv.cell_id, pv.target_fr, pv.orientation)]
    return pv


def build_delta_table(S):
    pairs, rows = S["pairs"], []
    comps = {"TIS-baseline": ("rid_tis", "rid_base"), "HFS-baseline": ("rid_hfs", "rid_base"),
             "TIS-HFS": ("rid_tis", "rid_hfs")}
    for sig in SIGNALS:
        for f in S["all_freqs"]:
            okf = pairs.target_fr.map(lambda r: f in targets_for(r)).to_numpy()
            for comp, (a, b) in comps.items():
                va, vb = pairs[a].to_numpy(), pairs[b].to_numpy()
                v = okf & np.isfinite(va) & np.isfinite(vb)
                if not v.any():
                    continue
                ia, ib = va[v].astype(int), vb[v].astype(int)
                pa, pb = S["BP"][sig][f][ia], S["BP"][sig][f][ib]
                g = np.isfinite(pa) & np.isfinite(pb)
                sub = pairs[v][g]
                pa, pb = pa[g], pb[g]
                d = pd.DataFrame(dict(signal=sig, comparison=comp, freq_hz=f, cell_id=sub.cell_id.values,
                                      cell_type=sub.cell_type.values, target_fr=sub.target_fr.values,
                                      orientation=sub.orientation.values, multiplier=sub.multiplier.values,
                                      rid_a=ia[g], rid_b=ib[g], power_a=pa, power_b=pb,
                                      delta_db=10 * np.log10((pa + EPS) / (pb + EPS)),
                                      pct_change=np.where(pb > 1e3 * EPS, 100 * (pa / np.where(pb > 0, pb, np.nan) - 1), np.nan)))
                d["role"] = [role_of(f, r) for r in d.target_fr]
                rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_tests(dl):
    x = dl.copy()
    if AGG_ORIENTATION_FOR_STATS:
        x = (x.groupby(["signal", "comparison", "freq_hz", "target_fr", "cell_type", "cell_id", "multiplier"],
                       as_index=False)["delta_db"].mean())
    rows = []
    for mode in ("per_type", "ALL"):
        by = ["signal", "comparison", "freq_hz", "target_fr", "multiplier"] + (["cell_type"] if mode == "per_type" else [])
        for k, g in x.groupby(by):
            v = g["delta_db"].dropna().to_numpy()
            r = dict(zip(by, k))
            r.update(cell_type=r.get("cell_type", "ALL"), n=len(v), median_delta_db=np.median(v) if len(v) else np.nan,
                     mean_delta_db=np.mean(v) if len(v) else np.nan, test="wilcoxon_signed_rank_vs_0", p_value=np.nan)
            if len(v) >= MIN_N_TEST and np.any(v != 0):
                try:
                    r["p_value"] = float(stats.wilcoxon(v).pvalue)
                except ValueError:
                    pass
            rows.append(r)
    t = pd.DataFrame(rows)
    t["p_fdr_bh"] = np.nan
    for _, idx in t.groupby(["signal", "comparison"]).groups.items():
        t.loc[idx, "p_fdr_bh"] = bh(t.loc[idx, "p_value"].to_numpy())
    t["fdr_significant"] = t["p_fdr_bh"] < ALPHA
    return t


# Figures
def vlines(ax, fr):
    for f, c, ls in ((fr, "k", ":"), (BEAT_HZ, "#666666", "--"), (40, "#999999", "--"), (60, "#999999", "--")):
        ax.axvline(f, color=c, ls=ls, lw=0.7, zorder=0)


def hlines(ax, fr, color="k"):
    for f in dict.fromkeys(primary_freqs(fr)):
        ax.axhline(f, color=color, ls=":" if f == fr else "--", lw=0.7, alpha=0.8)


def sync_ylim(axes):
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)


def find_rep_set(S, fr):
    pm = S["pairs"]
    ok = pm[(pm.target_fr == fr) & np.isclose(pm.multiplier, REP_MULTIPLIER) & pm[["rid_base", "rid_hfs", "rid_tis"]].notna().all(axis=1)]
    if REP_CELL_TYPE:
        ok = ok[ok.cell_type == REP_CELL_TYPE]
    if REP_CELL_ID:
        ok = ok[ok.cell_id == REP_CELL_ID]
    return None if ok.empty else ok.iloc[0]


# Figure 1
def fig1_representative(S, fr, r):
    recs = {BASELINE_LABEL: int(r.rid_base), HFS_LABEL: int(r.rid_hfs), TIS_LABEL: int(r.rid_tis)}
    mt = S["meta"].set_index("rid")
    mf = S["manifest"].set_index("rid")
    w0 = mt.loc[recs[TIS_LABEL]].steady_start_s + REP_WINDOW_OFFSET_S
    w1 = w0 + REP_WINDOW_LEN_S
    fig, axes = plt.subplots(5, 3, figsize=(12, 9), sharex=True, squeeze=False)
    for j, cond in enumerate(CONDITIONS):
        rec = mf.loc[recs[cond]]
        t_ms, vm = sa_load_voltage(rec["path"])
        sp = detect_spikes(t_ms, vm)
        clean, runs = despike(t_ms, vm, sp)
        t = t_ms / 1000.0
        m = (t >= w0) & (t <= w1)
        sp_t = t_ms[sp] / 1000.0
        s_in = sp_t[(sp_t >= w0) & (sp_t <= w1)]
        rt, rate = inst_rate(sp_t, t[0], t[-1], 1000.0)
        rate = gaussian_filter1d(rate, RATE_SMOOTH_MS)
        axes[0, j].plot(t[m], vm[m], color=COLORS[cond], lw=0.6)
        axes[0, j].plot(s_in, np.full(len(s_in), vm[m].max() + 3), "v", color="k", ms=3)
        axes[1, j].plot(t[m], clean[m], color=COLORS[cond], lw=0.6)
        for a, b in runs:
            if b / 1000 >= w0 and a / 1000 <= w1:
                axes[1, j].axvspan(a / 1000, b / 1000, color="0.85", lw=0)
        axes[2, j].vlines(s_in, 0, 1, color=COLORS[cond], lw=0.8)
        mm = (rt >= w0) & (rt <= w1)
        axes[3, j].plot(rt[mm], rate[mm], color=COLORS[cond], lw=1)
        axes[0, j].set_title(COND_NAME[cond] + (f" ({amp_lab(rec['multiplier'])})" if cond != BASELINE_LABEL else " (multiplier 0)"))
        ax = axes[4, j]
        if cond == TIS_LABEL and isinstance(rec["source_stimwave_path"], str):
            tw, aw, _ = load_stimwave(rec["source_stimwave_path"])
            tw = (tw + STIM_SHIFT_MS) / 1000.0                     # envelope as applied to the cell
            mw = (tw >= w0) & (tw <= w1)
            ax.plot(tw[mw], np.abs(sa_hilbert(aw - aw.mean()))[mw], color=COLORS[cond], lw=0.8)
        elif cond == HFS_LABEL:
            ax.text(0.5, 0.5, "HFS: no beat envelope\n(waveform not loaded)", transform=ax.transAxes, ha="center", va="center", color="0.4")
        else:
            ax.text(0.5, 0.5, "no stimulation", transform=ax.transAxes, ha="center", va="center", color="0.4")
    for i, lab in enumerate([f"Raw Vm ({VOLTAGE_UNIT})", f"Spike-removed Vm ({VOLTAGE_UNIT})", "Spikes", "Rate (Hz)", "Stim envelope (a.u.)"]):
        axes[i, 0].set_ylabel(lab)
        if i in (0, 1, 3):
            sync_ylim(list(axes[i]))
    for j in range(3):
        axes[4, j].set_xlabel("Time (s)")
        axes[2, j].set_yticks([])
        axes[0, j].set_xlim(w0, w1)
    fig.suptitle(f"Representative traces: {r.cell_id}, {fr} Hz regime, orientation {int(r.orientation)}; "
                 f"window {w0:.1f}-{w1:.1f} s (steady state). Grey = removed around spikes.", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "representative_traces", fname("fig1_traces", f"fr{fr}", r.cell_id, f"m{REP_MULTIPLIER:g}"))
    return recs


def qc_spike_diagnostics(S, recs, fr_tag):
    rows = []
    mf, mt = S["manifest"].set_index("rid"), S["meta"].set_index("rid")
    fig, axes = plt.subplots(len(recs), 1, figsize=(10, 2.4 * len(recs)), squeeze=False)
    for ax, (cond, rid) in zip(axes[:, 0], recs.items()):
        rec = mf.loc[rid]
        t_ms, vm = sa_load_voltage(rec["path"])
        sp = detect_spikes(t_ms, vm)
        clean, runs = despike(t_ms, vm, sp)
        w0 = mt.loc[rid].steady_start_s + 1.0
        m = (t_ms / 1000 >= w0) & (t_ms / 1000 <= w0 + 1.0)
        ax.plot(t_ms[m] / 1000, vm[m], color="0.5", lw=0.6, label="raw")
        ax.plot(t_ms[m] / 1000, clean[m], color=COLORS[cond], lw=0.8, label="spike-removed")
        s = sp[m[sp]]
        ax.plot(t_ms[s] / 1000, vm[s], "kv", ms=4, label=f"detected (thr {SPIKE_THRESH_MV:g} {VOLTAGE_UNIT})")
        ax.axhline(SPIKE_THRESH_MV, color="k", ls=":", lw=0.5)
        ax.set_ylabel(f"Vm ({VOLTAGE_UNIT})")
        ax.set_title(f"{COND_NAME[cond]} - {rec['cell_id']}", fontsize=8)
        ax.legend(loc="upper right", ncol=3)
        for a, b in runs:
            rows.append(dict(rid=rid, condition=cond, cell_id=rec["cell_id"], removed_start_ms=a, removed_end_ms=b))
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout()
    save_fig(fig, "qc", fname("spike_detection_diagnostic", fr_tag))
    return rows


# Figure 2
def accumulate_spectrograms(S):
    acc, bad = {}, 0
    for r in S["meta"].itertuples():
        rid = int(r.rid)
        b = S["base_of"].get(rid)
        if b is None:
            continue
        bm = S["res"][b]["spec_steady_mean"]
        if np.all(~np.isfinite(bm)):
            continue
        R = S["res"][rid]
        Sx = R["spec"].astype(float)
        norm = 10 * np.log10((Sx + EPS) / (bm[:, None] + EPS))
        key = (r.cell_type, int(r.target_fr), float(r.multiplier), r.condition)
        a = acc.setdefault(key, dict(shape=Sx.shape, times=R["spec_times"], freqs=R["spec_freqs"],
                                     abs=np.zeros(Sx.shape), norm=np.zeros(Sx.shape), cnt=np.zeros(Sx.shape), n=0))
        if Sx.shape != a["shape"]:
            bad += 1
            continue
        ok = np.isfinite(Sx)
        a["abs"] += np.where(ok, Sx, 0)
        a["norm"] += np.where(ok, norm, 0)
        a["cnt"] += ok
        a["n"] += 1
    if bad:
        log(f"  WARNING: {bad} recordings had a different spectrogram time grid and were left out of the mean spectrograms")
    return acc


def fig2_spectrograms(S, acc, fr, ct):
    mults = [m for m in AMPLITUDE_ORDER if (ct, fr, m, TIS_LABEL) in acc]
    if not mults:
        return
    mt = S["meta"]
    sel = mt[(mt.target_fr == fr) & mt.stim_onset_s.notna()]
    on, off = (sel.stim_onset_s.median(), sel.stim_offset_s.median()) if len(sel) else (np.nan, np.nan)

    def get(m, c, kind):
        a = acc.get((ct, fr, 0.0 if c == BASELINE_LABEL else m, c))
        if a is None:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = a[kind] / a["cnt"]
        return a["times"], a["freqs"], (10 * np.log10(v + EPS) if kind == "abs" else v), a["n"]
    for kind, conds, cmap in (("abs", CONDITIONS, "viridis"), ("norm", [HFS_LABEL, TIS_LABEL], DIVERGING_CMAP)):
        panels = {(i, j): get(m, c, kind) for i, m in enumerate(mults) for j, c in enumerate(conds)}
        vals = np.concatenate([p[2][np.isfinite(p[2])] for p in panels.values() if p is not None])
        if not len(vals):
            continue
        if kind == "abs":
            vmin, vmax = np.percentile(vals, [1, 99])
        else:
            vmax = max(np.percentile(np.abs(vals), 99), 1e-6)
            vmin = -vmax
        fig, axes = plt.subplots(len(mults), len(conds), figsize=(3.6 * len(conds) + 1, 2.2 * len(mults)),
                                 sharex=True, sharey=True, squeeze=False)
        pcm = None
        for (i, j), p in panels.items():
            ax = axes[i, j]
            if p is None:
                ax.axis("off")
                continue
            t, f, v, n = p
            pcm = ax.pcolormesh(t, f, v, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            hlines(ax, fr, "k" if kind == "norm" else "w")
            for tt in (on, off):
                if np.isfinite(tt):
                    ax.axvline(tt, color="k" if kind == "norm" else "w", lw=1)
            ax.set_ylim(FREQ_RANGE)
            ax.text(0.02, 0.96, f"n={n}", transform=ax.transAxes, va="top", fontsize=7)
            if i == 0:
                ax.set_title(COND_NAME[conds[j]] + (" (multiplier 0)" if conds[j] == BASELINE_LABEL else ""))
            if j == 0:
                ax.set_ylabel(f"{amp_lab(mults[i])}\nFrequency (Hz)")
            if i == len(mults) - 1:
                ax.set_xlabel("Time (s)")
        cb = fig.colorbar(pcm, ax=axes.ravel().tolist(), shrink=0.6)
        cb.set_label("Power (dB re 1 mV^2/Hz)" if kind == "abs" else "dB relative to matched baseline (steady-state mean)")
        fig.suptitle(f"{'ABSOLUTE' if kind == 'abs' else 'BASELINE-NORMALISED'} spectrogram, spike-removed Vm - {ct}, {fr} Hz regime "
                     f"(horizontal: {', '.join(str(int(x)) for x in dict.fromkeys(primary_freqs(fr)))} Hz; vertical: stim on/off)", fontsize=9)
        save_fig(fig, "spectrograms", fname("fig2_spectrogram", "abs" if kind == "abs" else "rel_dB", "vm_despiked", ct, f"fr{fr}"))


# Figure 3
def draw_band(ax, x, arr, color, label=None):
    arr = np.asarray(arr, float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return
    if arr.shape[0] <= SHOW_INDIVIDUAL_MAX:
        ax.plot(x, arr.T, color=color, lw=0.4, alpha=0.18)
    c, lo, hi = band_summary(arr)
    ax.fill_between(x, lo, hi, color=color, alpha=0.25, lw=0)
    ax.plot(x, c, color=color, lw=1.6, label=label)


def fig3_psd(S, sig, fr, ct):
    sub = S["pairs"][(S["pairs"].target_fr == fr) & (S["pairs"].cell_type == ct)]
    mults = [m for m in AMPLITUDE_ORDER if (sub.multiplier == m).any()]
    if not mults:
        return
    f, D = S["freqs"], S["PDB"][sig]
    fig, axes = plt.subplots(3, len(mults), figsize=(2.9 * len(mults) + 0.6, 7.6), sharex=True, squeeze=False)
    for j, m in enumerate(mults):
        s = sub[sub.multiplier == m]
        for cond, col in ((BASELINE_LABEL, "rid_base"), (HFS_LABEL, "rid_hfs"), (TIS_LABEL, "rid_tis")):
            draw_band(axes[0, j], f, D[s[col].dropna().astype(int).to_numpy()], COLORS[cond], COND_NAME[cond])

        def dlt(a, b):
            v = s[[a, b]].dropna().astype(int)
            return D[v[a].to_numpy()] - D[v[b].to_numpy()]
        draw_band(axes[1, j], f, dlt("rid_tis", "rid_base"), COLORS[TIS_LABEL], "TIS - baseline")
        draw_band(axes[1, j], f, dlt("rid_hfs", "rid_base"), COLORS[HFS_LABEL], "HFS - baseline")
        draw_band(axes[2, j], f, dlt("rid_tis", "rid_hfs"), "#6a3d9a", "TIS - HFS")
        axes[0, j].set_title(f"{amp_lab(m)}  (n={int(s.rid_tis.notna().sum())})")
        for i in range(3):
            vlines(axes[i, j], fr)
            if i > 0:
                axes[i, j].axhline(0, color="k", lw=0.5)
        axes[2, j].set_xlabel("Frequency (Hz)")
    unit = "Hz^2/Hz" if sig == "spike_rate" else "mV^2/Hz"
    for i, lab in enumerate([f"PSD (dB re 1 {unit})", "Change vs baseline (dB)", "TIS - HFS (dB)"]):
        axes[i, 0].set_ylabel(lab)
        sync_ylim(list(axes[i]))
        axes[i, -1].legend(loc="upper right")
    fig.suptitle(f"PSD, {SIGNAL_LABEL[sig]} - {ct}, {fr} Hz regime; light = individual recordings, "
                 f"{'mean +/- 95% CI' if BAND_STAT == 'ci' else 'median + IQR'}; dotted = regime freq, dashed = 20/40/60 Hz", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "psd", fname("fig3_psd", sig, ct, f"fr{fr}"))


# Figure 4
def fig4_connected(S, sig, fr, ct):
    sub = S["pairs"][(S["pairs"].target_fr == fr) & (S["pairs"].cell_type == ct)]
    mults = [m for m in AMPLITUDE_ORDER if (sub.multiplier == m).any()]
    if not mults:
        return
    fig, axes = plt.subplots(len(mults), 4, figsize=(9.5, 2.3 * len(mults) + 0.6), sharex=True, squeeze=False)
    for i, m in enumerate(mults):
        s = sub[sub.multiplier == m]
        for j, f in enumerate(primary_freqs(fr)):
            ax = axes[i, j]
            Y = _pair_matrix(S["PWDB"][(sig, f)], s)
            for y in Y:
                ax.plot([0, 1, 2], y, color="0.6", lw=0.6, marker="o", ms=2.5, alpha=0.6)
            c, lo, hi, _ = mean_ci(Y)
            ax.errorbar([0, 1, 2], c, yerr=[c - lo, hi - c], color="k", lw=2, marker="D", ms=5, capsize=3, zorder=5)
            if i == 0:
                ax.set_title(f"{f:g} Hz" + (" (regime)" if f == fr else ""))
            if j == 0:
                ax.set_ylabel(f"{amp_lab(m)}\nPower (dB)")
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels([COND_NAME[c] for c in CONDITIONS])
    fig.suptitle(f"Target-band power, {SIGNAL_LABEL[sig]} - {ct}, {fr} Hz regime (grey = matched recordings; black = mean +/- 95% CI; "
                 f"band +/-{TARGET_HALF_BW_HZ:g} Hz)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "target_power", fname("fig4_connected", sig, ct, f"fr{fr}"))


# Figure 5
def fig5_amplitude(S, sig, role):
    dl = S["dl"]
    d = dl[(dl.signal == sig) & (dl.role == role) & dl.comparison.isin(["TIS-baseline", "HFS-baseline"])]
    if d.empty:
        return
    regs = sorted(d.target_fr.unique())
    order = S["ct_order"]
    fig, axes = plt.subplots(1, len(regs), figsize=(4.2 * len(regs), 3.8), sharey=True, squeeze=False)
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, fr in zip(axes[0], regs):
        for ct in order:
            for comp, ls in (("TIS-baseline", "-"), ("HFS-baseline", "--")):
                g = d[(d.target_fr == fr) & (d.cell_type == ct) & (d.comparison == comp)]
                if g.empty:
                    continue
                ax.scatter(g.multiplier.to_numpy() + rng.normal(0, 0.008, len(g)), g.delta_db, s=5,
                           color=ct_color(ct, order), alpha=0.18, lw=0)
                mm = g.groupby("multiplier").delta_db.mean()
                ax.plot(mm.index, mm.values, ls=ls, marker="o" if ls == "-" else "s", ms=3.5, lw=1.6, color=ct_color(ct, order))
        ax.axhline(0, color="k", lw=0.6)
        f0 = fr if role == "regime" else {"beat": BEAT_HZ, "beat_h2": 40, "beat_h3": 60}[role]
        ax.set_title(f"{fr} Hz regime - {f0:g} Hz band")
        ax.set_xlabel(amp_axis("Amplitude multiplier"))
    axes[0, 0].set_ylabel("Change vs baseline (dB)")
    h = [Line2D([], [], color=ct_color(c, order), lw=2) for c in order] + \
        [Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")]
    axes[0, -1].legend(h, list(order) + ["TIS", "HFS"], fontsize=6.5, loc="best")
    fig.suptitle(f"Amplitude response - {SIGNAL_LABEL[sig]}, role '{role}' (points: individual recordings; lines: group mean)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "amplitude_response", fname("fig5_amplitude", sig, role))


# Figure 6
def fig6_heatmaps(S, sig, fr, ct):
    sub = S["pairs"][(S["pairs"].target_fr == fr) & (S["pairs"].cell_type == ct)]
    mults = [m for m in AMPLITUDE_ORDER if (sub.multiplier == m).any()]
    if not mults:
        return
    D, f = S["PDB"][sig], S["freqs"]
    panels = {}
    for name, (a, b) in {"TIS - baseline": ("rid_tis", "rid_base"), "HFS - baseline": ("rid_hfs", "rid_base"),
                         "TIS - HFS": ("rid_tis", "rid_hfs")}.items():
        M = np.full((len(f), len(mults)), np.nan)
        for j, m in enumerate(mults):
            v = sub[sub.multiplier == m][[a, b]].dropna().astype(int)
            if len(v):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    M[:, j] = np.nanmean(D[v[a].to_numpy()] - D[v[b].to_numpy()], axis=0)
        panels[name] = M
    allv = np.concatenate([p[np.isfinite(p)] for p in panels.values()])
    if not len(allv):
        return
    vmax = max(np.percentile(np.abs(allv), 99), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    xs = np.arange(len(mults) + 1) - 0.5
    for ax, (name, M) in zip(axes, panels.items()):
        pcm = ax.pcolormesh(xs, np.r_[f - (f[1] - f[0]) / 2, f[-1] + (f[1] - f[0]) / 2], M, cmap=DIVERGING_CMAP,
                            vmin=-vmax, vmax=vmax, shading="flat")
        ax.set_xticks(range(len(mults)))
        ax.set_xticklabels([f"{m:g}" for m in mults])
        hlines(ax, fr)
        ax.set_title(name)
        ax.set_xlabel(amp_axis("Amplitude multiplier"))
    axes[0].set_ylabel("Frequency (Hz)")
    fig.colorbar(pcm, ax=axes, shrink=0.8).set_label("Mean power change (dB)")
    fig.suptitle(f"Frequency x amplitude - {SIGNAL_LABEL[sig]} - {ct}, {fr} Hz regime (shared colour scale, centred at 0)", fontsize=9)
    save_fig(fig, "heatmaps", fname("fig6_freq_x_amp", sig, ct, f"fr{fr}"))


# Figure 7
def fig7_summary(S, sig, fr, comp):
    d = S["dl"]
    d = d[(d.signal == sig) & (d.target_fr == fr) & (d.comparison == comp)]
    if d.empty:
        return
    order = [c for c in S["ct_order"] if (d.cell_type == c).any()]
    mults = [m for m in AMPLITUDE_ORDER if (d.multiplier == m).any()]
    freqs = primary_freqs(fr)
    mats = []
    for f in freqs:
        g = d[d.freq_hz == f].groupby(["cell_type", "multiplier"]).delta_db.mean()
        mats.append(np.array([[g.get((c, m), np.nan) for m in mults] for c in order]))
    allv = np.concatenate([m.ravel() for m in mats])
    if not np.isfinite(allv).any():
        return
    vmax = max(np.nanmax(np.abs(allv)), 1e-6)
    fig, axes = plt.subplots(1, 4, figsize=(3.0 * 4 + 1.2, 0.5 * len(order) + 1.8), sharey=True)
    for ax, f, M in zip(axes, freqs, mats):
        im = ax.imshow(M, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(mults)))
        ax.set_xticklabels([f"{m:g}" for m in mults])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.set_title(f"{f:g} Hz" + (" (regime)" if f == fr else ""))
        ax.set_xlabel(amp_axis("Amplitude multiplier"))
        if M.size <= 60:
            for (i, j), v in np.ndenumerate(M):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=axes, shrink=0.8).set_label(f"{comp} (dB)")
    fig.suptitle(f"Hypothesis summary - {SIGNAL_LABEL[sig]} - {fr} Hz regime - {comp}", fontsize=9)
    save_fig(fig, "heatmaps", fname("fig7_summary", sig, f"fr{fr}", comp))


# Figure 8
def fig8_dominant(S, fr):
    sub = S["pairs"][S["pairs"].target_fr == fr]
    mults = [m for m in AMPLITUDE_ORDER if (sub.multiplier == m).any()]
    if not mults:
        return
    dv, order = S["dom"][PRIMARY_SIGNAL], S["ct_order"]
    fig, axes = plt.subplots(1, len(mults), figsize=(2.6 * len(mults) + 0.5, 3.6), sharey=True, squeeze=False)
    fig2, axes2 = plt.subplots(1, len(mults), figsize=(2.9 * len(mults) + 0.5, 3.2), sharex=True, sharey=True, squeeze=False)
    lim = DOMINANT_RANGE_HZ
    for j, m in enumerate(mults):
        s = sub[sub.multiplier == m]
        Y = _pair_matrix(dv, s)
        for y in Y:
            axes[0, j].plot([0, 1, 2], y, color="0.6", lw=0.6, marker="o", ms=2.5, alpha=0.6)
        c, lo, hi, _ = mean_ci(Y)
        axes[0, j].errorbar([0, 1, 2], c, yerr=[c - lo, hi - c], color="k", lw=2, marker="D", capsize=3, zorder=5)
        for ref in (5, 10, 20, 30):
            axes[0, j].axhline(ref, color="0.8", lw=0.5, zorder=0)
        axes[0, j].set_xticks([0, 1, 2])
        axes[0, j].set_xticklabels([COND_NAME[c] for c in CONDITIONS])
        axes[0, j].set_title(f"{amp_lab(m)}")
        ax = axes2[0, j]
        for ct in order:
            q = s[s.cell_type == ct]
            Yq = _pair_matrix(dv, q)
            ax.scatter(Yq[:, 0], Yq[:, 2], s=10, alpha=0.7, color=ct_color(ct, order), lw=0, label=ct)
        ax.plot(lim, lim, "k-", lw=0.7)
        for ref in (5, 10, 20, 30):
            ax.axhline(ref, color="0.85", lw=0.5, ls="--", zorder=0)
            ax.axvline(ref, color="0.85", lw=0.5, ls="--", zorder=0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Baseline peak (Hz)")
        ax.set_title(f"{amp_lab(m)}")
    axes[0, 0].set_ylabel("Dominant frequency (Hz)")
    axes2[0, 0].set_ylabel("TIS peak (Hz)")
    axes2[0, -1].legend(fontsize=6, loc="lower right")
    fig.suptitle(f"Dominant frequency ({lim[0]:g}-{lim[1]:g} Hz), {SIGNAL_LABEL[PRIMARY_SIGNAL]}, {fr} Hz regime (all cell types)", fontsize=9)
    fig2.suptitle(f"Baseline vs TIS dominant frequency, {fr} Hz regime; black line = identity", fontsize=9)
    fig.tight_layout()
    fig2.tight_layout()
    save_fig(fig, "peak_frequency", fname("fig8_dominant_connected", PRIMARY_SIGNAL, f"fr{fr}"))
    save_fig(fig2, "peak_frequency", fname("fig8_dominant_scatter", PRIMARY_SIGNAL, f"fr{fr}"))


# Figure 9
def normalised_tc(S, rid):
    """band power over time in dB relative to the matched baseline steady-state mean (same estimator)."""
    b = S["base_of"].get(int(rid))
    if b is None:
        return None
    R = S["res"][int(rid)]
    a = 10 * np.log10((R["tc"].astype(float) + EPS) / (S["res"][b]["tc_steady_mean"][:, None] + EPS))
    if SMOOTH_FRAMES > 1:
        ok = np.isfinite(a)
        num = uniform_filter1d(np.where(ok, a, 0), SMOOTH_FRAMES, axis=1)
        den = uniform_filter1d(ok.astype(float), SMOOTH_FRAMES, axis=1)
        a = np.where(ok, num / np.maximum(den, 1e-9), np.nan)
    return a


def fig9_time(S, fr, ct):
    meta = S["meta"]
    m_all = meta[(meta.target_fr == fr) & (meta.cell_type == ct)]
    mults = [m for m in AMPLITUDE_ORDER if ((np.isclose(m_all.multiplier, m)) & (m_all.condition == TIS_LABEL)).any()]
    if not mults:
        return
    on, off = m_all.stim_onset_s.median(), m_all.stim_offset_s.median()
    fig, axes = plt.subplots(len(mults), 4, figsize=(11, 2.1 * len(mults) + 0.8), sharex=True, squeeze=False)
    for i, m in enumerate(mults):
        for cond in CONDITIONS:
            rids = (m_all[m_all.condition == BASELINE_LABEL].rid if cond == BASELINE_LABEL
                    else m_all[(m_all.condition == cond) & np.isclose(m_all.multiplier, m)].rid)
            arrs = [normalised_tc(S, r) for r in rids]
            arrs = [a for a in arrs if a is not None]
            if not arrs:
                continue
            shape = arrs[0].shape
            arrs = [a for a in arrs if a.shape == shape]
            t = S["res"][int(next(r for r in rids if normalised_tc(S, r) is not None and normalised_tc(S, r).shape == shape))]["spec_times"]
            A = np.stack(arrs)
            for j in range(4):
                c, lo, hi = band_summary(A[:, j, :])
                axes[i, j].fill_between(t, lo, hi, color=COLORS[cond], alpha=0.25, lw=0)
                axes[i, j].plot(t, c, color=COLORS[cond], lw=1.2, label=f"{COND_NAME[cond]} (n={A.shape[0]})" if j == 0 else None)
        for j, f in enumerate(primary_freqs(fr)):
            ax = axes[i, j]
            ax.axhline(0, color="k", lw=0.5)
            for tt in (on, off):
                if np.isfinite(tt):
                    ax.axvline(tt, color="k", ls="--", lw=0.8)
            if i == 0:
                ax.set_title(f"{f:g} Hz" + (" (regime)" if f == fr else ""))
        axes[i, 0].set_ylabel(f"{amp_lab(m)}\ndB vs baseline")
    for j in range(4):
        axes[-1, j].set_xlabel("Time (s)")
    axes[0, 0].legend(fontsize=6.5)
    fig.suptitle(f"Target-band power over time, spike-removed Vm - {ct}, {fr} Hz regime (normalised to matched baseline steady state; "
                 f"{'mean +/- 95% CI' if BAND_STAT == 'ci' else 'median + IQR'}; dashed = stim on/off)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "power_over_time", fname("fig9_power_time", PRIMARY_SIGNAL, ct, f"fr{fr}"))


# Figure 10
def fig10_phase(S, fr, mult):
    meta, res = S["meta"], S["res"]
    mt = meta.set_index("rid")
    fig = plt.figure(figsize=(11, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1.1])
    any_data = False
    cycle_ms = 1000.0 / BEAT_HZ
    for j, cond in enumerate(CONDITIONS):
        q = meta[(meta.target_fr == fr) & (meta.condition == cond)]
        if cond != BASELINE_LABEL:
            q = q[np.isclose(q.multiplier, mult)]
        rids = [int(r) for r in q.rid if len(res[int(r)]["phases_steady"])]
        allph = np.concatenate([res[r]["phases_steady"] for r in rids]) if rids else np.array([])
        axp = fig.add_subplot(gs[0, j], projection="polar")
        axh = fig.add_subplot(gs[1, j])
        axr = fig.add_subplot(gs[2, j])
        axp.set_title(f"{COND_NAME[cond]}\n{len(allph)} spikes, {len(rids)} recordings", fontsize=9)
        if len(allph) == 0:
            axh.text(0.5, 0.5, "no spikes / no beat phase", transform=axh.transAxes, ha="center")
            continue
        any_data = True
        h, e = np.histogram(allph, bins=24, range=(-np.pi, np.pi), density=True)
        centers = (e[:-1] + e[1:]) / 2
        axp.bar(centers, h, width=2 * np.pi / 24, color=COLORS[cond], alpha=0.7)
        z = np.mean(np.exp(1j * allph))
        axp.annotate("", xy=(np.angle(z), np.abs(z) * h.max()), xytext=(0, 0), arrowprops=dict(color="k", lw=2))
        axh.bar((centers + np.pi) / (2 * np.pi) * cycle_ms, h * 2 * np.pi, width=cycle_ms / 24, color=COLORS[cond], alpha=0.8)
        axh.axhline(1, color="k", ls=":", lw=0.6)
        axh.set_xlabel(f"Time within {cycle_ms:g} ms beat cycle (ms)")
        axh.set_ylabel("Density (uniform = 1)")
        axh.set_title(f"pooled vector strength = {abs(z):.3f}", fontsize=8)
        r0 = max(rids, key=lambda r: len(res[r]["phases_steady"]))
        sp = res[r0]["spike_t_s"].astype(float)
        ss = (sp >= mt.loc[r0].steady_start_s) & (sp <= mt.loc[r0].steady_end_s)
        cyc = np.floor(sp[ss] * BEAT_HZ).astype(int)
        cyc = cyc - cyc.min()
        axr.plot((res[r0]["phases_steady"] + np.pi) / (2 * np.pi) * cycle_ms, cyc, "|", color=COLORS[cond], ms=4)
        axr.set_xlim(0, cycle_ms)
        axr.set_xlabel("Time within beat cycle (ms)")
        axr.set_ylabel("Beat cycle #")
        axr.set_title(f"folded raster: {mt.loc[r0].cell_id}", fontsize=8)
    if not any_data:
        plt.close(fig)
        return
    fig.suptitle(f"Spike phase relative to the 20 Hz TIS envelope, {fr} Hz regime, multiplier {mult:g} (steady state). "
                 "Baseline and HFS have NO beat: their phase is taken against the TIS envelope timing of the matched "
                 "cell/multiplier (chance-level reference), so vector strength there is a null, not entrainment.", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "phase_locking", fname("fig10_phase", f"fr{fr}", f"m{mult:g}"))


def fig10_plv_summary(S, plv):
    regs = sorted(plv.target_fr.unique())
    pm = S["pairs"]
    fig, axes = plt.subplots(len(regs), len(AMPLITUDE_ORDER), figsize=(2.6 * len(AMPLITUDE_ORDER), 2.8 * len(regs)),
                             sharey=True, squeeze=False)
    for i, fr in enumerate(regs):
        for j, m in enumerate(AMPLITUDE_ORDER):
            ax = axes[i, j]
            s = pm[(pm.target_fr == fr) & np.isclose(pm.multiplier, m)]
            if s.empty:
                ax.axis("off")
                continue
            Y = _pair_matrix(S["plv_arr"], s)
            for y in Y:
                ax.plot([0, 1, 2], y, color="0.6", lw=0.5, marker="o", ms=2, alpha=0.6)
            c, lo, hi, _ = mean_ci(Y)
            ax.errorbar([0, 1, 2], c, yerr=[c - lo, hi - c], color="k", lw=2, marker="D", capsize=3, zorder=5)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels([COND_NAME[c] for c in CONDITIONS], fontsize=7)
            if i == 0:
                ax.set_title(f"{amp_lab(m)}")
            if j == 0:
                ax.set_ylabel(f"{fr} Hz regime\nVector strength")
    fig.suptitle("Vector strength vs 20 Hz beat phase per recording (steady state). PLV is biased upward for few spikes - see n_spikes in phase_locking.csv", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "phase_locking", "fig10_plv_connected")


# Subthreshold Vm modulation depth: tables, tests, figures, summary
MD_COMPS = {"TIS-baseline": (2, 0), "HFS-baseline": (1, 0), "TIS-HFS": (2, 1)}     # columns of the (base, HFS, TIS) matrix


def _signed_quadrature(pa, pb):
    """mV excess of band power pa over pb: sign(d) * sqrt(2|d|), d = pa - pb (NaN stays NaN)."""
    d = pa - pb
    return np.sign(d) * np.sqrt(2.0 * np.abs(d))


def build_md_tables(S, plv_arr):
    """Per-record table, paired (long) table and paired wide table of the 20 Hz Vm modulation depth."""
    res, meta, pairs = S["res"], S["meta"], S["pairs"]
    R = int(meta.rid.max()) + 1
    keys = ["md_power_mV2", "md_amp_mV", "md_p2p_mV", "md_amp_lockin_mV", "md_coherent_fraction", "md_vm_mean_mV", "md_vm_sd_mV"]
    V = {k: np.full(R, np.nan) for k in keys}
    for rid in meta.rid.astype(int):
        for k in keys:
            if k in res[rid]:
                V[k][rid] = res[rid][k]
    rec = meta[["rid", "cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation", "steady_dur_s",
                "n_spikes_steady", "rate_steady_hz", "removed_fraction"]].copy()
    for k in keys:
        rec[k[3:]] = V[k][rec.rid.to_numpy()]
    rec["vector_strength"] = plv_arr[rec.rid.to_numpy()]
    rec["subthreshold"] = rec.multiplier <= SUBTHRESHOLD_MAX_MULT
    rec["md_high_blanking"] = rec.removed_fraction > MD_MAX_REMOVED_FRACTION
    rec = rec.rename(columns={"amp_mV": "beat_amp_mV", "p2p_mV": "beat_p2p_mV", "amp_lockin_mV": "beat_amp_lockin_mV",
                              "power_mV2": "beat_power_mV2", "coherent_fraction": "coherent_fraction"})

    Pw = _pair_matrix(V["md_power_mV2"], pairs)                  # columns: baseline, HFS, TIS
    Rt = _pair_matrix(rec.set_index("rid").reindex(np.arange(R))["rate_steady_hz"].to_numpy(), pairs)
    Vs = _pair_matrix(plv_arr, pairs)
    Bl = _pair_matrix(rec.set_index("rid").reindex(np.arange(R))["removed_fraction"].to_numpy(), pairs)
    wide = pairs[["cell_id", "cell_type", "target_fr", "orientation", "multiplier", "rid_base", "rid_hfs", "rid_tis"]].copy()
    for j, c in enumerate(("base", "hfs", "tis")):
        wide[f"amp_{c}_mV"] = np.sqrt(2.0 * Pw[:, j])
        wide[f"rate_{c}_hz"] = Rt[:, j]
        wide[f"removed_fraction_{c}"] = Bl[:, j]
    wide["vector_strength_hfs"], wide["vector_strength_tis"] = Vs[:, 1], Vs[:, 2]
    wide["delta_rate_TIS_baseline_hz"] = Rt[:, 2] - Rt[:, 0]
    wide["delta_rate_HFS_baseline_hz"] = Rt[:, 1] - Rt[:, 0]
    wide["subthreshold"] = wide.multiplier <= SUBTHRESHOLD_MAX_MULT
    long_rows = []
    for comp, (a, b) in MD_COMPS.items():
        e = _signed_quadrature(Pw[:, a], Pw[:, b])
        d = wide[["cell_id", "cell_type", "target_fr", "orientation", "multiplier", "subthreshold"]].copy()
        d["comparison"] = comp
        d["amp_a_mV"], d["amp_b_mV"] = np.sqrt(2.0 * Pw[:, a]), np.sqrt(2.0 * Pw[:, b])
        d["excess_mV"] = e
        wide[f"excess_{comp}_mV"] = e
        long_rows.append(d[np.isfinite(e)])
    return rec, wide, pd.concat(long_rows, ignore_index=True)


def md_tests(long):
    """Wilcoxon signed-rank of the paired mV excess vs 0. Unit = cell (mean over orientations and, where the
    grouping does not split them, over regimes). Same MIN_N_TEST / BH rule as run_tests."""
    rows = []
    for keys in ([], ["cell_type"], ["target_fr"], ["cell_type", "target_fr"]):
        by = ["comparison", "multiplier"] + keys
        cell = long.groupby(by + ["cell_id"], as_index=False)["excess_mV"].mean()
        for k, g in cell.groupby(by):
            k = k if isinstance(k, tuple) else (k,)
            v = g["excess_mV"].dropna().to_numpy()
            r = dict(zip(by, k))
            r.setdefault("cell_type", "ALL")
            r.setdefault("target_fr", "all")
            r.update(n_cells=len(v), mean_excess_mV=float(np.mean(v)) if len(v) else np.nan,
                     median_excess_mV=float(np.median(v)) if len(v) else np.nan,
                     test="wilcoxon_signed_rank_vs_0", p_value=np.nan)
            if len(v) >= MIN_N_TEST and np.any(v != 0):
                try:
                    r["p_value"] = float(stats.wilcoxon(v).pvalue)
                except ValueError:
                    pass
            rows.append(r)
    t = pd.DataFrame(rows)
    t["p_fdr_bh"] = np.nan
    for _, idx in t.groupby("comparison").groups.items():
        t.loc[idx, "p_fdr_bh"] = bh(t.loc[idx, "p_value"].to_numpy())
    t["fdr_significant"] = t["p_fdr_bh"] < ALPHA
    return t


def fig11_md_amplitude(S, long):
    d = long[long.comparison.isin(["TIS-baseline", "HFS-baseline"])]
    if d.empty:
        return
    order, regs = S["ct_order"], sorted(d.target_fr.unique())
    panels = ["all"] + list(regs)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.8), sharey=True, squeeze=False)
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, pn in zip(axes[0], panels):
        dd = d if pn == "all" else d[d.target_fr == pn]
        for ct in order:
            for comp, ls in (("TIS-baseline", "-"), ("HFS-baseline", "--")):
                g = dd[(dd.cell_type == ct) & (dd.comparison == comp)]
                if g.empty:
                    continue
                cm = g.groupby(["cell_id", "multiplier"], as_index=False).excess_mV.mean()
                ax.scatter(cm.multiplier + rng.normal(0, 0.008, len(cm)), cm.excess_mV, s=6, color=ct_color(ct, order), alpha=0.25, lw=0)
                mm = cm.groupby("multiplier").excess_mV.mean()
                ax.plot(mm.index, mm.values, ls=ls, marker="o" if ls == "-" else "s", ms=3.5, lw=1.6, color=ct_color(ct, order))
        if np.isfinite(SUBTHRESHOLD_MAX_MULT):
            ax.axvspan(0, SUBTHRESHOLD_MAX_MULT + 0.05, color="0.92", zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title("all regimes" if pn == "all" else f"{pn} Hz regime")
        ax.set_xlabel(amp_axis("Amplitude multiplier (x threshold)"))
    axes[0, 0].set_ylabel(f"{BEAT_HZ:g} Hz Vm amplitude above baseline (mV, 0-to-peak)")
    h = [Line2D([], [], color=ct_color(c, order), lw=2) for c in order] + [Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")]
    axes[0, -1].legend(h, list(order) + ["TIS", "HFS"], fontsize=6.5, loc="best")
    fig.suptitle("Spike-removed Vm modulation depth at the beat (points: cells; lines: mean over cells; grey = below threshold amplitude)", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "modulation_depth", "fig11_md_vs_amplitude")


def fig12_md_vs_locking(S, wide):
    d = wide[wide.subthreshold & np.isfinite(wide["excess_TIS-baseline_mV"])]
    if d.empty:
        return
    order = S["ct_order"]
    mults = sorted(d.multiplier.unique())
    mk = dict(zip(mults, ["o", "s", "^", "D", "v"]))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9))
    for ct in order:
        for m in mults:
            g = d[(d.cell_type == ct) & np.isclose(d.multiplier, m)]
            if g.empty:
                continue
            kw = dict(s=14, alpha=0.6, lw=0, color=ct_color(ct, order), marker=mk[m])
            axes[0].scatter(g["excess_TIS-baseline_mV"], g.vector_strength_tis, **kw)
            axes[1].scatter(g["excess_TIS-baseline_mV"], g.delta_rate_TIS_baseline_hz, **kw)
    axes[0].set_ylabel("Spike vector strength vs 20 Hz beat")
    axes[1].set_ylabel("TIS - baseline firing rate (Hz)")
    axes[1].axhline(0, color="k", lw=0.6)
    for ax in axes:
        ax.set_xlabel(f"{BEAT_HZ:g} Hz Vm amplitude above baseline (mV)")
        ax.axvline(0, color="k", lw=0.6)
    h = [Line2D([], [], color=ct_color(c, order), marker="o", ls="", ms=5) for c in order] + \
        [Line2D([], [], color="0.3", marker=mk[m], ls="", ms=5) for m in mults]
    axes[1].legend(h, list(order) + [f"{amp_lab(m)}" for m in mults], fontsize=6.5, loc="best")
    fig.suptitle("Below threshold amplitude, TIS records: membrane modulation depth vs spike locking and rate change", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "modulation_depth", "fig12_md_vs_locking_and_rate")


def fig13_md_heatmap(S, long):
    d = long[long.comparison == "TIS-baseline"]
    if d.empty:
        return
    order, mults = S["ct_order"], sorted(d.multiplier.unique())
    regs = sorted(d.target_fr.unique())
    panels = ["all"] + list(regs)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 0.45 * len(order) + 1.8), sharey=True, squeeze=False)
    vmax = float(np.nanpercentile(np.abs(d.excess_mV), 98)) or 1.0
    for ax, pn in zip(axes[0], panels):
        dd = d if pn == "all" else d[d.target_fr == pn]
        M = np.full((len(order), len(mults)), np.nan)
        for i, ct in enumerate(order):
            for j, m in enumerate(mults):
                v = dd[(dd.cell_type == ct) & np.isclose(dd.multiplier, m)].excess_mV
                if len(v):
                    M[i, j] = v.mean()
        im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                            color="w" if M[i, j] < 0.6 * vmax else "k")
        ax.set_xticks(range(len(mults)))
        ax.set_xticklabels([f"{amp_lab(m)}" for m in mults], fontsize=7)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=7)
        ax.set_title("all regimes" if pn == "all" else f"{pn} Hz regime", fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), label="mean TIS - baseline amplitude (mV)", shrink=0.8)
    fig.suptitle(f"{BEAT_HZ:g} Hz spike-removed Vm amplitude above baseline, by cell type and amplitude (mean over records)", fontsize=8.5, y=1.05)
    save_fig(fig, "modulation_depth", "fig13_md_heatmap")


def write_md_summary(S, rec, long, tst):
    L, P = [], None
    P = L.append
    P("SUBTHRESHOLD Vm MODULATION DEPTH AT THE BEAT - AUTOMATIC SUMMARY")
    P("=" * 72)
    P(f"Signal: spike-removed Vm, steady state. Beat {BEAT_HZ:g} Hz, band +/-{MD_HALF_BW_HZ:g} Hz. Amplitudes are zero-to-peak mV;")
    P("peak-to-peak depth = 2 x amplitude (tables/vm_modulation_depth_records.csv). 'Excess' = signed quadrature difference of band power.")
    P("Absolute-field study: every simulated field is treated as below threshold amplitude.\n" if STUDY == "abs" else
      f"Below threshold amplitude = multiplier <= {SUBTHRESHOLD_MAX_MULT:g}; larger multipliers are shown as reference only.\n")
    t = rec[rec.condition == TIS_LABEL]
    P("1. Pooled TIS records: 20 Hz amplitude (mean mV) by amplitude, vs HFS and baseline records")
    pv = rec.groupby(["multiplier", "condition"]).beat_amp_mV.mean().unstack("condition")
    P(pv.reindex(columns=[c for c in CONDITIONS if c in pv.columns]).round(3).to_string())
    for comp in ("TIS-baseline", "TIS-HFS"):
        P(f"\n2. {comp}: mean signed excess amplitude (mV), cell type x multiplier, all regimes pooled (records)")
        d = long[long.comparison == comp]
        if d.empty:
            continue
        P(d.pivot_table(index="cell_type", columns="multiplier", values="excess_mV", aggfunc="mean")
           .reindex(S["ct_order"]).round(3).to_string())
        P("   n records:")
        P(d.pivot_table(index="cell_type", columns="multiplier", values="excess_mV", aggfunc="count")
           .reindex(S["ct_order"]).to_string())
    P("\n3. Peak-to-peak TIS-baseline depth (mV) = 2 x excess, below threshold amplitude, mean over records")
    d = long[(long.comparison == "TIS-baseline") & long.subthreshold]
    if len(d):
        P((2 * d.pivot_table(index="cell_type", columns="multiplier", values="excess_mV", aggfunc="mean")).reindex(S["ct_order"]).round(3).to_string())
    P("\n4. Coherence of the beat-band power (lock-in power / band power), TIS records")
    P(f"    median {t.coherent_fraction.median():.2f}, IQR {t.coherent_fraction.quantile(.25):.2f}-{t.coherent_fraction.quantile(.75):.2f}"
      f" (values near 1 = stationary 20 Hz tone; much lower = phase drift / broadband power in the band)")
    P("\n5. Quality flags")
    P(f"    records with > {100 * MD_MAX_REMOVED_FRACTION:.0f}% of the trace blanked by despiking: {int(rec.md_high_blanking.sum())} of {len(rec)} "
      f"({int(t.md_high_blanking.sum())} TIS). Their amplitude partly reflects interpolation across spikes (column md_high_blanking).")
    P(f"    records without a metric (excluded or error): {int(rec.beat_amp_mV.isna().sum())}")
    ok = tst[tst.p_value.notna()]
    P(f"\n6. Statistics: {len(ok)} of {len(tst)} Wilcoxon tests had n >= {MIN_N_TEST} cells (unit = cell); "
      f"{int(tst.fdr_significant.sum())} survive BH-FDR < {ALPHA:g}. Groups with fewer cells cannot be tested; see tables/vm_modulation_depth_statistics.csv.")
    P("    Records of one cell are not independent; a mixed model with cell as random effect is the proper test of cell-type contrasts.")
    with open(os.path.join(SPECTRAL_DIR, "modulation_depth_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    log("  wrote modulation_depth_summary.txt")


def run_modulation_depth(S, plv_arr):
    _, TAB_DIR, QC_DIR = _dirs()
    log("Vm modulation depth (mV) at the beat ...")
    rec, wide, long = build_md_tables(S, plv_arr)
    S["md_records"], S["md_pairs"], S["md_long"] = rec, wide, long
    rec.to_csv(os.path.join(TAB_DIR, "vm_modulation_depth_records.csv"), index=False)
    wide.to_csv(os.path.join(TAB_DIR, "vm_modulation_depth_paired_records.csv"), index=False)
    summarize(rec, ["target_fr", "cell_type", "multiplier", "condition"], "beat_amp_mV").to_csv(
        os.path.join(TAB_DIR, "vm_modulation_depth_amplitude_summary.csv"), index=False)
    summarize(long, ["comparison", "cell_type", "multiplier"], "excess_mV").to_csv(
        os.path.join(TAB_DIR, "vm_modulation_depth_excess_summary_pooled_regimes.csv"), index=False)
    summarize(long, ["comparison", "target_fr", "cell_type", "multiplier"], "excess_mV").to_csv(
        os.path.join(TAB_DIR, "vm_modulation_depth_excess_summary_by_regime.csv"), index=False)
    (long.groupby(["comparison", "cell_type", "cell_id", "multiplier"], as_index=False)
         .agg(excess_mV=("excess_mV", "mean"), n_records=("excess_mV", "size"))
         .to_csv(os.path.join(TAB_DIR, "vm_modulation_depth_per_cell.csv"), index=False))
    tst = md_tests(long)
    tst.to_csv(os.path.join(TAB_DIR, "vm_modulation_depth_statistics.csv"), index=False)
    rec[["rid", "cell_id", "condition", "multiplier", "target_fr", "beat_amp_mV", "beat_amp_lockin_mV", "coherent_fraction",
         "removed_fraction", "md_high_blanking"]].to_csv(os.path.join(QC_DIR, "vm_modulation_depth_qc.csv"), index=False)
    fig11_md_amplitude(S, long)
    fig12_md_vs_locking(S, wide)
    fig13_md_heatmap(S, long)
    write_md_summary(S, rec, long, tst)


# Interpretation report (numbers only; "significant" = FDR-corrected Wilcoxon actually run)
def write_report(S, stt, n_unmatched, n_missing):
    dl, L = S["dl"], []
    P = L.append
    sig = PRIMARY_SIGNAL

    def sel(comp, role, s=sig, **kw):
        d = dl[(dl.signal == s) & (dl.comparison == comp) & (dl.role == role)]
        for k, v in kw.items():
            d = d[d[k] == v]
        return d

    def line(comp, role, s=sig):
        rows = []
        for fr in sorted(dl.target_fr.unique()):
            for m in AMPLITUDE_ORDER:
                d = sel(comp, role, s, target_fr=fr, multiplier=m)
                if d.empty:
                    continue
                t = stt[(stt.signal == s) & (stt.comparison == comp) & (stt.target_fr == fr) & (stt.multiplier == m) &
                        (stt.cell_type == "ALL") & (stt.freq_hz == d.freq_hz.iloc[0])]
                tag = ("FDR<%.2f" % ALPHA if (len(t) and bool(t.fdr_significant.iloc[0])) else
                       ("n.s." if (len(t) and np.isfinite(t.p_value.iloc[0])) else "not tested"))
                rows.append(f"    {fr:>2} Hz regime, {amp_lab(m):<3}: median {d.delta_db.median():+6.2f} dB, "
                            f"{100 * (d.delta_db > 0).mean():4.0f}% of {len(d)} matched recordings > 0 [{tag}, pooled cells, Wilcoxon]")
        return rows
    P("TIS SPECTRAL ANALYSIS - AUTOMATIC SUMMARY")
    P("=" * 72)
    P("Numbers below are descriptive medians of matched dB differences (steady state).")
    P("'FDR<0.05' appears only where a paired Wilcoxon signed-rank test vs 0 was run on per-cell means")
    P(f"(n>={MIN_N_TEST} cells) and survived Benjamini-Hochberg correction; otherwise no significance is claimed.")
    P(f"Primary signal: {SIGNAL_LABEL[sig]}. Frequency resolution: {freq_resolution():.2f} Hz; target band +/-{TARGET_HALF_BW_HZ:g} Hz.\n")
    P("1. Does TIS increase ~20 Hz power relative to baseline?  (TIS - baseline, 20 Hz band)")
    L.extend(line("TIS-baseline", "beat"))
    P("\n2. Is the 20 Hz increase larger for TIS than for HFS?  (TIS - HFS, 20 Hz band)")
    L.extend(line("TIS-HFS", "beat"))
    P("\n3. Does TIS reduce power at the regime frequency?  (TIS - baseline, regime band)")
    L.extend(line("TIS-baseline", "regime"))
    P("\n4. 40 / 60 Hz (harmonics of the 20 Hz beat?)  (TIS - baseline)")
    for role in ("beat_h2", "beat_h3"):
        P(f"  {role}:")
        L.extend(line("TIS-baseline", role))
    P("  Caution: 60 Hz is also a common multiple of 30 Hz; 20 Hz is a harmonic of 5 and 10 Hz, so regime and beat bands are not independent there.")
    P("\n5. Amplitude dependence (Spearman rho of multiplier vs per-cell delta, 20 Hz, TIS - baseline)")
    for fr in sorted(dl.target_fr.unique()):
        d = sel("TIS-baseline", "beat", target_fr=fr).groupby(["cell_id", "multiplier"]).delta_db.mean().reset_index()
        if d.multiplier.nunique() > 2 and len(d) > 5:
            r, p = stats.spearmanr(d.multiplier, d.delta_db)
            P(f"    {fr:>2} Hz regime: rho = {r:+.2f} (p = {p:.3g}, n = {len(d)}; cell-multiplier pairs are not independent - descriptive)")
    P("\n6. Cell types ranked by mean 20 Hz change, TIS - baseline (all regimes/multipliers pooled)")
    P(sel("TIS-baseline", "beat").groupby("cell_type").delta_db.agg(["mean", "median", "count"]).sort_values("mean", ascending=False).round(2).to_string())
    P("\n7. Voltage vs spike timing: median 20 Hz change (TIS - baseline) by signal, and vector strength")
    for s in SIGNALS:
        d = dl[(dl.signal == s) & (dl.comparison == "TIS-baseline") & (dl.role == "beat")]
        P(f"    {SIGNAL_LABEL[s]:<18}: median {d.delta_db.median():+6.2f} dB (n={len(d)})")
    plv = S["plv"]
    if len(plv):
        g = plv.groupby("condition").vector_strength.median()
        P("    median vector strength vs 20 Hz beat (steady state): " + ", ".join(f"{COND_NAME[k]} {v:.3f}" for k, v in g.items()))
    P("\n8. Sustained vs onset transient: mean 20 Hz normalised power (dB vs baseline steady state), TIS")
    tr, ss = [], []
    meta = S["meta"]
    mt = meta.set_index("rid")
    for r in meta[(meta.condition == TIS_LABEL) & meta.stim_onset_s.notna()].rid:
        a = normalised_tc(S, r)
        if a is None:
            continue
        t, m = S["res"][int(r)]["spec_times"], mt.loc[int(r)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tr.append(np.nanmean(a[1][(t >= m.stim_onset_s) & (t < m.stim_onset_s + TRANSIENT_S)]))
            ss.append(np.nanmean(a[1][(t >= m.steady_start_s) & (t <= m.steady_end_s)]))
    if tr:
        P(f"    transient window ({TRANSIENT_S:g} s after onset): median {np.nanmedian(tr):+.2f} dB; steady state: median {np.nanmedian(ss):+.2f} dB (n={len(tr)})")
    else:
        P("    stimulation onset unknown -> cannot separate transient from steady state.")
    P("\n9. Influence of few recordings (20 Hz, TIS - baseline): mean vs median vs mean without the largest value")
    for fr in sorted(dl.target_fr.unique()):
        for m in AMPLITUDE_ORDER:
            d = sel("TIS-baseline", "beat", target_fr=fr, multiplier=m).delta_db.dropna().to_numpy()
            if len(d) > 3:
                P(f"    {fr:>2} Hz, {amp_lab(m):<3}: mean {d.mean():+.2f}, median {np.median(d):+.2f}, mean w/o max {np.sort(d)[:-1].mean():+.2f} dB (n={len(d)})")
    P("\n10. Data completeness")
    P(f"    missing (cell, regime, orientation, multiplier, condition) combinations: {n_missing}")
    P(f"    stimulation recordings without a matched baseline: {n_unmatched}")
    P(f"    recordings excluded during processing: {S['n_excluded']} (see quality_control/recordings_excluded.csv)")
    P("\nSee tables/statistics_wilcoxon_delta.csv for every test; unit = cell (mean over orientations).")
    with open(os.path.join(SPECTRAL_DIR, "interpretation_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    log("  wrote interpretation_report.txt")


# Main
def run_spectral_analysis():
    t_start = time.time()
    prepare_output()
    _, TAB_DIR, QC_DIR = _dirs()
    np.random.seed(RANDOM_SEED)
    manifest = load_manifest()
    manifest_u, excluded, missing, n_unm = validate_manifest(manifest)

    res_ = freq_resolution()
    log(f"Spectral settings: {PSD_METHOD}, window {PSD_WINDOW_S} s -> effective frequency resolution {res_:.2f} Hz "
        f"(bin spacing {1 / PSD_WINDOW_S:.2f} Hz); target band = f0 +/- {TARGET_HALF_BW_HZ:g} Hz")
    if TARGET_HALF_BW_HZ < res_ / 2:
        log(f"  WARNING: half-bandwidth {TARGET_HALF_BW_HZ} Hz < resolution/2 ({res_ / 2:.2f}); "
            "target bands are narrower than the resolution - increase TARGET_HALF_BW_HZ or PSD_WINDOW_S.")

    recs = manifest_u.sort_values("source_stimwave_path", na_position="last").to_dict("records")   # improves waveform cache hits
    log(f"Processing {len(recs)} recordings with {N_JOBS} threads ...")
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, N_JOBS)) as ex:
        for k, r in enumerate(ex.map(process_record, recs), 1):
            results[r["rid"]] = r
            if k % 25 == 0 or k == len(recs):
                print(f"  {k}/{len(recs)}", end="\r", flush=True)
    print()
    paths = manifest_u.set_index("rid")["path"]
    for rid, r in results.items():
        if r["status"] != "ok":
            excluded.append(dict(rid=rid, path=paths.loc[rid], reason=r["reason"]))
    pd.DataFrame(excluded, columns=["rid", "path", "reason"]).to_csv(os.path.join(QC_DIR, "recordings_excluded.csv"), index=False)
    ok_ids = [rid for rid, r in results.items() if r["status"] == "ok"]
    log(f"  {len(ok_ids)} usable, {len(excluded)} excluded (all listed with reasons)")
    if not ok_ids:
        raise SystemExit("No recording could be processed - see quality_control/recordings_excluded.csv")

    res = {rid: results[rid] for rid in ok_ids}
    scal = ["n_samples", "dt_ms", "fs_hz", "dt_max_dev_rel", "dt_constant", "duration_s", "t_start_s", "t_end_s",
            "interval_source", "stim_onset_s", "stim_offset_s", "steady_start_s", "steady_end_s", "steady_dur_s",
            "transient_s", "pre_dur_s", "post_dur_s", "n_spikes_total", "n_spikes_steady", "rate_total_hz",
            "rate_steady_hz", "n_removed_runs", "removed_ms_total", "removed_fraction",
            "n_crossings_within_1ms"]
    meta = manifest_u[manifest_u.rid.isin(ok_ids)].merge(
        pd.DataFrame([{**{"rid": i}, **{k: res[i].get(k, np.nan) for k in scal}} for i in ok_ids]), on="rid")
    ct_order = ordered_celltypes(meta.cell_type.unique())

    # QC tables
    meta[["rid", "cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation", "interval_source", "duration_s",
          "stim_onset_s", "stim_offset_s", "transient_s", "steady_start_s", "steady_end_s", "steady_dur_s", "pre_dur_s",
          "post_dur_s", "path"]].to_csv(os.path.join(QC_DIR, "analysis_intervals.csv"), index=False)
    meta[["rid", "cell_id", "target_fr", "multiplier", "condition", "orientation", "n_spikes_total", "n_removed_runs",
          "removed_ms_total", "removed_fraction", "n_crossings_within_1ms"]].to_csv(
        os.path.join(QC_DIR, "spike_removal_summary.csv"), index=False)
    pd.DataFrame([dict(spike_thresh_mV=SPIKE_THRESH_MV, refractory_ms=SPIKE_REFRACTORY_MS,
                       pre_ms=DESPIKE_PRE_MS, post_ms=DESPIKE_POST_MS)]).to_csv(
        os.path.join(QC_DIR, "spike_removal_parameters.csv"), index=False)

    # beat-cycle metrics (cycle occupancy, ISI, spike-free-cycle Vm, build-up of locking)
    cy_keys = sorted({k for i in ok_ids for k in res[i] if k.startswith("cy_") and k != "cy_error"})
    if cy_keys:
        cy = pd.DataFrame([{**{"rid": i}, **{k: res[i].get(k, np.nan) for k in cy_keys}} for i in ok_ids])
        meta[["rid", "cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation"]].merge(cy, on="rid").to_csv(
            os.path.join(TAB_DIR, "spike_cycle_metrics.csv"), index=False)

    # spectra matrices indexed by rid
    R = int(manifest.rid.max()) + 1
    freqs = res[ok_ids[0]]["psd_freqs"]
    P = {s: np.full((R, len(freqs)), np.nan) for s in SIGNALS}
    nspk = np.full(R, np.nan)
    for i in ok_ids:
        nspk[i] = res[i]["n_spikes_steady"]
        for s in SIGNALS:
            P[s][i] = res[i]["psd"][s]
    P["spike_rate"][nspk == 0] = np.nan                 # no spikes -> spike-train spectrum undefined (not 0 dB)
    PDB = {s: 10 * np.log10(P[s] + EPS) for s in SIGNALS}
    small = float(np.nanmean(P[PRIMARY_SIGNAL] < 1e3 * EPS))

    qc = ["DATA-QUALITY REPORT",
          f"recordings in manifest: {len(manifest)}; unique: {len(manifest_u)}; processed ok: {len(ok_ids)}; excluded: {len(excluded)}",
          f"sampling rate(s) Hz: {[float(x) for x in sorted(meta.fs_hz.round(3).unique())]}",
          f"constant time step in all recordings: {bool(meta.dt_constant.all())} (max relative deviation {meta.dt_max_dev_rel.max():.2e})",
          f"durations s: min {meta.duration_s.min():.3f}, max {meta.duration_s.max():.3f}; identical: {meta.duration_s.round(3).nunique() == 1}",
          f"steady-state durations s: min {meta.steady_dur_s.min():.3f}, max {meta.steady_dur_s.max():.3f}; identical: {meta.steady_dur_s.round(3).nunique() == 1}",
          f"interval source counts: {meta.interval_source.value_counts().to_dict()}",
          f"missing combinations: {len(missing)}; stimulation records without baseline: {n_unm}",
          f"frequency resolution: {res_:.3f} Hz ({PSD_METHOD}); EPS = {EPS:g}; "
          f"fraction of {PRIMARY_SIGNAL} PSD values within 1000x of EPS: {small:.2e}",
          "NaN voltage: recording excluded. Duplicates: first kept, rest excluded. Both listed in recordings_excluded.csv."]
    with open(os.path.join(QC_DIR, "data_quality_report.txt"), "w") as fh:
        fh.write("\n".join(qc))
    print("\n".join(qc))

    all_freqs = sorted({f for fr in meta.target_fr.unique() for f in targets_for(fr)})
    BP = {s: {f: band_mean(freqs, P[s], f) for f in all_freqs} for s in SIGNALS}
    PWDB = {(s, f): 10 * np.log10(BP[s][f] + EPS) for s in SIGNALS for f in all_freqs}
    pairs = build_pairs(meta)
    base_of = {}
    bl = (meta[meta.condition == BASELINE_LABEL].drop_duplicates(["cell_id", "target_fr", "orientation"])
          .set_index(["cell_id", "target_fr", "orientation"])["rid"])
    for r in meta.itertuples():
        if r.condition == BASELINE_LABEL:
            base_of[int(r.rid)] = int(r.rid)
        else:
            b = bl.get((r.cell_id, r.target_fr, r.orientation))
            if b is not None:
                base_of[int(r.rid)] = int(b)
    S = dict(res=res, meta=meta, manifest=manifest_u, pairs=pairs, freqs=freqs, PDB=PDB, BP=BP, PWDB=PWDB,
             all_freqs=all_freqs, ct_order=ct_order, base_of=base_of, n_excluded=len(excluded))

    # numerical tables
    ident = meta.set_index("rid").loc[ok_ids, ["cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation"]].reset_index()
    for s in SIGNALS:
        w = pd.DataFrame(P[s][ok_ids], columns=[f"f{f:.2f}Hz" for f in freqs])
        pd.concat([ident, w], axis=1).to_csv(os.path.join(TAB_DIR, f"psd_{s}_linear_wide.csv"), index=False)
    mi = meta.set_index("rid")
    rows = []
    for i in ok_ids:
        m = mi.loc[i]
        for f in targets_for(m.target_fr):
            for s in SIGNALS:
                rows.append(dict(rid=i, cell_id=m.cell_id, cell_type=m.cell_type, target_fr=m.target_fr, multiplier=m.multiplier,
                                 condition=m.condition, orientation=m.orientation, signal=s, freq_hz=f,
                                 role=role_of(f, m.target_fr), band_half_width_hz=TARGET_HALF_BW_HZ,
                                 power=BP[s][f][i], power_db=PWDB[(s, f)][i]))
    tp = pd.DataFrame(rows)
    tp.to_csv(os.path.join(TAB_DIR, "target_frequency_power_records.csv"), index=False)
    summarize(tp, ["signal", "target_fr", "cell_type", "multiplier", "condition", "freq_hz"], "power_db").to_csv(
        os.path.join(TAB_DIR, "target_frequency_power_db_summary.csv"), index=False)
    dl = build_delta_table(S)
    S["dl"] = dl
    dl.to_csv(os.path.join(TAB_DIR, "baseline_normalised_and_TIS_minus_HFS_records.csv"), index=False)
    summarize(dl, ["signal", "comparison", "target_fr", "cell_type", "multiplier", "freq_hz"], "delta_db").to_csv(
        os.path.join(TAB_DIR, "baseline_normalised_and_TIS_minus_HFS_summary.csv"), index=False)
    stt = run_tests(dl)
    stt.to_csv(os.path.join(TAB_DIR, "statistics_wilcoxon_delta.csv"), index=False)

    lo, hi = DOMINANT_RANGE_HZ
    km = (freqs >= lo) & (freqs <= hi)
    dom = {s: np.full(R, np.nan) for s in SIGNALS}
    for s in SIGNALS:
        for i in ok_ids:
            if np.isfinite(P[s][i][km]).all():
                dom[s][i] = freqs[km][np.argmax(P[s][i][km])]
    S["dom"] = dom
    dtab = meta[["rid", "cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation"]].copy()
    for s in SIGNALS:
        dtab[f"dominant_freq_hz_{s}"] = dom[s][dtab.rid.to_numpy()]
    dtab.to_csv(os.path.join(TAB_DIR, "dominant_frequency.csv"), index=False)
    meta[["rid", "cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation", "n_spikes_total", "n_spikes_steady",
          "rate_total_hz", "rate_steady_hz", "steady_dur_s"]].to_csv(os.path.join(TAB_DIR, "spike_counts_firing_rates.csv"), index=False)

    prow, plv_arr = [], np.full(R, np.nan)
    for i in ok_ids:
        ph = res[i]["phases_steady"]
        if len(ph) == 0:
            continue
        m = mi.loc[i]
        z = np.mean(np.exp(1j * ph))
        vs = float(np.abs(z))
        Z = len(ph) * vs ** 2
        p = float(np.clip(np.exp(-Z) * (1 + (2 * Z - Z ** 2) / (4 * len(ph))), 0, 1))
        plv_arr[i] = vs
        prow.append(dict(rid=i, cell_id=m.cell_id, cell_type=m.cell_type, target_fr=m.target_fr, multiplier=m.multiplier,
                         condition=m.condition, orientation=m.orientation, n_spikes=len(ph), vector_strength=vs,
                         preferred_phase_rad=float(np.angle(z) % (2 * np.pi)), rayleigh_p_approx=p,
                         phase_reference=("TIS waveform envelope of matched record" if m.condition != BASELINE_LABEL else
                                          "TIS envelope timing (reference only; no beat present in baseline)"),
                         phase_method=PHASE_METHOD))
    plv = pd.DataFrame(prow, columns=["rid", "cell_id", "cell_type", "target_fr", "multiplier", "condition", "orientation",
                                      "n_spikes", "vector_strength", "preferred_phase_rad", "rayleigh_p_approx", "phase_reference",
                                      "phase_method"])
    plv.to_csv(os.path.join(TAB_DIR, "phase_locking.csv"), index=False)
    # per-spike beat phases and the matching steady-state spike times, one array per rid.
    # Keys: "ph<rid>" (phase, rad) and "t<rid>" (spike time, s). Join to phase_locking.csv on rid for
    # cell_id / cell_type / target_fr / multiplier / condition. Nothing else in the pipeline reads this.
    _keep_ph = [i for i in ok_ids if len(res[i]["phases_steady"])]

    def _steady_spike_times(i):
        t = np.asarray(res[i]["spike_t_s"], float)
        return t[(t >= mi.loc[i].steady_start_s) & (t <= mi.loc[i].steady_end_s)].astype(np.float32)
    np.savez_compressed(
        os.path.join(TAB_DIR, "spike_phases_steady.npz"),
        **{f"ph{int(i)}": np.asarray(res[i]["phases_steady"], np.float32) for i in _keep_ph},
        **{f"t{int(i)}": _steady_spike_times(i) for i in _keep_ph})
    log(f"  wrote spike_phases_steady.npz ({len(_keep_ph)} recordings with spikes)")
    S["plv"], S["plv_arr"] = plv, plv_arr
    pd.DataFrame([dict(parameter=k, value=str(v)) for k, v in globals().items()
                  if k.isupper() and not k.startswith("_") and k != "MARKER"]).to_csv(
        os.path.join(TAB_DIR, "analysis_parameters.csv"), index=False)
    log("Tables written.")

    # figures
    regs = sorted(meta.target_fr.unique())
    log("Figure 1 + spike-detection diagnostics ...")
    removed_rows = []
    for fr in regs:
        r = find_rep_set(S, fr)
        if r is None:
            log(f"  Fig1: no complete baseline/HFS/TIS set for regime {fr} Hz at multiplier {REP_MULTIPLIER:g}")
            continue
        recs_rep = fig1_representative(S, fr, r)
        removed_rows += qc_spike_diagnostics(S, recs_rep, f"fr{fr}")
    pd.DataFrame(removed_rows, columns=["rid", "condition", "cell_id", "removed_start_ms", "removed_end_ms"]).to_csv(
        os.path.join(QC_DIR, "spike_removal_intervals_representative.csv"), index=False)
    log("Figure 2 (spectrograms) ...")
    acc = accumulate_spectrograms(S)
    for fr in regs:
        for ct in ct_order:
            fig2_spectrograms(S, acc, fr, ct)
    del acc
    log("Figures 3, 4, 6 ...")
    for fr in regs:
        for ct in ct_order:
            for s in FIG_SIGNALS:
                fig3_psd(S, s, fr, ct)
                fig4_connected(S, s, fr, ct)
            for s in HEATMAP_SIGNALS:
                fig6_heatmaps(S, s, fr, ct)
    log("Figures 5, 7, 8, 9, 10 ...")
    for s in FIG_SIGNALS:
        for role in ROLES:
            fig5_amplitude(S, s, role)
        for fr in regs:
            for comp in ("TIS-baseline", "HFS-baseline", "TIS-HFS"):
                fig7_summary(S, s, fr, comp)
    for fr in regs:
        fig8_dominant(S, fr)
        for ct in ct_order:
            fig9_time(S, fr, ct)
        for m in AMPLITUDE_ORDER:
            fig10_phase(S, fr, m)
    if len(plv):
        fig10_plv_summary(S, plv)
    write_report(S, stt, n_unm, len(missing))
    if MAKE_MODULATION_DEPTH:
        run_modulation_depth(S, plv_arr)
    log(f"Done in {(time.time() - t_start) / 60:.1f} min. Outputs: {SPECTRAL_DIR}")





# Stage 5: merge every CSV into one table and one workbook
def _flat(cols, prefix):
    return [prefix + "__".join(f"{c:g}Hz" if isinstance(c, (int, float, np.number)) and not isinstance(c, bool) else str(c)
                               for c in (col if isinstance(col, tuple) else (col,))) for col in cols]


def _read_if(path, **kw):
    return pd.read_csv(path, **kw) if os.path.isfile(path) else None


def build_master_records(tab_dir, qc_dir):
    """ONE row per analysed recording (rid), every record-level CSV joined on rid (or on the voltage path)."""
    iv = _read_if(os.path.join(qc_dir, "analysis_intervals.csv"))
    if iv is None:
        raise SystemExit("Stage 5 needs the spectral analysis outputs (analysis_intervals.csv not found).")
    M = iv.copy()
    man = _read_if(MANIFEST_CSV)
    if man is not None:
        extra = [c for c in ["exc_inh", "stim_amp", "exc", "inh", "voltage_format"] + PROV_COLS if c in man.columns]
        M = M.merge(man[["path"] + extra].drop_duplicates("path"), on="path", how="left")

    def join(df, cols, rename=None):
        nonlocal M
        if df is None:
            return
        d = df[["rid"] + [c for c in cols if c in df.columns]].drop_duplicates("rid")
        if rename:
            d = d.rename(columns=rename)
        M = M.merge(d, on="rid", how="left")

    join(_read_if(os.path.join(tab_dir, "spike_counts_firing_rates.csv")),
         ["n_spikes_total", "n_spikes_steady", "rate_total_hz", "rate_steady_hz"])
    join(_read_if(os.path.join(qc_dir, "spike_removal_summary.csv")),
         ["n_removed_runs", "removed_ms_total", "removed_fraction", "n_crossings_within_1ms"])
    join(_read_if(os.path.join(tab_dir, "phase_locking.csv")),
         ["n_spikes", "vector_strength", "preferred_phase_rad", "rayleigh_p_approx", "phase_method"],
         rename={"n_spikes": "n_spikes_phase"})
    dom = _read_if(os.path.join(tab_dir, "dominant_frequency.csv"))
    join(dom, [c for c in (dom.columns if dom is not None else []) if c.startswith("dominant_freq_hz_")])
    join(_read_if(os.path.join(tab_dir, "vm_modulation_depth_records.csv")),
         ["beat_power_mV2", "beat_amp_mV", "beat_p2p_mV", "beat_amp_lockin_mV", "coherent_fraction", "vm_mean_mV",
          "vm_sd_mV", "subthreshold", "md_high_blanking"])

    cyc = _read_if(os.path.join(tab_dir, "spike_cycle_metrics.csv"))                # beat-cycle metrics
    join(cyc, [c for c in (cyc.columns if cyc is not None else []) if c.startswith("cy_")])

    tp = _read_if(os.path.join(tab_dir, "target_frequency_power_records.csv"))     # band power (dB) per signal and frequency
    if tp is not None and len(tp):
        w = tp.pivot_table(index="rid", columns=["signal", "freq_hz"], values="power_db", aggfunc="first")
        w.columns = _flat(w.columns, "power_db__")
        M = M.merge(w.reset_index(), on="rid", how="left")
    dl = _read_if(os.path.join(tab_dir, "baseline_normalised_and_TIS_minus_HFS_records.csv"))   # paired dB changes
    if dl is not None and len(dl):
        dl["tag"] = dl.comparison.map({"TIS-baseline": "vs_baseline", "HFS-baseline": "vs_baseline", "TIS-HFS": "vs_hfs"})
        w = dl.pivot_table(index="rid_a", columns=["tag", "signal", "freq_hz"], values="delta_db", aggfunc="first")
        w.columns = _flat(w.columns, "delta_db_")
        w.index.name = "rid"
        M = M.merge(w.reset_index(), on="rid", how="left")
    pr = _read_if(os.path.join(tab_dir, "vm_modulation_depth_paired_records.csv"))              # paired mV excess
    if pr is not None and len(pr):
        parts = []
        for rid_col, ex_col, name in (("rid_tis", "excess_TIS-baseline_mV", "md_excess_vs_baseline_mV"),
                                      ("rid_hfs", "excess_HFS-baseline_mV", "md_excess_vs_baseline_mV"),
                                      ("rid_tis", "excess_TIS-HFS_mV", "md_excess_vs_hfs_mV")):
            d = pr[[rid_col, ex_col]].dropna()
            d.columns = ["rid", name]
            d["rid"] = d["rid"].astype(int)
            parts.append(d)
        for name in ("md_excess_vs_baseline_mV", "md_excess_vs_hfs_mV"):
            d = pd.concat([p for p in parts if name in p.columns]).drop_duplicates("rid")
            M = M.merge(d, on="rid", how="left")

    # paired firing rate (rate ratio and difference against the matched baseline / HFS record)
    key = ["cell_id", "target_fr", "orientation"]
    base = M[M.condition == BASELINE_LABEL].drop_duplicates(key).set_index(key)["rate_steady_hz"]
    M["baseline_rate_hz"] = [base.get(tuple(k), np.nan) for k in M[key].itertuples(index=False, name=None)]
    stim = M.multiplier > 0
    M["rate_delta_vs_baseline_hz"] = np.where(stim, M.rate_steady_hz - M.baseline_rate_hz, np.nan)
    M["rate_ratio_vs_baseline"] = np.where(stim & (M.baseline_rate_hz > 0), M.rate_steady_hz / M.baseline_rate_hz, np.nan)
    hf = M[M.condition == HFS_LABEL].drop_duplicates(key + ["multiplier"]).set_index(key + ["multiplier"])["rate_steady_hz"]
    is_tis = M.condition == TIS_LABEL
    M["hfs_rate_hz"] = [hf.get(tuple(k), np.nan) if t else np.nan
                        for k, t in zip(M[key + ["multiplier"]].itertuples(index=False, name=None), is_tis)]
    M["rate_delta_vs_hfs_hz"] = M.rate_steady_hz - M.hfs_rate_hz

    # H5-stage phase summary (Hilbert-envelope phase; a different phase method from vector_strength above)
    sp = _read_if(os.path.join(OUTPUT_DIR, "spike_phase_summary.csv"))
    if sp is not None:
        d = sp[["source_voltage_path", "phase_R", "rayleigh_p", "firing_rate_hz", "n_spikes", "baseline_firing_rate_hz"]].rename(
            columns={"source_voltage_path": "path", "phase_R": "h5_phase_R_hilbert", "rayleigh_p": "h5_rayleigh_p",
                     "firing_rate_hz": "h5_firing_rate_hz", "n_spikes": "h5_n_spikes",
                     "baseline_firing_rate_hz": "h5_baseline_firing_rate_hz"}).drop_duplicates("path")
        M = M.merge(d, on="path", how="left")
    cv = _read_if(os.path.join(OUTPUT_DIR, "processing_coverage_report.csv"))
    if cv is not None:
        d = cv[["source_voltage_path", "spike_phase_status", "spectrogram_status", "spectrogram_despiked_status"]].rename(
            columns={"source_voltage_path": "path", "spike_phase_status": "h5_spike_phase_status",
                     "spectrogram_status": "h5_spectrogram_status",
                     "spectrogram_despiked_status": "h5_spectrogram_despiked_status"}).drop_duplicates("path")
        M = M.merge(d, on="path", how="left")

    cond_rank = {BASELINE_LABEL: 0, HFS_LABEL: 1, TIS_LABEL: 2}
    M["_c"] = M.condition.map(cond_rank)
    M["_t"] = M.cell_type.map({c: i for i, c in enumerate(CELLTYPE_ORDER)}).fillna(99)
    M = M.sort_values(["_t", "cell_id", "target_fr", "orientation", "multiplier", "_c"]).drop(columns=["_c", "_t"])
    lead = ["rid", "cell_id", "cell_type", "target_fr", "orientation", "multiplier", "condition", "exc_inh", "stim_amp"]
    return M[[c for c in lead if c in M.columns] + [c for c in M.columns if c not in lead and c != "path"] + ["path"]]


def merge_all_csvs():
    print("\n[Stage 5/5] Merging all CSV outputs ...")
    tab_dir, qc_dir = os.path.join(SPECTRAL_DIR, "tables"), os.path.join(SPECTRAL_DIR, "quality_control")
    os.makedirs(MERGED_DIR, exist_ok=True)
    master = build_master_records(tab_dir, qc_dir)
    master.insert(1, "study", STUDY)
    master_path = os.path.join(MERGED_DIR, "merged_records.csv")
    master.to_csv(master_path, index=False)
    print(f"  merged_records.csv: {len(master)} records x {master.shape[1]} columns -> {master_path}")
    if not MAKE_MERGED_XLSX:
        return
    sources = [master_path]
    for d in (OUTPUT_DIR, tab_dir, qc_dir):
        sources += sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".csv"))
    xlsx_path = os.path.join(MERGED_DIR, "merged_results.xlsx")
    used, index_rows, sheets = set(), [], []
    for p in sources:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.startswith("psd_") and not INCLUDE_PSD_SHEETS:
            continue
        name, k = stem[:31], 1
        while name.lower() in used:
            k += 1
            name = f"{stem[:28]}_{k}"
        used.add(name.lower())
        sheets.append((name, p))
    try:
        import xlsxwriter  # noqa: F401
        engine = "xlsxwriter"
    except ImportError:
        engine = "openpyxl"
    with pd.ExcelWriter(xlsx_path, engine=engine) as xw:
        meta_rows = []
        for name, p in sheets:
            try:
                df = pd.read_csv(p)
            except pd.errors.EmptyDataError:
                continue
            if len(df) > 1_048_575 or df.shape[1] > 16_384:
                meta_rows.append(dict(sheet=name, source=os.path.relpath(p, OUTPUT_DIR), rows=len(df), columns=df.shape[1],
                                      note="too large for one Excel sheet; kept as CSV only"))
                continue
            df.to_excel(xw, sheet_name=name, index=False)
            meta_rows.append(dict(sheet=name, source=os.path.relpath(p, OUTPUT_DIR), rows=len(df), columns=df.shape[1], note=""))
        pd.DataFrame(meta_rows).to_excel(xw, sheet_name="README_index", index=False)
        xw.book.worksheets_objs.insert(0, xw.book.worksheets_objs.pop()) if engine == "xlsxwriter" else None
    print(f"  merged_results.xlsx: {len(meta_rows)} sheets (one per CSV, plus README_index) -> {xlsx_path}")



# Stage 6: extended analyses (reads merged/merged_records.csv)
#  6.1  statistics_rate_plv.csv          paired TIS-HFS tests for rate, PLV, PPC, 20 Hz Vm (pooled cells, BH-FDR)
#  6.2  peak_matched_*                    TIS vs HFS at the same peak field (HFS interpolated over its amplitudes)
#  6.3  locked_rate_and_cycles_*          locked spike rate (rate x PLV), spikes per beat cycle, cycle occupancy, ISI
#  6.4  spike_train_spectrum_*            spike-train power at 20/40/60 Hz, dominant frequency pulled to the beat
#  6.5  preferred_phase_*                 preferred beat phase by cell type, amplitude and regime
#  6.6  subthreshold_share_*              how much of the 20 Hz Vm modulation is explained by locked spikes;
#                                         spike-free-cycle Vm amplitude (direct subthreshold measure)
#  6.7  onset_field_*, matched_field_*    locking-onset field per cell (linear + sigmoid fit, bootstrap CI);
#                                         outcomes interpolated to matched absolute fields
#  6.8  onset_predictors_*                what predicts the onset field (threshold, baseline Vm, synaptic drive, rate)
#  6.9  activity_continuous_*             locking vs the achieved baseline rate (continuous)
#  6.10 mixed_model_summary.txt           mixed-effects models (needs statsmodels; skipped with a note otherwise)
#  6.11 locking_buildup_*                 build-up of locking after stimulation onset

EXT_MEASURES = ["rate_steady_hz", "vector_strength", "ppc", "beat_amp_mV", "beat_power_mV2", "n_spikes_phase",
                "preferred_phase_rad", "rayleigh_p_approx", "removed_fraction", "vm_mean_mV", "vm_sd_mV",
                "dominant_freq_hz_spike_rate", "md_excess_vs_hfs_mV", "md_excess_vs_baseline_mV", "locked_rate_hz",
                "spikes_per_cycle", "cy_frac_cycles_0", "cy_frac_cycles_1", "cy_frac_cycles_2plus",
                "cy_spikes_per_active_cycle", "cy_isi_cv", "cy_isi_beat_multiple_fraction", "cy_sf_amp_mV",
                "cy_sf_phase_rad", "cy_sf_n_cycles", "cy_sf_fraction_cycles"]


def _ext_dirs():
    return os.path.join(EXTENDED_DIR, "tables"), os.path.join(EXTENDED_DIR, "figures")


def _ext_save(fig, name):
    _, fd = _ext_dirs()
    for ext in FIG_FORMATS:
        fig.savefig(os.path.join(fd, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _ext_csv(df, name):
    td, _ = _ext_dirs()
    df.to_csv(os.path.join(td, name), index=False)


def _wil(v):
    """two-sided Wilcoxon signed-rank vs 0; NaN when n < MIN_N_TEST or all zero"""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < MIN_N_TEST or not np.any(v != 0):
        return np.nan
    try:
        return float(stats.wilcoxon(v).pvalue)
    except ValueError:
        return np.nan


def _spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, np.nan, int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def _circ_mean(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan, np.nan
    z = np.mean(np.exp(1j * a))
    return float(np.angle(z)), float(np.abs(z))


def _interp_curve(x, y, xq):
    """linear interpolation of y(x) at xq; NaN outside [min(x), max(x)]. x need not be sorted."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return np.full(np.shape(xq), np.nan)
    o = np.argsort(x[ok])
    xs, ys = x[ok][o], y[ok][o]
    return np.interp(xq, xs, ys, left=np.nan, right=np.nan)


def _thr_from_records(R):
    """cell_id -> TIS-peak threshold (V/m) from relative-study records: the per-carrier threshold of the
    wrapper provenance (amp_threshold_per_carrier) when present, else Amp_ folder value / multiplier (rounded to 0.01)."""
    st = R[(R.condition == TIS_LABEL) & (R.multiplier > 0)]
    exact = (pd.to_numeric(st["amp_threshold_per_carrier"], errors="coerce") if "amp_threshold_per_carrier" in st
             else pd.Series(np.nan, index=st.index))
    t = (exact * TIS_PEAK_PER_AMP).fillna(st.stim_amp * TIS_PEAK_PER_AMP / st.multiplier)
    return t.groupby(st.cell_id).median()


def _thr_from_relative_records(path):
    cols = set(pd.read_csv(path, nrows=0).columns)
    want = ["cell_id", "condition", "multiplier", "stim_amp", "amp_threshold_per_carrier"]
    return _thr_from_records(pd.read_csv(path, usecols=[c for c in want if c in cols]))


def _thr_from_csv(path):
    """per-cell TIS-peak activation threshold (V/m) from the thresholds CSV: amp_threshold (per carrier) x TIS_PEAK_PER_AMP.
    cell_id in the CSV is the Cell_<N> folder number (that is how run_threshold_simulation_abs.py selects the row)."""
    df = pd.read_csv(path)
    if "myelin" in df.columns:
        df = df[df["myelin"].astype(str).str.lower().isin(["true", "1"] if ABS_THRESHOLD_MYELIN else ["false", "0"])]
    if "freq2_Hz" in df.columns and ABS_THRESHOLD_FREQ2_HZ is not None:
        sub = df[np.isclose(df["freq2_Hz"].astype(float), ABS_THRESHOLD_FREQ2_HZ)]
        if len(sub):
            df = sub
    df = df.drop_duplicates("cell_id")
    return pd.Series({CELL_IDS[int(c) - 1]: float(a) * TIS_PEAK_PER_AMP
                      for c, a in zip(df["cell_id"], df["amp_threshold"]) if 1 <= int(c) <= len(CELL_IDS)})


def _cell_thresholds(M):
    """cell_id -> activation threshold as TIS peak field (V/m)."""
    if STUDY != "abs":
        return _thr_from_records(M)
    thr_csv = thr_rel = None
    if ABS_THRESHOLDS_CSV and os.path.isfile(ABS_THRESHOLDS_CSV):
        thr_csv = _thr_from_csv(ABS_THRESHOLDS_CSV)
    rel_path = os.path.join(RELATIVE_OUTPUT_DIR, MERGED_SUBDIR, "merged_records.csv")
    if os.path.isfile(rel_path):
        try:
            thr_rel = _thr_from_relative_records(rel_path)
        except Exception as e:
            log(f"  could not read thresholds from {rel_path}: {type(e).__name__}: {e}")
    if thr_csv is not None and thr_rel is not None:                      # consistency check of the cell numbering
        both = pd.concat([thr_csv.rename("csv"), thr_rel.rename("rel")], axis=1).dropna()
        if len(both):
            ratio = (both.csv / both.rel)
            log(f"  threshold check (CSV vs relative study) over {len(both)} cells: ratio median {ratio.median():.4f}, "
                f"min {ratio.min():.4f}, max {ratio.max():.4f}" + ("" if (ratio - 1).abs().max() < 0.01 else
                "   <-- WARNING: they disagree; check the cell_id numbering of the thresholds CSV"))
    log(f"  thresholds for the abs study: {'ABS_THRESHOLDS_CSV ' + str(ABS_THRESHOLDS_CSV) if thr_csv is not None else ''}"
        f"{'relative-study records ' + rel_path if thr_csv is None and thr_rel is not None else ''}")
    thr = thr_csv if thr_csv is not None else thr_rel
    if thr is None and "amp_threshold_per_carrier" in M and M.amp_threshold_per_carrier.notna().any():
        # last resort: the threshold recorded in the abs-run provenance
        log("  WARNING: no thresholds CSV / relative-study records; using amp_threshold_per_carrier from the abs-run "
            "provenance (check that the wrapper read the parallel-field thresholds).")
        thr = (pd.to_numeric(M.amp_threshold_per_carrier, errors="coerce") * TIS_PEAK_PER_AMP).groupby(M.cell_id).median()
    if thr is None:
        log("  WARNING: no thresholds available (set ABS_THRESHOLDS_CSV or run the relative study first): "
            "field/threshold columns and onset ratios will be NaN; all absolute-field analyses are unaffected.")
        return pd.Series(dtype=float)
    return thr


def ext_load():
    """merged_records.csv -> (records M, paired cell table C). C has one row per cell x regime x multiplier
    (mean over orientations) with tis_/hfs_/base_ columns for every measure in EXT_MEASURES."""
    path = os.path.join(MERGED_DIR, "merged_records.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"Stage 6 needs {path} (run stage 5 first).")
    M = pd.read_csv(path, low_memory=False)
    M["multiplier"] = M["multiplier"].round(4)
    if EXT_EXCLUDE_TARGET_FR:
        M = M[~M.target_fr.isin(EXT_EXCLUDE_TARGET_FR)]
    if EXCLUDE_CELL_IDS:                                      # also applied here so stage 6 can run on older outputs
        M = M[~M.cell_id.map(_cell_id_excluded)]
    M = M.reset_index(drop=True).copy()
    n, R = M.get("n_spikes_phase"), M.get("vector_strength")
    if n is not None and R is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            M["ppc"] = np.where(n > 1, (n * R ** 2 - 1) / (n - 1), np.nan)     # bias-corrected (pairwise phase consistency)
        M["locked_rate_hz"] = M.rate_steady_hz * R
    M["spikes_per_cycle"] = M.rate_steady_hz / BEAT_HZ
    # absolute fields: peak of the total field for each condition; TIS peak at threshold per cell
    per = np.where(M.condition == TIS_LABEL, TIS_PEAK_PER_AMP, np.where(M.condition == HFS_LABEL, HFS_PEAK_PER_AMP, 0.0))
    amp = M.stim_amp
    if "amp_per_carrier" in M:                                # exact amplitude from the provenance JSON
        amp = pd.to_numeric(M.amp_per_carrier, errors="coerce").fillna(amp)
    M["field_peak_vm"] = amp.fillna(0.0) * per
    st = M[(M.condition == TIS_LABEL) & (M.multiplier > 0)]
    thr = _cell_thresholds(M)
    M["threshold_peak_vm"] = M.cell_id.map(thr)
    # TIS peak field of the matched amplitude (all conditions). relative: multiplier x threshold; abs: the multiplier IS the field
    M["tis_peak_vm"] = M.multiplier * (1.0 if STUDY == "abs" else M.threshold_peak_vm)

    meas = [c for c in EXT_MEASURES + [c for c in M.columns if c.startswith(("delta_db_", "cy_buildup_"))] if c in M.columns]
    meas = list(dict.fromkeys(meas))
    key = ["cell_id", "cell_type", "target_fr", "multiplier"]
    num = M[key + ["condition"] + meas].copy()
    for c in meas:
        num[c] = pd.to_numeric(num[c], errors="coerce")
    g = num.groupby(key + ["condition"], as_index=False)[meas].mean()          # mean over orientations
    parts = {}
    for cond, pre in ((TIS_LABEL, "tis_"), (HFS_LABEL, "hfs_")):
        parts[pre] = g[g.condition == cond].drop(columns="condition").rename(columns={c: pre + c for c in meas})
    C = parts["tis_"].merge(parts["hfs_"], on=key, how="outer")
    b = (g[g.condition == BASELINE_LABEL].drop(columns=["condition", "multiplier"])
         .rename(columns={c: "base_" + c for c in meas}))
    C = C.merge(b, on=["cell_id", "cell_type", "target_fr"], how="left")
    C["threshold_peak_vm"] = C.cell_id.map(thr)
    C["tis_peak_vm"] = C.multiplier * (1.0 if STUDY == "abs" else C.threshold_peak_vm)
    C["field_x_threshold"] = C.tis_peak_vm / C.threshold_peak_vm          # also useful in abs mode: how far below threshold
    C["hfs_peak_vm"] = C.tis_peak_vm * HFS_PEAK_PER_AMP / TIS_PEAK_PER_AMP
    for c in ("exc", "inh"):
        if c in M.columns:
            C[c] = [v for v in C[["cell_id", "target_fr"]].merge(
                M.groupby(["cell_id", "target_fr"], as_index=False)[c].first(), on=["cell_id", "target_fr"], how="left")[c]]
    C = C.sort_values(["cell_type", "cell_id", "target_fr", "multiplier"]).reset_index(drop=True)
    C["report"] = C.multiplier <= EXT_REPORT_MAX_MULT + 1e-9
    return M, C


def _col(C, name):
    return C[name] if name in C.columns else pd.Series(np.nan, index=C.index)


# 6.1 paired tests for rate / PLV / PPC / Vm
def ext_basic_tests(C, L):
    rows = []
    for lab, col in (("firing rate (Hz)", "rate_steady_hz"), ("PLV", "vector_strength"), ("PPC", "ppc"),
                     ("20 Hz Vm amplitude (mV)", "beat_amp_mV"), ("locked spike rate (Hz)", "locked_rate_hz")):
        if "tis_" + col not in C.columns:
            continue
        for comp, a, b in (("TIS-HFS", "tis_", "hfs_"), ("TIS-baseline", "tis_", "base_"), ("HFS-baseline", "hfs_", "base_")):
            for (fr, m), g in C[C.report].groupby(["target_fr", "multiplier"]):
                d = (g[a + col] - g[b + col]).dropna().to_numpy()
                if not len(d):
                    continue
                rows.append(dict(measure=lab, comparison=comp, target_fr=fr, multiplier=m, n_cells=len(d),
                                 mean_a=float(g[a + col].mean()), mean_b=float(g[b + col].mean()),
                                 mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                                 n_positive=int((d > 0).sum()), p_value=_wil(d)))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_fdr_bh"] = np.nan
        for _, idx in t.groupby(["measure", "comparison"]).groups.items():
            t.loc[idx, "p_fdr_bh"] = bh(t.loc[idx, "p_value"].to_numpy())
        t["fdr_significant"] = t.p_fdr_bh < ALPHA
        _ext_csv(t, "statistics_rate_plv.csv")
        L.append("6.1 Paired tests (unit = cell, pooled cell types, Wilcoxon signed-rank, BH-FDR within measure x comparison)")
        s = t[t.comparison == "TIS-HFS"]
        for lab in s.measure.unique():
            q = s[s.measure == lab]
            L.append(f"    {lab}: TIS-HFS significant (FDR<{ALPHA:g}) in {int(q.fdr_significant.sum())} of {len(q)} regime x amplitude cells")
    return t


# 6.2 peak-matched TIS vs HFS
def ext_peak_matched(C, L):
    """HFS is RMS-matched to TIS, so its peak field is sqrt(2)/2 of the TIS peak. The HFS response is
    interpolated over the simulated HFS amplitudes to the peak field of each TIS amplitude."""
    out = []
    for col in ("rate_steady_hz", "beat_amp_mV", "vector_strength"):
        if "hfs_" + col not in C.columns:
            continue
        for (cid, ct, fr), g in C.groupby(["cell_id", "cell_type", "target_fr"]):
            base = g["base_" + col].iloc[0] if "base_" + col in g else np.nan
            x = np.r_[0.0, g.hfs_peak_vm.to_numpy()]
            y = np.r_[base, g["hfs_" + col].to_numpy()]
            yq = _interp_curve(x, y, g.tis_peak_vm.to_numpy())
            for (_, r), v in zip(g.iterrows(), yq):
                if not r.report:
                    continue
                out.append(dict(measure=col, cell_id=cid, cell_type=ct, target_fr=fr, multiplier=r.multiplier,
                                tis_peak_vm=r.tis_peak_vm, tis=r["tis_" + col], hfs_rms_matched=r["hfs_" + col],
                                hfs_peak_matched=v, baseline=base))
    P = pd.DataFrame(out)
    if P.empty:
        return P
    P["tis_minus_hfs_rms"] = P.tis - P.hfs_rms_matched
    P["tis_minus_hfs_peak"] = P.tis - P.hfs_peak_matched
    _ext_csv(P, "peak_matched_records.csv")
    rows = []
    for (ms, fr, m), g in P.groupby(["measure", "target_fr", "multiplier"]):
        r = dict(measure=ms, target_fr=fr, multiplier=m)
        for k in ("rms", "peak"):
            d = g[f"tis_minus_hfs_{k}"].dropna().to_numpy()
            r.update({f"n_{k}": len(d), f"mean_diff_{k}": float(d.mean()) if len(d) else np.nan,
                      f"n_positive_{k}": int((d > 0).sum()), f"p_{k}": _wil(d)})
        rows.append(r)
    S_ = pd.DataFrame(rows)
    for k in ("rms", "peak"):
        S_[f"p_fdr_{k}"] = np.nan
        for _, idx in S_.groupby("measure").groups.items():
            S_.loc[idx, f"p_fdr_{k}"] = bh(S_.loc[idx, f"p_{k}"].to_numpy())
    _ext_csv(S_, "peak_matched_summary.csv")
    d = P[P.measure == "rate_steady_hz"]
    regs = sorted(d.target_fr.unique())
    fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs), 3.4), sharey=True, squeeze=False)
    for ax, fr in zip(axes[0], regs):
        q = d[d.target_fr == fr]
        for col, color, lab, ls in (("tis", COLORS[TIS_LABEL], "TIS", "-"), ("hfs_rms_matched", COLORS[HFS_LABEL], "HFS, RMS-matched", "-"),
                                    ("hfs_peak_matched", COLORS[HFS_LABEL], "HFS, peak-matched (interp.)", "--")):
            pv = q.assign(v=q[col] - q.baseline).pivot_table(index="cell_id", columns="multiplier", values="v")
            c, lo, hi, _ = mean_ci(pv.to_numpy())
            ax.fill_between(pv.columns, lo, hi, color=color, alpha=0.12, lw=0)
            ax.plot(pv.columns, c, color=color, ls=ls, marker="o", ms=3.5, lw=1.6, label=lab)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{fr} Hz regime")
        ax.set_xlabel(amp_axis("TIS amplitude (x threshold)"))
    axes[0, 0].set_ylabel("Firing-rate change vs baseline (Hz)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("TIS vs HFS at the same RMS and at the same PEAK field (mean +/- 95% CI over cells)", fontsize=9)
    fig.tight_layout()
    _ext_save(fig, "peak_matched_rate")
    L.append("\n6.2 Peak-matched control (firing rate, TIS - HFS, Hz; mean over cells)")
    for r in S_[S_.measure == "rate_steady_hz"].itertuples():
        L.append(f"    {int(r.target_fr):>2} Hz, {amp_lab(r.multiplier):<4}: RMS-matched {r.mean_diff_rms:+6.2f} (p={r.p_rms:.3g});  "
                 f"peak-matched {r.mean_diff_peak:+6.2f} (p={r.p_peak:.3g}, n={r.n_peak})")
    return P


# 6.3 locked rate, spikes per cycle, cycle occupancy
def ext_locked_cycles(M, C, L):
    cols = [c for c in ("rate_steady_hz", "vector_strength", "ppc", "locked_rate_hz", "spikes_per_cycle", "cy_frac_cycles_0",
                        "cy_frac_cycles_1", "cy_frac_cycles_2plus", "cy_spikes_per_active_cycle", "cy_isi_cv",
                        "cy_isi_beat_multiple_fraction") if c in M.columns]
    d = M[(M.multiplier <= EXT_REPORT_MAX_MULT + 1e-9)]
    cell = d.groupby(["cell_type", "cell_id", "target_fr", "multiplier", "condition"], as_index=False)[cols].mean()
    rows = []
    for c in cols:
        s = summarize(cell, ["condition", "target_fr", "cell_type", "multiplier"], c)
        s.insert(0, "measure", c)
        rows.append(s)
    _ext_csv(pd.concat(rows, ignore_index=True), "locked_rate_and_cycles_summary.csv")
    has_cyc = "cy_frac_cycles_1" in cols
    t = cell[cell.condition == TIS_LABEL]
    regs = sorted(t.target_fr.unique())
    fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs), 3.4), sharey=True, squeeze=False)
    for ax, fr in zip(axes[0], regs):
        q = t[t.target_fr == fr]
        series = ((("cy_frac_cycles_0", "0.55", "no spike"), ("cy_frac_cycles_1", COLORS[TIS_LABEL], "1 spike"),
                   ("cy_frac_cycles_2plus", "#6a3d9a", ">= 2 spikes")) if has_cyc else
                  (("spikes_per_cycle", "0.3", "spikes per beat cycle (rate / beat)"), ("vector_strength", COLORS[TIS_LABEL], "PLV")))
        for col, color, lab in series:
            pv = q.pivot_table(index="cell_id", columns="multiplier", values=col)
            c, lo, hi, _ = mean_ci(pv.to_numpy())
            ax.fill_between(pv.columns, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(pv.columns, c, color=color, marker="o", ms=3.5, lw=1.6, label=lab)
        if not has_cyc:
            ax.axhline(1, color="k", ls=":", lw=0.6)
        ax.set_title(f"{fr} Hz regime")
        ax.set_xlabel(amp_axis("TIS amplitude (x threshold)"))
    axes[0, 0].set_ylabel("Fraction of beat cycles" if has_cyc else "Value")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("TIS: occupancy of the 20 Hz beat cycles (mean +/- 95% CI over cells)" if has_cyc else
                 "TIS: spikes per beat cycle and PLV (cycle occupancy columns absent - rerun stage 4)", fontsize=9)
    fig.tight_layout()
    _ext_save(fig, "cycle_occupancy")
    L.append("\n6.3 Locked spike rate (rate x PLV, Hz) and spikes per beat cycle, TIS, mean over cells")
    pv = t.pivot_table(index="target_fr", columns="multiplier", values="locked_rate_hz")
    L.append("    locked rate:\n" + pv.round(2).to_string())
    L.append("    spikes per cycle:\n" + t.pivot_table(index="target_fr", columns="multiplier", values="spikes_per_cycle").round(2).to_string())
    if has_cyc:
        for c in ("cy_frac_cycles_0", "cy_frac_cycles_1", "cy_frac_cycles_2plus"):
            L.append(f"    {c}:\n" + t.pivot_table(index="target_fr", columns="multiplier", values=c).round(2).to_string())
    else:
        L.append("    (cycle occupancy / ISI columns not in merged_records.csv: rerun stage 4 with this script version)")


# 6.4 spike-train spectrum
def ext_spike_spectrum(M, L):
    d = M[(M.multiplier <= EXT_REPORT_MAX_MULT + 1e-9)].copy()
    cols = [c for c in d.columns if c.startswith(("delta_db_vs_baseline__spike_rate__", "delta_db_vs_hfs__spike_rate__"))]
    rows = []
    for c in cols:
        s = summarize(d[d.multiplier > 0].groupby(["condition", "target_fr", "cell_type", "cell_id", "multiplier"], as_index=False)[c].mean(),
                      ["condition", "target_fr", "cell_type", "multiplier"], c)
        s.insert(0, "measure", c)
        rows.append(s)
    if rows:
        _ext_csv(pd.concat(rows, ignore_index=True), "spike_train_spectrum_summary.csv")
    if "dominant_freq_hz_spike_rate" in d.columns:
        d["dominant_at_beat"] = np.where(d.dominant_freq_hz_spike_rate.isna(), np.nan,
                                         ((d.dominant_freq_hz_spike_rate - BEAT_HZ).abs() <= TARGET_HALF_BW_HZ).astype(float))
        f = (d.groupby(["condition", "target_fr", "cell_type", "multiplier"], as_index=False)
             .agg(n=("dominant_at_beat", "count"), fraction_dominant_at_beat=("dominant_at_beat", "mean"),
                  median_dominant_hz=("dominant_freq_hz_spike_rate", "median")))
        _ext_csv(f, "spike_train_dominant_frequency.csv")
        pool = d.groupby(["condition", "target_fr", "multiplier"]).dominant_at_beat.mean().unstack("multiplier")
        L.append(f"\n6.4 Spike train: fraction of recordings whose dominant frequency ({DOMINANT_RANGE_HZ[0]:g}-{DOMINANT_RANGE_HZ[1]:g} Hz) is the beat +/-{TARGET_HALF_BW_HZ:g} Hz")
        L.append(pool.round(2).to_string())
        regs = sorted(d.target_fr.unique())
        fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs), 3.2), sharey=True, squeeze=False)
        for ax, fr in zip(axes[0], regs):
            for cond in (HFS_LABEL, TIS_LABEL):
                q = d[(d.target_fr == fr) & (d.condition == cond)].groupby("multiplier").dominant_at_beat.mean()
                ax.plot(q.index, q.values, color=COLORS[cond], marker="o", ms=3.5, lw=1.6, label=COND_NAME[cond])
            ax.set_title(f"{fr} Hz regime")
            ax.set_xlabel(amp_axis("Amplitude (x threshold)"))
            ax.set_ylim(-0.03, 1.03)
        axes[0, 0].set_ylabel("Fraction with dominant spike-train\nfrequency at the beat")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        _ext_save(fig, "spike_train_dominant_at_beat")


# 6.5 preferred phase
def ext_preferred_phase(M, L):
    need = {"preferred_phase_rad", "rayleigh_p_approx"}
    if not need.issubset(M.columns):
        return
    d = M[(M.condition == TIS_LABEL) & (M.multiplier <= EXT_REPORT_MAX_MULT + 1e-9) & (M.rayleigh_p_approx < ALPHA)].copy()
    d["phase_wrapped"] = (d.preferred_phase_rad + np.pi) % (2 * np.pi) - np.pi          # (-pi, pi], 0 = envelope peak
    rows = []
    for (fr, ct, m), g in d.groupby(["target_fr", "cell_type", "multiplier"]):
        mu, R = _circ_mean(g.phase_wrapped)
        rows.append(dict(target_fr=fr, cell_type=ct, multiplier=m, n_recordings=len(g), tis_peak_vm=float(g.tis_peak_vm.mean()),
                         mean_phase_rad=mu, mean_phase_deg=np.degrees(mu), mean_phase_ms=mu / (2 * np.pi) * 1000.0 / BEAT_HZ,
                         across_cell_resultant=R, circ_sd_deg=np.degrees(np.sqrt(-2 * np.log(R))) if R and R > 0 else np.nan))
    t = pd.DataFrame(rows)
    _ext_csv(t, "preferred_phase_summary.csv")
    order = ordered_celltypes(d.cell_type.unique())
    regs = sorted(d.target_fr.unique())
    fig, axes = plt.subplots(1, len(regs), figsize=(3.8 * len(regs), 3.4), sharey=True, squeeze=False)
    for ax, fr in zip(axes[0], regs):
        for ct in order:
            q = t[(t.target_fr == fr) & (t.cell_type == ct)].sort_values("tis_peak_vm")
            if len(q):
                ax.plot(q.tis_peak_vm, q.mean_phase_deg, marker="o", ms=3.5, lw=1.4, color=ct_color(ct, order), label=ct)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(f"{fr} Hz regime")
        ax.set_xlabel("TIS peak field (V/m)")
    axes[0, 0].set_ylabel("Preferred beat phase (deg; 0 = envelope peak,\nnegative = rising flank)")
    axes[0, -1].legend(fontsize=6)
    fig.tight_layout()
    _ext_save(fig, "preferred_phase_vs_field")
    L.append("\n6.5 Preferred phase of TIS spikes (deg; 0 = envelope peak, negative = before the peak), circular mean over recordings with Rayleigh p < alpha")
    pm = "phase_method" in M.columns and (M.phase_method.dropna() == "hilbert").any()
    if pm:
        L.append("    WARNING: these phases come from PHASE_METHOD='hilbert' (non-uniform in time). Rerun stage 4 with 'fixed_frequency'.")
    for fr in regs:
        q = d[d.target_fr == fr]
        pv = pd.DataFrame({m: {ct: np.degrees(_circ_mean(q[(q.cell_type == ct) & (q.multiplier == m)].phase_wrapped)[0]) for ct in order}
                           for m in sorted(q.multiplier.unique())})
        L.append(f"    {fr} Hz regime:\n" + pv.round(0).to_string())


# 6.6 subthreshold share of the 20 Hz Vm modulation
def ext_subthreshold_share(C, L):
    y = "tis_md_excess_vs_hfs_mV"
    if y not in C.columns or "tis_locked_rate_hz" not in C.columns:
        return
    d = C[C.multiplier <= SUBTHRESHOLD_MAX_MULT + 1e-9].dropna(subset=[y, "tis_locked_rate_hz", "tis_peak_vm"]).copy()
    rows = []
    for name, g in [("ALL", d)] + [(ct, g) for ct, g in d.groupby("cell_type")]:
        if len(g) < 6:
            continue
        r1, _, n = _spear(g[y], g.tis_locked_rate_hz)
        r2, _, _ = _spear(g[y], g.tis_peak_vm)
        X = np.column_stack([np.ones(len(g)), g.tis_locked_rate_hz, g.tis_peak_vm / 100.0])
        beta, *_ = np.linalg.lstsq(X, g[y].to_numpy(), rcond=None)
        pred = X @ beta
        ss = float(np.sum((g[y] - g[y].mean()) ** 2))
        b1, *_ = np.linalg.lstsq(X[:, :2], g[y].to_numpy(), rcond=None)
        res1 = g[y].to_numpy() - X[:, :2] @ b1
        rp, pp, _ = _spear(res1, g.tis_peak_vm)
        rows.append(dict(group=name, n=n, rho_excess_vs_locked_rate=r1, rho_excess_vs_field=r2,
                         ols_intercept_mV=beta[0], ols_mV_per_locked_Hz=beta[1], ols_mV_per_100Vm=beta[2],
                         r2_locked_plus_field=1 - float(np.sum((g[y] - pred) ** 2)) / ss if ss > 0 else np.nan,
                         r2_locked_only=1 - float(np.sum(res1 ** 2)) / ss if ss > 0 else np.nan,
                         rho_residual_vs_field=rp, p_residual_vs_field=pp))
    t = pd.DataFrame(rows)
    _ext_csv(t, "subthreshold_share_regression.csv")
    lo = d[d.tis_locked_rate_hz < LOW_LOCKED_RATE_HZ]
    L.append("\n6.6 Is the 20 Hz Vm modulation (TIS - HFS, quadrature mV) explained by locked spikes?")
    if len(t):
        a = t.iloc[0]
        L.append(f"    pooled: rho(excess, locked rate) = {a.rho_excess_vs_locked_rate:+.2f}; rho(excess, field) = {a.rho_excess_vs_field:+.2f}; "
                 f"R2 locked only = {a.r2_locked_only:.2f}, locked + field = {a.r2_locked_plus_field:.2f}; "
                 f"residual vs field rho = {a.rho_residual_vs_field:+.2f} (n = {int(a.n)})")
    L.append(f"    cells x amplitudes with locked rate < {LOW_LOCKED_RATE_HZ:g} Hz: n = {len(lo)}, mean excess = "
             f"{lo[y].mean():.3f} mV at mean field {lo.tis_peak_vm.mean():.0f} V/m  (upper bound of the spike-independent part)")
    order = ordered_celltypes(d.cell_type.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ct in order:
        g = d[d.cell_type == ct]
        axes[0].scatter(g.tis_locked_rate_hz, g[y], s=12, alpha=0.6, lw=0, color=ct_color(ct, order), label=ct)
        axes[1].scatter(g.tis_peak_vm, g[y], s=12, alpha=0.6, lw=0, color=ct_color(ct, order))
    axes[0].set_xlabel("Locked spike rate = rate x PLV (Hz)")
    axes[1].set_xlabel("TIS peak field (V/m)")
    axes[0].set_ylabel("20 Hz Vm excess, TIS - HFS (mV)")
    axes[0].legend(fontsize=6)
    fig.suptitle("Below threshold amplitude: spike-removed Vm modulation vs locked spiking and vs field", fontsize=9)
    fig.tight_layout()
    _ext_save(fig, "subthreshold_share_scatter")
    # direct measure: beat-cycle average of Vm in spike-free cycles
    if "tis_cy_sf_amp_mV" in C.columns and C.tis_cy_sf_amp_mV.notna().any():
        q = C[C.report].copy()
        q["sf_tis_minus_hfs_mV"] = q.tis_cy_sf_amp_mV - q.hfs_cy_sf_amp_mV
        q["sf_mV_per_100Vm"] = q.sf_tis_minus_hfs_mV / q.tis_peak_vm * 100.0
        s = pd.concat([summarize(q, ["target_fr", "cell_type", "multiplier"], c).assign(measure=c)
                       for c in ("tis_cy_sf_amp_mV", "hfs_cy_sf_amp_mV", "base_cy_sf_amp_mV", "sf_tis_minus_hfs_mV",
                                 "sf_mV_per_100Vm", "tis_cy_sf_fraction_cycles") if c in q.columns], ignore_index=True)
        _ext_csv(s, "spike_free_cycle_vm_summary.csv")
        _ext_csv(q[["cell_id", "cell_type", "target_fr", "multiplier", "tis_peak_vm", "tis_cy_sf_amp_mV", "hfs_cy_sf_amp_mV",
                    "sf_tis_minus_hfs_mV", "sf_mV_per_100Vm", "tis_cy_sf_n_cycles", "tis_cy_sf_phase_rad"]], "spike_free_cycle_vm_records.csv")
        tt = []
        for (fr, m), g in q.groupby(["target_fr", "multiplier"]):
            v = g.sf_tis_minus_hfs_mV.dropna()
            tt.append(dict(target_fr=fr, multiplier=m, n_cells=len(v), mean_tis_mV=g.tis_cy_sf_amp_mV.mean(),
                           mean_hfs_mV=g.hfs_cy_sf_amp_mV.mean(), mean_diff_mV=v.mean(), p_value=_wil(v)))
        tt = pd.DataFrame(tt)
        tt["p_fdr_bh"] = bh(tt.p_value.to_numpy())
        _ext_csv(tt, "spike_free_cycle_vm_statistics.csv")
        L.append("    spike-free beat cycles, 20 Hz Vm amplitude (mV): TIS / HFS (mean over cells)")
        for r in tt.itertuples():
            L.append(f"      {int(r.target_fr):>2} Hz, {amp_lab(r.multiplier):<4}: {r.mean_tis_mV:.3f} / {r.mean_hfs_mV:.3f}  (diff {r.mean_diff_mV:+.3f}, p={r.p_value:.3g}, n={r.n_cells})")
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for ct in order:
            g = q[q.cell_type == ct]
            ax.scatter(g.tis_peak_vm, g.sf_tis_minus_hfs_mV, s=12, alpha=0.6, lw=0, color=ct_color(ct, order), label=ct)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("TIS peak field (V/m)")
        ax.set_ylabel("Spike-free-cycle 20 Hz Vm amplitude,\nTIS - HFS (mV)")
        ax.legend(fontsize=6)
        fig.tight_layout()
        _ext_save(fig, "spike_free_cycle_vm_vs_field")
    else:
        L.append("    (spike-free-cycle Vm columns not in merged_records.csv: rerun stage 4 with this script version)")


# 6.7 onset field + matched absolute fields
def _sigmoid(x, top, e50, h, b):
    return b + (top - b) / (1.0 + (e50 / np.maximum(x, 1e-9)) ** h)


def _onset_one(x, y, b, thr):
    """(onset by linear interpolation, onset by sigmoid fit, fit parameters). x = TIS peak field, y = PLV."""
    out = dict(onset_linear_vm=np.nan, onset_sigmoid_vm=np.nan, fit_top=np.nan, fit_e50_vm=np.nan, fit_hill=np.nan, fit_rmse=np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return out
    o = np.argsort(x)
    x, y = x[o], y[o]
    xa, ya = np.r_[0.0, x], np.r_[b, y]
    for i in range(1, len(xa)):
        if ya[i] >= ONSET_PLV > ya[i - 1]:
            out["onset_linear_vm"] = float(xa[i - 1] + (ONSET_PLV - ya[i - 1]) / (ya[i] - ya[i - 1]) * (xa[i] - xa[i - 1]))
            break
    if len(x) >= 3 and np.nanmax(y) > b + 0.05:
        try:
            from scipy.optimize import curve_fit
            p0 = [min(1.0, max(np.nanmax(y), b + 0.1)), float(np.median(x)), 3.0]
            popt, _ = curve_fit(lambda xx, top, e50, h: _sigmoid(xx, top, e50, h, b), x, y, p0=p0,
                                bounds=([b + 0.05, x.min() / 4, 0.5], [1.0, x.max() * 4, 12.0]), maxfev=20000)
            top, e50, h = popt
            out.update(fit_top=float(top), fit_e50_vm=float(e50), fit_hill=float(h),
                       fit_rmse=float(np.sqrt(np.mean((_sigmoid(x, top, e50, h, b) - y) ** 2))))
            if top > ONSET_PLV > b:
                out["onset_sigmoid_vm"] = float(e50 * ((ONSET_PLV - b) / (top - ONSET_PLV)) ** (1.0 / h))
        except Exception:
            pass
    return out


def ext_onset_and_matched(C, L):
    rows = []
    for (cid, ct, fr), g in C.groupby(["cell_id", "cell_type", "target_fr"]):
        gf = g[g.multiplier <= EXT_FIT_MAX_MULT + 1e-9]
        thr = float(g.threshold_peak_vm.iloc[0])
        b = float(np.nanmean(gf.hfs_vector_strength)) if gf.hfs_vector_strength.notna().any() else float(g.base_vector_strength.iloc[0])
        r = dict(cell_id=cid, cell_type=ct, target_fr=fr, threshold_peak_vm=thr, null_plv=b, n_amplitudes=len(gf))
        r.update(_onset_one(gf.tis_peak_vm.to_numpy(float), gf.tis_vector_strength.to_numpy(float), b, thr))
        for k in ("linear", "sigmoid"):
            v = r[f"onset_{k}_vm"]
            r[f"onset_{k}_x_threshold"] = v / thr if np.isfinite(v) and thr > 0 else np.nan
            if np.isfinite(v) and v > thr * EXT_REPORT_MAX_MULT * 1.0001:      # reached only above the reported range
                r[f"onset_{k}_vm"] = r[f"onset_{k}_x_threshold"] = np.nan
        for c in ("base_rate_steady_hz", "base_vm_mean_mV", "base_vm_sd_mV", "exc", "inh"):
            r[c] = g[c].iloc[0] if c in g.columns else np.nan
        rows.append(r)
    O = pd.DataFrame(rows)
    _ext_csv(O, "onset_field_per_cell.csv")
    rng = np.random.default_rng(RANDOM_SEED)
    srows = []
    for k in ("linear", "sigmoid"):
        for (fr, ct), g in O.groupby(["target_fr", "cell_type"]):
            v = g[f"onset_{k}_vm"].dropna().to_numpy()
            r = dict(method=k, target_fr=fr, cell_type=ct, n_cells=len(g), n_reached=len(v),
                     mean_vm=float(v.mean()) if len(v) else np.nan, median_vm=float(np.median(v)) if len(v) else np.nan,
                     mean_x_threshold=float(g[f"onset_{k}_x_threshold"].mean()))
            if len(v) >= 3:
                bs = rng.choice(v, size=(N_BOOT, len(v)), replace=True).mean(1)
                r["boot_ci95_lo_vm"], r["boot_ci95_hi_vm"] = np.percentile(bs, [2.5, 97.5])
            srows.append(r)
    Sm = pd.DataFrame(srows)
    _ext_csv(Sm, "onset_field_summary.csv")
    crow = []
    for k in ("linear", "sigmoid"):
        for fr, g in O.groupby("target_fr"):
            r1, p1, n1 = _spear(g.threshold_peak_vm, g[f"onset_{k}_vm"])
            r2, p2, _ = _spear(g.threshold_peak_vm, g[f"onset_{k}_x_threshold"])
            crow.append(dict(method=k, target_fr=fr, n=n1, n_not_reached=int(g[f"onset_{k}_vm"].isna().sum()),
                             rho_threshold_vs_onset_vm=r1, p_vm=p1, rho_threshold_vs_onset_x_threshold=r2, p_x=p2,
                             mean_onset_vm=g[f"onset_{k}_vm"].mean(), mean_onset_x_threshold=g[f"onset_{k}_x_threshold"].mean()))
    Cr = pd.DataFrame(crow)
    _ext_csv(Cr, "onset_field_vs_threshold.csv")
    L.append(f"\n6.7 Locking-onset field (lowest TIS peak field with PLV >= {ONSET_PLV:g}, {'at any simulated field' if STUDY == 'abs' else f'at or below x{EXT_REPORT_MAX_MULT:g} threshold'})")
    for r in Cr.itertuples():
        L.append(f"    {r.method:<7} {int(r.target_fr):>2} Hz: mean {r.mean_onset_vm:6.1f} V/m = {r.mean_onset_x_threshold:.2f} x threshold; "
                 f"rho(threshold, onset V/m) = {r.rho_threshold_vs_onset_vm:+.2f}; rho(threshold, onset/threshold) = "
                 f"{r.rho_threshold_vs_onset_x_threshold:+.2f}; n = {r.n}, not reached = {r.n_not_reached}")
    order = ordered_celltypes(O.cell_type.unique())
    regs = sorted(O.target_fr.unique())
    fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs), 3.5), sharex=True, sharey=True, squeeze=False)
    for ax, fr in zip(axes[0], regs):
        g = O[O.target_fr == fr]
        for ct in order:
            q = g[g.cell_type == ct]
            ax.scatter(q.threshold_peak_vm, q.onset_sigmoid_vm.fillna(q.onset_linear_vm), s=16, alpha=0.75, lw=0, color=ct_color(ct, order), label=ct)
        lim = np.nanmax(g.threshold_peak_vm) * 1.05
        for sl in (1.0, 0.5, 0.25):
            ax.plot([0, lim], [0, sl * lim], color="0.75", lw=0.6, ls="--")
        ax.set_title(f"{fr} Hz regime")
        ax.set_xlabel("Activation threshold (V/m, TIS peak)")
    axes[0, 0].set_ylabel(f"Onset field, PLV = {ONSET_PLV:g} (V/m)")
    axes[0, -1].legend(fontsize=6)
    fig.suptitle("Locking-onset field vs activation threshold (one point per cell; dashed: 1.0, 0.5, 0.25 x threshold)", fontsize=9)
    fig.tight_layout()
    _ext_save(fig, "onset_field_vs_threshold")

    # matched absolute fields
    spec = [("plv", "tis_vector_strength", "base_vector_strength", False), ("ppc", "tis_ppc", "base_ppc", False),
            ("rate_change_hz", "tis_rate_steady_hz", "base_rate_steady_hz", True),
            ("tis_minus_hfs_rate_hz", ("tis_rate_steady_hz", "hfs_rate_steady_hz"), None, False),
            ("vm_excess_tis_minus_hfs_mV", "tis_md_excess_vs_hfs_mV", None, False),
            ("locked_rate_hz", "tis_locked_rate_hz", "base_locked_rate_hz", False)]
    mrows = []
    for (cid, ct, fr), g in C[C.report].groupby(["cell_id", "cell_type", "target_fr"]):
        thr = float(g.threshold_peak_vm.iloc[0])
        x = np.r_[0.0, g.tis_peak_vm.to_numpy(float)]
        for name, col, bcol, minus_base in spec:
            if isinstance(col, tuple):
                if not all(c in g.columns for c in col):
                    continue
                y, y0 = (g[col[0]] - g[col[1]]).to_numpy(float), 0.0
            else:
                if col not in g.columns:
                    continue
                y = g[col].to_numpy(float)
                y0 = float(g[bcol].iloc[0]) if (bcol and bcol in g.columns) else 0.0
                if minus_base:
                    y, y0 = y - y0, 0.0
            for E in MATCHED_FIELDS_VM:
                if E <= thr * EXT_REPORT_MAX_MULT * 1.0001:
                    mrows.append(dict(measure=name, cell_id=cid, cell_type=ct, target_fr=fr, field_vm=E,
                                      value=float(_interp_curve(x, np.r_[y0, y], E)), threshold_peak_vm=thr,
                                      below_subthreshold_max=E <= thr * SUBTHRESHOLD_MAX_MULT))
    Mf = pd.DataFrame(mrows)
    if len(Mf):
        _ext_csv(Mf, "matched_field_records.csv")
        s = summarize(Mf, ["measure", "target_fr", "cell_type", "field_vm"], "value")
        s["reported"] = s.n >= MATCHED_MIN_CELLS
        _ext_csv(s, "matched_field_summary.csv")
        q = s[(s.measure == "plv") & s.reported]
        L.append(f"    PLV at matched absolute fields (mean over cells; shown when >= {MATCHED_MIN_CELLS} cells have a threshold at or above the field)")
        for fr in regs:
            L.append(f"    {fr} Hz regime:\n" + q[q.target_fr == fr].pivot_table(index="cell_type", columns="field_vm", values="mean")
                     .reindex(order).round(2).to_string())
    return O


# 6.8 predictors of the onset field
def ext_onset_predictors(O, L):
    if O is None or O.empty:
        return
    y = O.onset_sigmoid_vm.fillna(O.onset_linear_vm)
    d = O.assign(log_onset=np.log10(y), log_threshold=np.log10(O.threshold_peak_vm),
                 log_exc=np.log10(O.exc.where(O.exc > 0)) if "exc" in O else np.nan,
                 log_inh=np.log10(O.inh.where(O.inh > 0)) if "inh" in O else np.nan)
    preds = [c for c in ("log_threshold", "base_vm_mean_mV", "base_vm_sd_mV", "base_rate_steady_hz", "log_exc", "log_inh")
             if c in d.columns and d[c].notna().sum() >= 6]
    rows = []
    for fr, g in d.groupby("target_fr"):
        for c in preds:
            r, p, n = _spear(g[c], g.log_onset)
            rows.append(dict(target_fr=fr, model="univariate_spearman", predictor=c, n=n, rho=r, p_value=p))
        q = g.dropna(subset=["log_onset"] + preds)
        use = [c for c in preds if q[c].std() > 0]
        if len(q) >= len(use) + 4 and use:
            Z = (q[use] - q[use].mean()) / q[use].std()
            yy = (q.log_onset - q.log_onset.mean()) / q.log_onset.std()
            X = np.column_stack([np.ones(len(q)), Z.to_numpy()])
            beta, *_ = np.linalg.lstsq(X, yy.to_numpy(), rcond=None)
            r2 = 1 - float(np.sum((yy - X @ beta) ** 2)) / float(np.sum(yy ** 2))
            for c, bta in zip(use, beta[1:]):
                rows.append(dict(target_fr=fr, model="multiple_ols_standardised", predictor=c, n=len(q), beta_std=float(bta), r2_model=r2))
    t = pd.DataFrame(rows, columns=["target_fr", "model", "predictor", "n", "rho", "p_value", "beta_std", "r2_model"])
    _ext_csv(t, "onset_predictors.csv")
    L.append("\n6.8 Predictors of log10(onset field): Spearman rho per regime (descriptive; cells of one type are not independent)")
    u = t[t.model == "univariate_spearman"]
    if len(u):
        L.append(u.pivot_table(index="predictor", columns="target_fr", values="rho").round(2).to_string())
    m = t[t.model == "multiple_ols_standardised"]
    if len(m):
        L.append("    standardised multiple regression (beta), R2 per regime: "
                 + ", ".join(f"{int(fr)} Hz R2={g.r2_model.iloc[0]:.2f}" for fr, g in m.groupby("target_fr")))
        L.append(m.pivot_table(index="predictor", columns="target_fr", values="beta_std").round(2).to_string())


# 6.9 ongoing activity as a continuous variable
def ext_activity_continuous(C, L):
    d = C[C.report & C.tis_vector_strength.notna() & (C.base_rate_steady_hz > 0)].copy()
    if d.empty:
        return
    d["log_base_rate"] = np.log10(d.base_rate_steady_hz)
    rows = []
    for m, g in d.groupby("multiplier"):
        r, p, n = _spear(g.base_rate_steady_hz, g.tis_vector_strength)
        sl = []
        for cid, q in g.groupby("cell_id"):                       # within-cell slope across regimes
            if q.target_fr.nunique() >= 2 and np.ptp(q.log_base_rate) > 0:
                sl.append(np.polyfit(q.log_base_rate, q.tis_vector_strength, 1)[0])
        sl = np.asarray(sl, float)
        rows.append(dict(multiplier=m, n_points=n, rho_plv_vs_baseline_rate=r, p_rho=p, n_cells_slope=len(sl),
                         mean_within_cell_slope_plv_per_decade=float(sl.mean()) if len(sl) else np.nan,
                         n_negative_slopes=int((sl < 0).sum()), p_slope_wilcoxon=_wil(sl)))
    t = pd.DataFrame(rows)
    _ext_csv(t, "activity_continuous.csv")
    L.append("\n6.9 Locking vs ACHIEVED baseline rate (continuous). Within-cell slope = change in PLV per 10-fold increase in baseline rate")
    for r in t.itertuples():
        L.append(f"    {amp_lab(r.multiplier):<4}: rho = {r.rho_plv_vs_baseline_rate:+.2f} (n = {r.n_points}); within-cell slope "
                 f"{r.mean_within_cell_slope_plv_per_decade:+.2f} per decade, negative in {r.n_negative_slopes} of {r.n_cells_slope} cells (p = {r.p_slope_wilcoxon:.3g})")
    order = ordered_celltypes(d.cell_type.unique())
    mults = sorted(d.multiplier.unique())
    fig, axes = plt.subplots(1, len(mults), figsize=(3.2 * len(mults), 3.3), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], mults):
        g = d[d.multiplier == m]
        for cid, q in g.groupby("cell_id"):
            q = q.sort_values("base_rate_steady_hz")
            ax.plot(q.base_rate_steady_hz, q.tis_vector_strength, color=ct_color(q.cell_type.iloc[0], order), lw=0.7, alpha=0.6, marker="o", ms=2.5)
        ax.set_xscale("log")
        ax.set_title(f"{amp_lab(m)}")
        ax.set_xlabel("Achieved baseline rate (Hz)")
    axes[0, 0].set_ylabel("PLV under TIS")
    axes[0, -1].legend([Line2D([], [], color=ct_color(c, order), lw=2) for c in order], order, fontsize=6)
    fig.suptitle("Phase locking vs achieved baseline firing rate (one line per cell)", fontsize=9)
    fig.tight_layout()
    _ext_save(fig, "plv_vs_baseline_rate")


# 6.10 mixed-effects models
def ext_mixed_models(M, L):
    try:
        import statsmodels.formula.api as smf
    except Exception:
        L.append("\n6.10 Mixed-effects models: SKIPPED (statsmodels not installed; `pip install statsmodels`).")
        return
    d = M[(M.multiplier > 0) & (M.multiplier <= EXT_REPORT_MAX_MULT + 1e-9) & M.vector_strength.notna()].copy()
    d = d.merge(M[M.condition == BASELINE_LABEL].groupby(["cell_id", "target_fr"], as_index=False).rate_steady_hz.mean()
                .rename(columns={"rate_steady_hz": "base_rate"}), on=["cell_id", "target_fr"], how="left")
    d = d[(d.base_rate > 0) & (d.tis_peak_vm > 0)]
    d["plv_z"] = np.arctanh(np.clip(d.vector_strength, 0, 0.999))            # variance-stabilised
    d["log_field"] = np.log10(d.tis_peak_vm)
    d["log_base_rate"] = np.log10(d.base_rate)
    d["is_tis"] = (d.condition == TIS_LABEL).astype(int)
    out = ["MIXED-EFFECTS MODELS (random intercept per cell; response = atanh(PLV))", "=" * 72]
    for title, formula, data in (
            ("A. TIS vs HFS: envelope effect and its dependence on field and ongoing activity",
             "plv_z ~ is_tis * log_field + is_tis * log_base_rate", d),
            ("B. TIS only: field, ongoing activity and cell type",
             "plv_z ~ log_field * log_base_rate + C(cell_type)", d[d.is_tis == 1])):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm(formula, data, groups=data["cell_id"]).fit(reml=True)
            out += ["", title, formula, str(fit.summary())]
        except Exception as e:
            out += ["", title, f"model failed: {type(e).__name__}: {e}"]
    with open(os.path.join(EXTENDED_DIR, "mixed_model_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    L.append("\n6.10 Mixed-effects models written to mixed_model_summary.txt")


# 6.11 build-up of locking after onset
def ext_buildup(M, L):
    lock = sorted([c for c in M.columns if c.startswith("cy_buildup_lock_")], key=lambda c: int(c.rsplit("_", 1)[-1]))
    if not lock:
        L.append("\n6.11 Build-up of locking: columns not in merged_records.csv (rerun stage 4 with this script version).")
        return
    d = M[(M.multiplier > 0) & (M.multiplier <= EXT_REPORT_MAX_MULT + 1e-9)]
    edges = BUILDUP_EDGES_S
    rows = []
    for (cond, fr, m), g in d.groupby(["condition", "target_fr", "multiplier"]):
        cell = g.groupby("cell_id")[lock + [c.replace("lock", "n") for c in lock]].mean()
        for k, c in enumerate(lock):
            v = cell[c].dropna()
            rows.append(dict(condition=cond, target_fr=fr, multiplier=m, window_start_s=edges[k], window_end_s=edges[k + 1],
                             n_cells=len(v), mean_lock_index=v.mean(), sem=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                             mean_spikes_in_window=cell[c.replace("lock", "n")].mean()))
        v = g.groupby("cell_id").vector_strength.mean().dropna()
        rows.append(dict(condition=cond, target_fr=fr, multiplier=m, window_start_s=TRANSIENT_S, window_end_s=np.nan, n_cells=len(v),
                         mean_lock_index=v.mean(), sem=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan, mean_spikes_in_window=np.nan))
    t = pd.DataFrame(rows)
    _ext_csv(t, "locking_buildup_summary.csv")
    q = t[(t.condition == TIS_LABEL) & t.window_end_s.notna()]
    regs, mults = sorted(q.target_fr.unique()), sorted(q.multiplier.unique())
    fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs), 3.3), sharey=True, squeeze=False)
    cm = plt.get_cmap("viridis")
    for ax, fr in zip(axes[0], regs):
        for j, m in enumerate(mults):
            g = q[(q.target_fr == fr) & (q.multiplier == m)]
            x = (g.window_start_s + g.window_end_s) / 2
            ax.errorbar(x, g.mean_lock_index, yerr=g["sem"], color=cm(j / max(1, len(mults) - 1)), marker="o", ms=3.5, lw=1.4, capsize=2, label=f"{amp_lab(m)}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{fr} Hz regime")
        ax.set_xlabel("Time after stimulation onset (s)")
    axes[0, 0].set_ylabel("Locking index\n(mean cos of phase - steady preferred phase)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("TIS: build-up of locking after onset (mean +/- SEM over cells)", fontsize=9)
    fig.tight_layout()
    _ext_save(fig, "locking_buildup")
    L.append("\n6.11 Build-up of locking after onset (TIS; locking index = mean cos(phase - steady preferred phase); steady PLV for reference)")
    pv = q.assign(w=q.window_start_s.round(2).astype(str) + "-" + q.window_end_s.round(2).astype(str) + " s").pivot_table(
        index=["target_fr", "multiplier"], columns="w", values="mean_lock_index")
    L.append(pv.round(2).to_string())
    L.append("    Note: if stimulation starts at t = 0 of the recording, the first windows also contain the start-up of the synaptic input.")


def run_extended_analyses():
    print("\n[Stage 6/6] Extended analyses ...")
    td, fd = _ext_dirs()
    os.makedirs(td, exist_ok=True)
    os.makedirs(fd, exist_ok=True)
    M, C = ext_load()
    _ext_csv(C, "paired_cells_wide.csv")
    L = ["EXTENDED ANALYSES - AUTOMATIC SUMMARY", "=" * 72,
         f"Source: merged/merged_records.csv ({len(M)} recordings, {M.cell_id.nunique()} cells, regimes {[int(x) for x in sorted(M.target_fr.unique())]}).",
         f"Excluded cells: {EXCLUDE_CELL_IDS or 'none'}; excluded regimes: {EXT_EXCLUDE_TARGET_FR or 'none'}.",
         f"Study: {STUDY}. Reported amplitudes: {_amp_rule()}. "
         f"Absolute field = peak of the total field: TIS {TIS_PEAK_PER_AMP:g} x Amp, HFS {HFS_PEAK_PER_AMP:.3f} x Amp.",
         "Unit of analysis = cell (mean over orientations). Tests are two-sided Wilcoxon signed-rank; BH-FDR where stated.",
         f"Spike phases refer to the applied envelope (stimulus shift {STIM_SHIFT_MS:g} ms).", ""]
    if "prov_found" in M.columns and M.prov_found.astype(str).str.lower().eq("true").any():
        ang = pd.to_numeric(M.field_axon_angle_deg, errors="coerce")
        nf = {f: int(M[f].astype(str).str.lower().eq("true").sum()) for f in
              ("flag_field_angle", "flag_multi_condition_process", "flag_amplitude_mismatch") if f in M.columns}
        L.insert(-1, f"Parallel-field runs: field-to-axon angle median {ang.median():.3f}, max {ang.max():.3f} deg; flagged "
                     f"recordings (kept): angle > {MAX_FIELD_AXON_ANGLE_DEG:g} deg {nf.get('flag_field_angle', 0)}, "
                     f">1 condition per process {nf.get('flag_multi_condition_process', 0)}, amplitude mismatch "
                     f"{nf.get('flag_amplitude_mismatch', 0)} (see selection_provenance_report.csv).")
    if "phase_method" in M.columns and (M.phase_method.dropna() == "hilbert").any():
        L.append("WARNING: vector strength in merged_records.csv was computed with PHASE_METHOD='hilbert'. For two equal carriers this gives "
                 "PLV ~ 0.10 for spikes unrelated to the beat. Rerun stage 4 with PHASE_METHOD='fixed_frequency'.\n")
    steps = [("6.1", lambda: ext_basic_tests(C, L)), ("6.2", lambda: ext_peak_matched(C, L)), ("6.3", lambda: ext_locked_cycles(M, C, L)),
             ("6.4", lambda: ext_spike_spectrum(M, L)), ("6.5", lambda: ext_preferred_phase(M, L)),
             ("6.6", lambda: ext_subthreshold_share(C, L))]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:                                   # one failing add-on never stops the others
            L.append(f"\n{name} FAILED: {type(e).__name__}: {e}")
            log(f"  extended analysis {name} failed: {type(e).__name__}: {e}")
    O = None
    try:
        O = ext_onset_and_matched(C, L)
    except Exception as e:
        L.append(f"\n6.7 FAILED: {type(e).__name__}: {e}")
    for name, fn in (("6.8", lambda: ext_onset_predictors(O, L)), ("6.9", lambda: ext_activity_continuous(C, L)),
                     ("6.10", lambda: ext_mixed_models(M, L)), ("6.11", lambda: ext_buildup(M, L))):
        try:
            fn()
        except Exception as e:
            L.append(f"\n{name} FAILED: {type(e).__name__}: {e}")
            log(f"  extended analysis {name} failed: {type(e).__name__}: {e}")
    with open(os.path.join(EXTENDED_DIR, "extended_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(str(x) for x in L))
    print(f"  extended analyses -> {EXTENDED_DIR}  (extended_summary.txt, tables/, figures/)")


# Orchestration
def _cfg_from_defaults():
    return SimpleNamespace(
        root_stim=ROOT_STIM, output_dir=OUTPUT_DIR, multipliers=list(MULTIPLIERS),
        baseline_reference_multiplier=BASELINE_REFERENCE_MULTIPLIER, spike_thresh=SPIKE_THRESH,
        sampling_rate_hz=SAMPLING_RATE_HZ_DEFAULT, n_jobs=N_JOBS, max_error_hz=MAX_SELECTION_ERROR_HZ,
        skip_selection=not RUN_SELECTION, skip_build=not RUN_BUILD_H5, skip_spectral=not RUN_SPECTRAL,
        skip_merge=not RUN_MERGE, skip_extended=not RUN_EXTENDED, make_spectrograms=MAKE_SPECTROGRAMS, spectrogram_png=MAKE_SPECTROGRAM_PNGS,
        spec_fmin=SPEC_FREQ_MIN_HZ, spec_fmax=SPEC_FREQ_MAX_HZ, spec_nperseg=SPEC_NPERSEG,
        spec_noverlap_frac=SPEC_NOVERLAP_FRAC, make_despiked_spectrogram=MAKE_DESPIKED_SPECTROGRAM,
        despike_pre_ms=DESPIKE_PRE_MS, despike_post_ms=DESPIKE_POST_MS, study=STUDY, root_abs=ROOT_ABS,
        onset_plv=ONSET_PLV)


def run_all(cfg):
    """Stages 1-6. Shared settings are pushed into the module globals the stage-4 code reads."""
    global OUTPUT_DIR, ROOT_STIM, ROOT_ABS, N_JOBS, SPIKE_THRESH, SPIKE_THRESH_MV, DESPIKE_PRE_MS, DESPIKE_POST_MS, AMPLITUDE_ORDER
    global ONSET_PLV
    apply_study(cfg.study, [m for m in cfg.multipliers if m > 1e-9] if cfg.study == "abs" else None)
    OUTPUT_DIR, ROOT_STIM, ROOT_ABS, N_JOBS = cfg.output_dir, cfg.root_stim, cfg.root_abs, cfg.n_jobs
    print(f"\n>>> STUDY = {STUDY}  |  output_dir = {OUTPUT_DIR}")
    SPIKE_THRESH = SPIKE_THRESH_MV = cfg.spike_thresh
    DESPIKE_PRE_MS, DESPIKE_POST_MS = cfg.despike_pre_ms, cfg.despike_post_ms
    ONSET_PLV = float(getattr(cfg, "onset_plv", ONSET_PLV))
    AMPLITUDE_ORDER = sorted(m for m in cfg.multipliers if m > 1e-9)
    _derive_paths()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.time()
    if not (cfg.skip_selection and cfg.skip_build):
        run(cfg)                                   # stages 1-3 (honours cfg.skip_selection / cfg.skip_build)
    else:
        print("\n[Stages 1-3/5] Skipped; using existing manifest, H5 files and spike_phase_summary.csv.")
    if not cfg.skip_spectral:
        print("\n[Stage 4/5] Spectral + subthreshold (mV) analysis ...")
        if not os.path.isfile(MANIFEST_CSV):
            raise SystemExit(f"Stage 4 needs {MANIFEST_CSV} (run stages 1-2 first).")
        run_spectral_analysis()
    else:
        print("\n[Stage 4/5] Skipped.")
    if not cfg.skip_merge:
        merge_all_csvs()
    else:
        print("\n[Stage 5/5] Skipped.")
    if not getattr(cfg, "skip_extended", False):
        run_extended_analyses()
    else:
        print("\n[Stage 6/6] Skipped.")
    print(f"\nALL STAGES DONE in {(time.time() - t0) / 60:.1f} min. Outputs under {OUTPUT_DIR}")


if __name__ == "__main__":
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--study", choices=["relative", "abs"], default=None)
    _pre.add_argument("--abs_peaks", type=float, nargs="+", default=None)
    _pre.add_argument("--thresholds_csv", default=None)
    _pre.add_argument("--root_abs", default=None)
    _pre.add_argument("--relative_output_dir", default=None)
    _pre.add_argument("--max_field_angle_deg", type=float, default=None)
    _pre.add_argument("--stim_shift_ms", type=float, default=None)
    _pre.add_argument("--voltage_format_preference", choices=["npy", "csv"], default=None)
    _pa, _ = _pre.parse_known_args()
    if _pa.relative_output_dir:                               # thresholds of the abs study come from here
        RELATIVE_OUTPUT_DIR = _pa.relative_output_dir
    if _pa.max_field_angle_deg is not None:
        MAX_FIELD_AXON_ANGLE_DEG = _pa.max_field_angle_deg
    if _pa.stim_shift_ms is not None:
        STIM_SHIFT_MS = _pa.stim_shift_ms
    if _pa.voltage_format_preference:
        VOLTAGE_FORMAT_PREFERENCE = _pa.voltage_format_preference
    if _pa.thresholds_csv:
        ABS_THRESHOLDS_CSV = _pa.thresholds_csv
    if _pa.root_abs:
        ROOT_ABS = _pa.root_abs
    apply_study(_pa.study or STUDY, _pa.abs_peaks)           # before the defaults below are read
    if len(sys.argv) == 1:
        run_all(_cfg_from_defaults())
    else:
        d = _cfg_from_defaults()
        p = argparse.ArgumentParser(description="TIS unified pipeline: select -> store -> H5 -> spectral/mV analysis -> merge")
        p.add_argument("--study", choices=["relative", "abs"], default=d.study, help="relative = multiples of threshold; abs = absolute peak fields")
        p.add_argument("--root_abs", default=d.root_abs, help="abs study: folder containing abs_peak_<P>/")
        p.add_argument("--abs_peaks", type=float, nargs="+", default=None, help="abs study: TIS peak fields (V/m), default ABS_PEAKS")
        p.add_argument("--thresholds_csv", default=None, help="abs study: thresholds CSV (only for field/threshold columns)")
        p.add_argument("--root_stim", default=d.root_stim, help="relative study: tree root; abs study: tree with the multiplier_0 baselines")
        p.add_argument("--output_dir", default=d.output_dir)
        p.add_argument("--multipliers", type=float, nargs="+", default=d.multipliers)
        p.add_argument("--baseline_reference_multiplier", type=float, default=d.baseline_reference_multiplier)
        p.add_argument("--spike_thresh", type=float, default=d.spike_thresh)
        p.add_argument("--sampling_rate_hz", type=float, default=d.sampling_rate_hz)
        p.add_argument("--n_jobs", type=int, default=d.n_jobs)
        p.add_argument("--max_error_hz", type=float, default=d.max_error_hz)
        p.add_argument("--skip_selection", action="store_true", help="reuse selected_data_manifest.csv (skip stages 1-2)")
        p.add_argument("--skip_build", action="store_true", help="skip stage 3 (H5 build); needs an existing spike_phase_summary.csv")
        p.add_argument("--skip_spectral", action="store_true", help="skip stage 4")
        p.add_argument("--skip_merge", action="store_true", help="skip stage 5")
        p.add_argument("--only_merge", action="store_true", help="run stage 5 on existing outputs")
        p.add_argument("--skip_extended", action="store_true", help="skip stage 6 (extended analyses)")
        p.add_argument("--only_extended", action="store_true", help="run stage 6 on the existing merged_records.csv")
        p.add_argument("--no_spectrograms", action="store_true")
        p.add_argument("--no_despiked_spectrogram", action="store_true")
        p.add_argument("--spectrogram_png", action="store_true")
        p.add_argument("--spec_fmax", type=float, default=d.spec_fmax)
        p.add_argument("--spec_nperseg", type=int, default=d.spec_nperseg)
        p.add_argument("--despike_pre_ms", type=float, default=d.despike_pre_ms)
        p.add_argument("--despike_post_ms", type=float, default=d.despike_post_ms)
        p.add_argument("--relative_output_dir", default=None,
                       help="abs study: output_dir of the RELATIVE study of the same simulation set (thresholds)")
        p.add_argument("--max_field_angle_deg", type=float, default=None, help="provenance flag limit (default 2.5)")
        p.add_argument("--stim_shift_ms", type=float, default=None,
                       help="stimulus onset inside the simulation; spike phase read at t - shift (default 3)")
        p.add_argument("--voltage_format_preference", choices=["npy", "csv"], default=None)
        p.add_argument("--onset_plv", type=float, default=d.onset_plv,
                       help="locking-onset criterion (stage 6.7); use for the criterion sweep")
        a = p.parse_args()
        d.root_stim, d.output_dir, d.multipliers = a.root_stim, a.output_dir, a.multipliers
        d.study, d.root_abs = a.study, a.root_abs
        d.baseline_reference_multiplier, d.spike_thresh = a.baseline_reference_multiplier, a.spike_thresh
        d.sampling_rate_hz, d.n_jobs, d.max_error_hz = a.sampling_rate_hz, a.n_jobs, a.max_error_hz
        only = a.only_merge or a.only_extended
        d.skip_selection, d.skip_build, d.skip_spectral, d.skip_merge = (
            a.skip_selection or only, a.skip_build or only, a.skip_spectral or only, a.skip_merge or a.only_extended)
        d.skip_extended = a.skip_extended or (a.only_merge and not a.only_extended)
        d.make_spectrograms = not a.no_spectrograms
        d.make_despiked_spectrogram = not a.no_despiked_spectrogram
        d.spectrogram_png = a.spectrogram_png
        d.spec_fmax, d.spec_nperseg = a.spec_fmax, a.spec_nperseg
        d.despike_pre_ms, d.despike_post_ms = a.despike_pre_ms, a.despike_post_ms
        d.onset_plv = a.onset_plv
        run_all(d)
