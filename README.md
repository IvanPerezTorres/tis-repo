# TIS single-neuron study: simulation and analysis code

Code for *Descriptive study of subthreshold Temporal Interference Stimulation on detailed neurons*.

## Reproduce the manuscript figures (v5)

From the repository root, run these commands with Python 3.12. `requirements-figures.txt` pins the
versions that reproduce the archived figures pixel for pixel; other matplotlib versions give the same
data with slightly different rendering.

```bash
python -m pip install -r requirements-figures.txt
python figures/make_all.py
python figures/verify_figures.py
```

The scripts write the PNG and PDF files to `results/figures/` (not tracked in Git).
`verify_figures.py` checks the bundled data against `SHA256SUMS`. The plotting workflow reads the bundled
v4 data directly. It needs no spreadsheets, Word document, NEURON installation or external models.
For a clean reproduction, leave `TIS_DATA_DIR` and `TIS_RESULTS_DIR` unset and keep
`results/records.csv` and `results/spike_phases.npz` absent because those override the bundled records.

| Manuscript | Script in `figures/` | Change from v4 |
|---|---|---|
| 1–4 | `fig1_*.py` through `fig4_*.py` | Same plots |
| 5 | `fig5_phase_distributions.py` | Includes 5, 10 and 30 Hz |
| 6 | `fig6_onset.py` | Previously 7 |
| 7 | `fig7_fixed_fields.py` | Previously 8 |
| S1–S3 | `figS1_S6_phase_polar.py` | Fixed fields of 1, 5 and 10 V/m |
| S4–S6 | `figS1_S6_phase_polar.py` | Threshold fractions of 0.25, 0.5, 0.8 and 1 |
| S7 | `figS7_rate_vm_by_type.py` | Previously 6 |

Run `python figures/figS1_S6_phase_polar.py --figure 4` for S4 alone. Omit the option for S1–S6.
Each series uses 5, 10 and 30 Hz in order. The polar plots use 36 equal phase bins from
−π to π, with zero at the envelope maximum. Each neuron contributes equally after
normalizing its histogram to a uniform density of 1. Radius is the square root of the
type-mean density. The HFS comparison is RMS-matched. Figure 5 retains the original
24-bin convention and clips heatmap colors at 3.2.

The three-rate Figure 5 update and S1–S6 reconstruction were developed with ChatGPT assistance.
The polar plots reconstruct the manuscript from the archived phases. The original polar plotting
source was unavailable. The verification script checks the bundled data, phase statistics and
output files. It does not rerun simulations or validate raw voltage traces.

## Repository layout
| Folder | Contents |
|---|---|
| `simulation/` | Cell model, activation-threshold search, TIS/HFS simulations |
| `tuning/` | Baseline-activity tuning (surrogate-guided search of the synaptic parameters) |
| `analysis/` | Per-recording analysis of the simulation output (spike phase, rate, spectra, Vm) |
| `tables/`, `figures/`, `tis/`, `config.py` | Tables and figures of the paper from the per-recording results |
| `tools/` | Conversion of the analysis output into `data/published/`; collection of the tuned synaptic parameters |
| `data/` | Values used in the paper: thresholds, synaptic parameters, per-recording results |

Paths in the scripts are written as `path/...`; replace them with your own folders.

## Setup for simulations and tuning
1. The cell models and mechanisms are included: `simulation/cells/` (Blue Brain cell folders) and
   `simulation/mechanisms/` (`.mod` files; `xtra.mod` holds the two-field version used for TIS).
   The 41 cells used by the code are those listed in `cellChooser_myelin.hoc`. `simulation/cells/` also holds
   44 further Blue Brain models from the same source that the study does not use, and the original archives
   of the L5_STPC cells in `simulation/cells/L5_STPC/`.
2. Compile the mechanisms in `simulation/`: `cd simulation && nrnivmodl mechanisms`
3. `pip install -r requirements.txt`. On Windows, NEURON is not available from pip: install it with the
   official installer (https://github.com/neuronsimulator/nrn/releases), which also provides `nrnivmodl`,
   and install the other packages with pip. `torch` is only needed for the tuning step.

All simulation and tuning scripts run from `simulation/`, which holds the hoc files they load
(`cellChooser_myelin.hoc`, `editMorphology_myelin.hoc`, `myelinBiophysics.hoc`, `setParams.hoc`,
`setPointers.hoc`, `interpCoordinates.hoc`); the tuning scripts need `PYTHONPATH=.` to find the
cell model. The study uses myelinated axons only (`--myelin true`, the default); the unmyelinated
variant (`cellChooser_non.hoc`, `editMorphology_non.hoc`, `calcVe.hoc`) is not included.

Cells are numbered 1-41 in the order of `cellChooser_myelin.hoc`; the study uses all except 31. Cell 23 is
simulated but excluded from the analysis (threshold about ten times that of the other cells of its type).

## Pipeline
**1. Activation threshold** (quiescent cell, myelinated axons, no synapses; field parallel to the main axon,
two collinear carriers at 2000 and 2020 Hz; threshold = lowest carrier amplitude at which the rate rises by
at least 2 Hz above the quiescent rate, 5 s trials, first 500 ms excluded)
```
cd simulation
python Activation_threshold.py --cell_id N --myelin true --freq1 2000 --freq2 2020 --output_dir path/Activation
python collect_thresholds.py --root path/Activation --freq2 2020 --out thresholds_freq2_2020.csv
```
Values used in the paper: `data/thresholds_freq2_2020.csv` (`amp_threshold` = carrier amplitude A in V/m; the
TIS peak is 2A; rows with `myelin = True` were used).

**2. Baseline activity** (target rates 5, 10 and 30 Hz)
```
cd simulation
PYTHONPATH=. python ../tuning/main_surrogate_opt2.py --cell_id N --target_hz F --cores 32 --save_root path/SurrogateOptimizationResults_NN_opt4
```
Writes `SurrogateOptimizationResults_NN_opt4/Cell_N/Target_FHz/.../best_bioscore_metadata.json`.
`python tools/collect_synaptic_params.py path/SurrogateOptimizationResults_NN_opt4` collects the parameters
used in the paper into `data/synaptic_params.csv`.
To skip the tuning, rebuild these files from the values used in the paper:
`python tools/build_tuning_json.py --out path/SurrogateOptimizationResults_NN_opt4`, and pass the same folder
as `--results_root` in step 3.

**3. Simulations** (60 s; field parallel to the main axon; one condition per process)
```
cd simulation
# baseline (TIS at zero amplitude)
python run_simulation_parallel.py --cell_id N --myelin true --target_fr F --amp_multiplier 0 --conditions TIS \
    --thresholds_csv ../data/thresholds_freq2_2020.csv --results_root path/SurrogateOptimizationResults_NN_opt4 \
    --output_dir path/Output_parallel --show_plots false
# threshold-scaled amplitudes: --amp_multiplier 0.25, 0.5, 0.8, 1.0, each with --conditions TIS and --conditions nonTIS
# fixed fields: --abs_peak 1, 5, 10 (TIS peak, V/m) with --output_dir path/Output_parallel_abs, TIS and nonTIS
```
`nonTIS` is HFS: one 2000 Hz carrier of amplitude A√2 (RMS-matched to TIS).

**4. Analysis**
```
python analysis/run_tis_all.py        # set SIM_ROOT first
```
Runs `tis_unified_pipeline.py` for the threshold-scaled study (`Output_parallel`) and the fixed-field study
(`Output_parallel_abs`) and writes `merged_results.xlsx` and `spike_phases_steady.npz` for each.

**5. Tables and figures**
```
# Only for a NEW simulation study, export separately to protect the archived data
# python tools/import_merged_results.py REL.xlsx REL.npz ABS.xlsx ABS.npz --out new_study/published
python tables/make_tables.py                                              # -> results/tables/
python figures/make_all.py                                                # -> results/figures/
```
Tables and figures can be reproduced without simulating: they read the per-recording results of the paper in
`data/published/` (1755 recordings: 39 neurons x 3 target rates x baseline, TIS and HFS at 0.25-1.0x threshold
and at 1, 5 and 10 V/m; spike phases in `spike_phases.npz`).

## Cell models
The cell models are those of Caldas-Martinez et al. (2024), code by C. Goswami:
https://github.com/chaitanyagoswami/Cell-Specific-Effects-of-Temporal-Interference-Stimulation-on-Cortical-Function-Code
They are Blue Brain Project models (CC BY-NC-SA 4.0) with the myelinated axons and extracellular-field coupling
of Aberra, Peterchev & Grill (2018). `simulation/Neuron_model_metrics_complete_axon.py`, `elec_field.py` and
`pulse_train.py` are adapted from that code. The hoc files in `simulation/` are from Aberra et al. (2018), with
`cellChooser_myelin.hoc` modified by C. Goswami.

## Licence
The code in this repository is released under the Apache License 2.0 (`LICENSE`). The cell models in
`simulation/cells/` and the Blue Brain mechanisms keep their own licences (CC BY-NC-SA 4.0; see the `LICENSE`
file in each cell folder), and the hoc files from Aberra et al. (2018) keep their original author notices.

## Citation
If you use this code, please cite the accompanying article (citation details will be added on publication;
see `CITATION.cff`). Please also cite:
- Caldas-Martinez, S., Goswami, C., Forssell, M., Cao, J., Barth, A.L., Grover, P. Cell-specific effects of temporal
  interference stimulation on cortical function. Communications Biology 7, 1076 (2024). https://doi.org/10.1038/s42003-024-06728-y
- Aberra, A.S., Peterchev, A.V., Grill, W.M. Biophysically realistic neuron models for simulation of cortical stimulation.
  Journal of Neural Engineering 15(6), 066023 (2018).
