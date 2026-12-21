r"""
Runs the analysis of both studies with tis_unified_pipeline.py and combines them.

  A  relative study: amplitude = multiple of each cell's activation threshold
     (<REL_ROOT_STIM>/multiplier_{m}/...)
  B  abs study: same absolute TIS peak field for every cell
     (<ABS_ROOT_ABS>/abs_peak_{P}/...; baselines from <REL_ROOT_STIM>/multiplier_0.00/...)
  C  combine both into one record-level and one cell-level file on a common field axis

B reads the per-cell thresholds from A's merged_records.csv, so A runs first.

Combining:
- `multiplier` is x threshold in the relative study and V/m in the abs study, so the common
  axis is built from `stim_amp` (per-carrier amplitude, the Amp_ folder value):
      tis_peak_vm        TIS peak field of the amplitude level (2 x stim_amp, V/m)
      field_peak_vm      peak of the record's own field (TIS 2x, HFS sqrt(2)x, baseline 0)
      threshold_peak_vm  per-cell activation threshold (TIS peak), from the relative study
      field_x_threshold  tis_peak_vm / threshold_peak_vm
- The baseline recordings are the same files in both studies. They are deduplicated on `path`
  (the relative copy is kept) after checking that both analyses gave the same values.
- `rid` restarts at 0 in each study; use `uid` ("<study>:<rid>") or (study, rid).

Outputs in COMBINED_OUT: combined_records.csv, combined_cells.csv, combined_results.xlsx
(both tables plus each study's main stage-6 tables) and combine_report.txt.

    python run_tis_all.py                 # A, B, onset sweep, C
    python run_tis_all.py --dry-run
    python run_tis_all.py --only-combine  # C only, on existing outputs
    python run_tis_all.py --only relative
    python run_tis_all.py --skip-sweep
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

# Configuration
PIPELINE = "tis_unified_pipeline.py"              # run from this folder

SIM_ROOT = "path"

# A: relative study (amplitude = x threshold)
REL_ROOT_STIM = os.path.join(SIM_ROOT, "Output_parallel")
REL_OUT       = os.path.join(SIM_ROOT, "Output_parallel", "analysis")
REL_SRC       = os.path.join(SIM_ROOT, "Output_parallel", "analysis")      # existing stage-3 products, if any

# B: abs study (amplitude = absolute TIS peak field); its baselines are under REL_ROOT_STIM
ABS_ROOT_ABS  = os.path.join(SIM_ROOT, "Output_parallel_abs")
ABS_OUT       = os.path.join(SIM_ROOT, "Output_parallel_abs", "analysis")
ABS_SRC       = os.path.join(SIM_ROOT, "Output_parallel_abs", "analysis")
ABS_PEAKS     = [1, 5, 10]

# C: where the combined files go
COMBINED_OUT  = os.path.join(SIM_ROOT, "combined")

N_JOBS = 4

# locking-onset criterion sweep (stage 6 only; reads merged_records.csv)
ONSET_SWEEP  = [0.2, 0.3, 0.5, 0.7]
SWEEP_TABLES = ["onset_field_summary.csv", "onset_field_per_cell.csv", "onset_field_vs_threshold.csv"]

# stage-3 products that stages 4-6 need present in the output folder
STAGE3_NEEDED = ["spike_phase_summary.csv", "processing_coverage_report.csv"]

# stage-6 tables copied into the combined workbook, per study
STAGE6_SHEETS = ["peak_matched_summary.csv", "matched_field_summary.csv", "onset_field_summary.csv",
                 "locked_rate_and_cycles_summary.csv", "spike_free_cycle_vm_summary.csv",
                 "preferred_phase_summary.csv", "activity_continuous.csv", "statistics_rate_plv.csv"]

TIS_PEAK_PER_AMP = 2.0                      # TIS: two carriers of amplitude Amp -> peak 2 x Amp
HFS_PEAK_PER_AMP = math.sqrt(2.0)           # HFS: RMS-matched single carrier -> peak sqrt(2) x Amp
BASELINE_LABEL, HFS_LABEL, TIS_LABEL = "baseline", "nonTIS", "TIS"

STUDY_DIRS = {"relative": (REL_OUT, REL_SRC), "abs": (ABS_OUT, ABS_SRC)}


# helpers
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, dry, log_path=None):
    """Run a command, print its output and save a copy in log_path."""
    log("RUN  " + " ".join(cmd))
    if dry:
        return 0
    lines = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    p.wait()
    if log_path:
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("".join(lines))
            log(f"  child output -> {log_path}")
        except OSError as e:
            log(f"  could not write {log_path}: {e}")
    if p.returncode:
        log(f"FAILED (exit {p.returncode}) - last 30 lines:")
        for line in lines[-30:]:
            print("    " + line.rstrip())
    return p.returncode


# A / B: run the pipeline for one study
def stage3_in_place(out_dir, src_dir, dry):
    """Copy the stage-3 products into out_dir. True if stage 3 can be skipped."""
    if not dry:
        os.makedirs(out_dir, exist_ok=True)
    have = 0
    for f in STAGE3_NEEDED:
        dst, src = os.path.join(out_dir, f), os.path.join(src_dir, f)
        if os.path.isfile(dst):
            have += 1
        elif os.path.isfile(src):
            log(f"  copy {f}  <-  {src_dir}")
            if not dry:
                shutil.copy2(src, dst)
            have += 1
        else:
            log(f"  MISSING {f} (neither in {out_dir} nor {src_dir})")
    ok = have == len(STAGE3_NEEDED)
    log("  stage 3 skipped (existing products reused)" if ok else
        "  stage 3 will run (reads every trace)")
    return ok


def study_cmd(study, out_dir, skip_build=False, onset_plv=None, only_extended=False):
    cmd = [sys.executable, PIPELINE, "--study", study, "--output_dir", out_dir,
           "--n_jobs", str(N_JOBS), "--root_stim", REL_ROOT_STIM]
    if study == "abs":
        # baselines under root_stim, stimulation under root_abs; thresholds from the relative study
        cmd += ["--root_abs", ABS_ROOT_ABS, "--abs_peaks"] + [str(p) for p in ABS_PEAKS]
        cmd += ["--relative_output_dir", REL_OUT]
    if only_extended:
        cmd += ["--only_extended"]
    elif skip_build:
        cmd += ["--skip_build"]
    if onset_plv is not None:
        cmd += ["--onset_plv", str(onset_plv)]
    return cmd


def run_study(study, dry):
    out_dir, src_dir = STUDY_DIRS[study]
    log("=" * 72)
    log(f"{'A' if study == 'relative' else 'B'}.  STUDY = {study}   ->   {out_dir}")
    log("=" * 72)
    skip_build = stage3_in_place(out_dir, src_dir, dry)
    return run(study_cmd(study, out_dir, skip_build=skip_build), dry,
               log_path=os.path.join(out_dir, f"run_{study}_console.log"))


def run_sweep(dry):
    out_dir = REL_OUT
    tab = os.path.join(out_dir, "extended_analysis", "tables")
    log("=" * 72)
    log("locking-onset criterion sweep (stage 6 only, relative study)")
    log("=" * 72)
    for plv in ONSET_SWEEP:
        log(f"--- ONSET_PLV = {plv} ---")
        if run(study_cmd("relative", out_dir, onset_plv=plv, only_extended=True), dry):
            return
        tag = f"_plv{str(plv).replace('.', 'p')}"
        for f in SWEEP_TABLES:
            src = os.path.join(tab, f)
            if dry or os.path.isfile(src):
                log(f"  keep {f.replace('.csv', tag + '.csv')}")
                if not dry:
                    shutil.copy2(src, os.path.join(tab, f.replace(".csv", tag + ".csv")))
    log("  onset tables for each criterion saved as *_plv*.csv; compare the cell-type")
    log("  ordering across criteria in onset_field_summary_plv*.csv")


# C: combine the two studies
def _read(path, **kw):
    return pd.read_csv(path, **kw) if os.path.isfile(path) else None


def thresholds_from_relative(rel):
    """cell_id -> activation threshold as TIS peak field (V/m): median over amplitudes of
    stim_amp x 2 / m (stim_amp = m x threshold per carrier)."""
    st = rel[(rel.condition == TIS_LABEL) & (rel.multiplier > 0)
             & rel.stim_amp.notna() & (rel.multiplier.notna())]
    if st.empty:
        return pd.Series(dtype=float)
    t = st.stim_amp * TIS_PEAK_PER_AMP / st.multiplier
    return t.groupby(st.cell_id).median()


def add_common_axis(df, thr):
    """Columns that mean the same thing in both studies."""
    stim = df.get("stim_amp")
    if stim is None:
        raise SystemExit("merged_records.csv has no stim_amp column; cannot build a common field axis.")
    stim = pd.to_numeric(stim, errors="coerce").fillna(0.0)
    # amplitude level, labelled by its TIS peak (shared by the TIS and HFS runs of that level)
    df["tis_peak_vm"] = np.where(df.multiplier > 0, stim * TIS_PEAK_PER_AMP, 0.0)
    # peak of each record's own field
    per = np.where(df.condition == TIS_LABEL, TIS_PEAK_PER_AMP,
                   np.where(df.condition == HFS_LABEL, HFS_PEAK_PER_AMP, 0.0))
    df["field_peak_vm"] = stim * per
    df["threshold_peak_vm"] = df.cell_id.map(thr)
    df["field_x_threshold"] = df.tis_peak_vm / df.threshold_peak_vm
    df["amplitude_label"] = np.where(
        df.multiplier <= 0, "baseline",
        np.where(df.study == "abs",
                 df.multiplier.map(lambda m: f"{m:g} V/m"),
                 df.multiplier.map(lambda m: f"x{m:g}")))
    return df


def combine(dry):
    log("=" * 72)
    log(f"C.  COMBINE   ->   {COMBINED_OUT}")
    log("=" * 72)
    R = []
    for study in ("relative", "abs"):
        p = os.path.join(STUDY_DIRS[study][0], "merged", "merged_records.csv")
        if not os.path.isfile(p):
            sys.exit(f"missing {p} - run stage {'A' if study == 'relative' else 'B'} first.")
        d = pd.read_csv(p, low_memory=False)
        if "study" not in d.columns:
            d.insert(1, "study", study)
        d["study"] = study
        log(f"  {study:<9} {len(d):>6} records x {d.shape[1]:>4} columns")
        R.append(d)
    rel, ab = R
    rep = ["COMBINED DATA - REPORT", "=" * 72,
           f"relative: {len(rel)} records x {rel.shape[1]} columns",
           f"abs     : {len(ab)} records x {ab.shape[1]} columns"]

    # thresholds come from the relative study and apply to both
    thr = thresholds_from_relative(rel)
    rep.append(f"\nper-cell thresholds derived from the relative study: {len(thr)} cells "
               f"({thr.min():.1f} - {thr.max():.1f} V/m, median {thr.median():.1f})" if len(thr)
               else "\nWARNING: no thresholds could be derived from the relative study")
    missing_thr = sorted(set(ab.cell_id.unique()) - set(thr.index))
    if missing_thr:
        rep.append(f"  cells in the abs study with no threshold: {missing_thr}")

    # columns present in only one study
    only_rel = [c for c in rel.columns if c not in ab.columns]
    only_abs = [c for c in ab.columns if c not in rel.columns]
    rep.append(f"\ncolumns only in relative ({len(only_rel)}): {only_rel}")
    rep.append(f"columns only in abs ({len(only_abs)}): {only_abs}")
    rep.append("(these become NaN for the other study's rows; an outer union is intentional)")

    comb = pd.concat([rel, ab], ignore_index=True, sort=False)
    comb = add_common_axis(comb, thr)
    comb.insert(0, "uid", comb.study.str[:3] + ":" + comb.index.astype(str))

    # baselines are the same files in both studies: compare the two copies, keep the relative one
    is_base = comb.condition == BASELINE_LABEL
    shared = (set(comb.loc[is_base & (comb.study == "relative"), "path"])
              & set(comb.loc[is_base & (comb.study == "abs"), "path"]))
    rep.append(f"\nbaseline recordings shared between the studies: {len(shared)}")
    check_cols = [c for c in ("rate_steady_hz", "vector_strength", "beat_amp_mV") if c in comb.columns]
    if shared and check_cols:
        a = comb[is_base & (comb.study == "relative") & comb.path.isin(shared)].set_index("path")
        b = comb[is_base & (comb.study == "abs") & comb.path.isin(shared)].set_index("path")
        rep.append("  agreement between the two copies (should be ~0; a real difference means the two")
        rep.append("  runs did not use the same settings and nothing downstream should be trusted yet):")
        for c in check_cols:
            d = (a[c] - b.reindex(a.index)[c]).abs()
            rep.append(f"    {c:<18} max |diff| = {d.max():.6g}   mean |diff| = {d.mean():.6g}")
    drop = is_base & (comb.study == "abs") & comb.path.isin(shared)
    comb["baseline_shared_with_relative"] = False
    comb.loc[is_base & (comb.study == "relative") & comb.path.isin(shared),
             "baseline_shared_with_relative"] = True
    comb = comb[~drop].reset_index(drop=True)
    rep.append(f"  dropped {int(drop.sum())} duplicate abs-study baseline rows (kept the relative copies)")

    lead = ["uid", "study", "cell_id", "cell_type", "target_fr", "orientation", "condition",
            "multiplier", "amplitude_label", "stim_amp", "tis_peak_vm", "field_peak_vm",
            "threshold_peak_vm", "field_x_threshold"]
    comb = comb[[c for c in lead if c in comb.columns]
                + [c for c in comb.columns if c not in lead and c != "path"] + ["path"]]
    rep.append(f"\ncombined_records.csv: {len(comb)} records x {comb.shape[1]} columns")
    rep.append("  key: uid, or the pair (study, rid). rid restarts at 0 in each study.")
    rep.append("  common amplitude axis: tis_peak_vm (V/m), field_x_threshold. `multiplier` is")
    rep.append("  x-threshold for relative rows and V/m for abs rows - do not pool on it.")
    for (s, c), n in comb.groupby(["study", "condition"]).size().items():
        rep.append(f"    {s:<9} {c:<9} {n:>6}")

    # cell-level table from stage 6
    C = []
    for study in ("relative", "abs"):
        p = os.path.join(STUDY_DIRS[study][0], "extended_analysis", "tables", "paired_cells_wide.csv")
        d = _read(p, low_memory=False)
        if d is None:
            rep.append(f"\nno paired_cells_wide.csv for the {study} study (stage 6 did not run?)")
            continue
        d.insert(0, "study", study)
        C.append(d)
        log(f"  {study:<9} cell table {len(d):>6} rows")
    cells = pd.concat(C, ignore_index=True, sort=False) if C else pd.DataFrame()
    if len(cells):
        rep.append(f"\ncombined_cells.csv: {len(cells)} rows x {cells.shape[1]} columns "
                   "(stage 6 already puts both studies on tis_peak_vm / field_x_threshold)")

    if dry:
        log("  dry run: nothing written")
        print("\n".join(rep))
        return

    os.makedirs(COMBINED_OUT, exist_ok=True)
    comb.to_csv(os.path.join(COMBINED_OUT, "combined_records.csv"), index=False)
    log(f"  wrote combined_records.csv  ({len(comb)} x {comb.shape[1]})")
    if len(cells):
        cells.to_csv(os.path.join(COMBINED_OUT, "combined_cells.csv"), index=False)
        log(f"  wrote combined_cells.csv    ({len(cells)} x {cells.shape[1]})")

    # workbook: combined tables plus each study's main stage-6 tables
    try:
        import xlsxwriter  # noqa: F401
        engine = "xlsxwriter"
    except ImportError:
        engine = "openpyxl"
    xlsx = os.path.join(COMBINED_OUT, "combined_results.xlsx")
    sheets, skipped = [("combined_records", comb)], []
    if len(cells):
        sheets.append(("combined_cells", cells))
    for study in ("relative", "abs"):
        td = os.path.join(STUDY_DIRS[study][0], "extended_analysis", "tables")
        for f in STAGE6_SHEETS:
            d = _read(os.path.join(td, f))
            if d is not None:
                sheets.append((f"{study[:3]}_{os.path.splitext(f)[0]}"[:31], d))
    with pd.ExcelWriter(xlsx, engine=engine) as xw:
        idx = []
        for name, d in sheets:
            if len(d) > 1_048_575 or d.shape[1] > 16_384:
                skipped.append(name)
                idx.append(dict(sheet=name, rows=len(d), columns=d.shape[1],
                                note="too large for one sheet; CSV only"))
                continue
            d.to_excel(xw, sheet_name=name, index=False)
            idx.append(dict(sheet=name, rows=len(d), columns=d.shape[1], note=""))
        pd.DataFrame(idx).to_excel(xw, sheet_name="README_index", index=False)
    log(f"  wrote combined_results.xlsx ({len(sheets) - len(skipped)} sheets)")
    if skipped:
        rep.append(f"\nsheets too large for Excel, CSV only: {skipped}")

    with open(os.path.join(COMBINED_OUT, "combine_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep))
    log("  wrote combine_report.txt")
    print()
    print("\n".join(rep))


def main():
    ap = argparse.ArgumentParser(description="Run both TIS studies in order, then combine them.")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--only", choices=["relative", "abs"], default=None, help="run one study only")
    ap.add_argument("--only-combine", action="store_true", help="redo stage C on existing outputs")
    ap.add_argument("--skip-sweep", action="store_true", help="skip the onset-criterion sweep")
    ap.add_argument("--skip-combine", action="store_true", help="skip stage C")
    a = ap.parse_args()
    dry = a.dry_run
    t0 = time.time()

    if a.only_combine:
        combine(dry)
        log(f"done in {(time.time() - t0) / 60:.1f} min")
        return

    if not os.path.isfile(PIPELINE):
        sys.exit(f"{PIPELINE} not found - run this from the folder that holds it.")

    plan = [s for s in ("relative", "abs") if a.only in (None, s)]
    log(f"studies: {plan}")
    log("the abs study reads its per-cell thresholds from the relative study")
    for study in plan:
        if run_study(study, dry):
            sys.exit(f"the {study} study failed - stopping.")

    if not a.skip_sweep and "relative" in plan:
        run_sweep(dry)
    if not a.skip_combine and len(plan) == 2:
        combine(dry)
    elif not a.skip_combine:
        log("only one study was run, so stage C was skipped (use --only-combine once both exist)")

    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
