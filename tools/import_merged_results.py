"""Convert the merged analysis output of the cluster runs into data/published/.

Reads merged_results.xlsx (sheet merged_records) and spike_phases_steady.npz written by
tis_unified_pipeline.py for the threshold-scaled runs (Output_parallel) and the fixed-field runs
(Output_parallel_abs).

    python tools/import_merged_results.py REL.xlsx REL.npz ABS.xlsx ABS.npz [--out data/published]

Checks every recording (field parallel to the axon, one condition per process, 60 s, amplitude equal to
multiplier x threshold or peak / 2) and stops with a list of all problems found.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

MAX_ANGLE_DEG = 2.5


def read(xlsx):
    d = pd.read_excel(xlsx, sheet_name="merged_records").copy()
    ids = {n: i + 1 for i, n in enumerate(config.CELL_NAMES)}
    d["cell_num"] = d.cell_id.map(ids)
    if d.cell_num.isna().any():
        raise SystemExit(f"unknown cell names in {xlsx}: {sorted(d.cell_id[d.cell_num.isna()].unique())}")
    return d


def check(d, study, thr, errors):
    tag = f"[{study}]"
    bad = d[(d.condition != "baseline") & (d.field_axon_angle_deg.abs() > MAX_ANGLE_DEG)]
    errors += [f"{tag} field {a:.2f} deg from axon: {p}" for a, p in zip(bad.field_axon_angle_deg, bad.path)]
    bad = d[d.n_conditions_in_process.fillna(1) > 1]
    errors += [f"{tag} more than one condition per process: {p}" for p in bad.path]
    bad = d[(d.duration_s - config.SIM_DURATION_MS / 1000).abs() > 0.1]
    errors += [f"{tag} duration {s:.2f} s: {p}" for s, p in zip(bad.duration_s, bad.path)]
    stim = d[d.condition != "baseline"]
    if study == "relative":
        expect = stim.cell_num.map(thr) * stim.multiplier
    else:
        expect = stim.multiplier / 2.0
    bad = stim[(stim.stim_amp - expect).abs() > 0.011]
    errors += [f"{tag} carrier {a} V/m, expected {e:.2f}: {p}" for a, e, p in zip(bad.stim_amp, expect[bad.index], bad.path)]


def convert(d, study):
    n = d.n_spikes_phase.astype(float)
    r = d.vector_strength
    nw = d.h5_n_spikes.astype(float)
    rw = d.h5_phase_R_hilbert
    target = d.target_fr.astype(int)
    db_target = [row[f"delta_db_vs_baseline__vm_despiked__{f}Hz"] for f, (_, row) in zip(target, d.iterrows())]
    out = pd.DataFrame({
        "cell_id": d.cell_num.astype(int),
        "target_hz": d.target_fr.astype(float),
        "condition": d.condition.replace({"nonTIS": "HFS"}),
        "carrier_amp_V_per_m": d.stim_amp.astype(float),
        "n_spikes_steady": d.n_spikes_phase.astype(int),
        "n_spikes_total": d.n_spikes_total.astype(int),
        "rate_hz": d.rate_steady_hz,
        "plv": r,
        "ppc": np.where(n > 1, (n * r ** 2 - 1) / (n - 1), np.nan),
        "plv_whole_recording": rw,
        "ppc_whole_recording": np.where(nw > 1, (nw * rw ** 2 - 1) / (nw - 1), np.nan),
        "preferred_phase_rad": d.preferred_phase_rad,
        "removed_fraction": d.removed_fraction,
        "vm_coherent_amp_mV": d.beat_amp_lockin_mV,
        "vm_band_amp_mV": d.beat_amp_mV,
        "delta_db_beat": d["delta_db_vs_baseline__vm_despiked__20Hz"],
        "delta_db_target": db_target,
        "steady_start_s": d.steady_start_s,
        "steady_end_s": d.steady_end_s,
        "frac_cycles_0": d.cy_frac_cycles_0,
        "frac_cycles_1": d.cy_frac_cycles_1,
        "frac_cycles_2plus": d.cy_frac_cycles_2plus,
        "spikes_per_active_cycle": d.cy_spikes_per_active_cycle,
        "isi_beat_multiple_fraction": d.cy_isi_beat_multiple_fraction,
        "field_axon_angle_deg": d.field_axon_angle_deg,
        "source_rid": d.rid,
    })
    out["tis_peak_V_per_m"] = 2.0 * out.carrier_amp_V_per_m
    if study == "relative":
        out["multiplier"] = d.multiplier.astype(float).values
        out["label"] = np.where(out.condition == "baseline", "baseline",
                                out.condition + "_x" + out.multiplier.map("{:.2f}".format))
    else:
        out["multiplier"] = np.nan
        out["label"] = out.condition + "_" + d.multiplier.astype(float).map("{:g}Vm".format).values
    out["study"] = study
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rel_xlsx")
    ap.add_argument("rel_npz")
    ap.add_argument("abs_xlsx")
    ap.add_argument("abs_npz")
    ap.add_argument("--out", default=str(config.DATA_DIR / "published"))
    a = ap.parse_args()

    thr = pd.read_csv(config.THRESHOLDS_CSV)
    thr = thr[thr.myelin.astype(str) == "True"].set_index("cell_id")["amp_threshold"]
    rel, ab = read(a.rel_xlsx), read(a.abs_xlsx)
    errors = []
    check(rel, "relative", thr, errors)
    check(ab, "abs", thr, errors)

    r = convert(rel, "relative")
    b = convert(ab, "abs")
    # The fixed-field study reuses the baseline recordings of the threshold-scaled study.
    k = ["cell_id", "target_hz"]
    base_r = r[r.condition == "baseline"].set_index(k).n_spikes_total
    base_b = b[b.condition == "baseline"].set_index(k).n_spikes_total
    diff = (base_r - base_b.reindex(base_r.index)).abs()
    errors += [f"[abs] baseline differs from the threshold-scaled baseline: cell {c}, {f:g} Hz"
               for (c, f), v in diff.items() if not v == 0]
    if errors:
        print("\n".join(errors))
        raise SystemExit(f"{len(errors)} problems; nothing written")

    b = b[b.condition != "baseline"]
    recs = pd.concat([r, b], ignore_index=True)
    recs["cell_type"] = recs.cell_id.map(config.cell_type)
    recs["excluded"] = recs.cell_id.isin(config.EXCLUDED_FROM_ANALYSIS)
    recs = recs.sort_values(["cell_id", "target_hz", "condition", "tis_peak_V_per_m"]).reset_index(drop=True)
    recs.insert(0, "rid", np.arange(len(recs)))
    base = recs[recs.condition == "baseline"].set_index(k)
    for c in ("rate_hz", "plv", "ppc", "vm_coherent_amp_mV"):
        recs["base_" + c] = base[c].reindex(pd.MultiIndex.from_frame(recs[k])).values
    recs["delta_rate_hz"] = np.where(recs.condition == "baseline", np.nan, recs.rate_hz - recs.base_rate_hz)

    zr, zb = np.load(a.rel_npz), np.load(a.abs_npz)
    phases = {}
    for row in recs.itertuples():
        z = zr if row.study == "relative" else zb
        ph = z[f"ph{row.source_rid}"].astype(np.float32)
        if len(ph) != row.n_spikes_steady:
            raise SystemExit(f"spike count mismatch for {row.study} rid {row.source_rid}")
        phases[f"r{row.rid}"] = ph

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs.drop(columns=["source_rid"]).to_csv(out / "records.csv", index=False)
    np.savez_compressed(out / "spike_phases.npz", **phases)
    print(f"{len(recs)} recordings ({recs.cell_id.nunique()} cells) written to {out}")
    print(recs.groupby(["condition", "label"]).size().to_string())


if __name__ == "__main__":
    main()
