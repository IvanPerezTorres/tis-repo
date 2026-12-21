"""Table 2 and Supplementary Tables S1-S9 (CSV) from the per-recording results.

Reads results/records.csv if present, otherwise data/published/records.csv, and
writes results/tables/. Means are across neurons; matched-field and onset values follow
Methods 2.7.

    python tables/make_tables.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from tis import cell_analysis as ca  # noqa: E402
from tis import text_numbers  # noqa: E402

OUT = config.RESULTS_DIR / "tables"
MEASURES = {"rate_hz": "Firing rate (Hz)", "plv": "PLV", "ppc": "PPC", "vm_mV": "Vm 20 Hz (mV)"}


def neuron_label(cell_id):
    return "_".join(config.cell_name(cell_id).split("_")[-2:])


def table2(d):
    b = d[d.condition == "baseline"]
    g = b.groupby(["cell_type", "target_hz"]).rate_hz.agg(["mean", "std"])
    t = (g["mean"].round(1).astype(str) + " ± " + g["std"].round(1).astype(str)).unstack("target_hz")
    t.loc["All (mean, range)"] = [f"{x.mean():.2f} ({x.min():.1f}-{x.max():.1f})" for _, x in b.groupby("target_hz").rate_hz]
    return t.reindex(ca.TYPE_ORDER + ["All (mean, range)"])


def tableS1():
    thr = ca.thresholds()
    rows = [{"neuron_type": config.cell_type(c), "neuron": neuron_label(c), "excluded": c in config.EXCLUDED_FROM_ANALYSIS,
             "threshold_V_per_m": thr[c], **{f"{m}x_V_per_m": m * thr[c] for m in (0.25, 0.5, 0.8)}}
            for c in config.STUDY_CELL_IDS]
    t = pd.DataFrame(rows)
    t["_o"] = t.neuron_type.map(ca.TYPE_ORDER.index)
    return t.sort_values(["_o", "neuron"]).drop(columns="_o").round(2)


def tableS2(d):
    s = d[d.scaled & (d.condition != "baseline")]
    w = s.pivot_table(index=["cell_type", "cell_id", "target_hz", "multiplier"], columns="condition", values="rate_hz")
    diff = (w.TIS - w.HFS).groupby(["cell_type", "target_hz", "multiplier"]).mean()
    return diff.unstack(["target_hz", "multiplier"]).reindex(ca.TYPE_ORDER).round(1)


def matched_table(per_cell, measures, decimals):
    tm = ca.type_means(per_cell[per_cell.measure.isin(measures)])
    t = tm.pivot_table(index=["cell_type", "measure"], columns=["target_hz", "field"], values="mean", dropna=False)
    order = [(c, m) for c in ca.TYPE_ORDER for m in measures]
    return t.reindex(order).round(decimals)


def tableS5(onsets):
    o = onsets.set_index(["cell_id", "target_hz"])[["onset_field", "onset_fraction"]].unstack("target_hz")
    o.columns = [f"{m}_{fr:g}Hz" for m, fr in o.columns]
    info = onsets.drop_duplicates("cell_id").set_index("cell_id")[["cell_type", "threshold"]]
    t = info.join(o).reset_index()
    t.insert(2, "neuron", t.cell_id.map(neuron_label))
    t["_o"] = t.cell_type.map(ca.TYPE_ORDER.index)
    return t.sort_values(["_o", "neuron"]).drop(columns=["_o", "cell_id"]).round(2)


def tableS6(d):
    cols = ["frac_cycles_0", "frac_cycles_1", "frac_cycles_2plus", "spikes_per_active_cycle", "isi_beat_multiple_fraction"]
    s = d[d.scaled]
    return s.groupby(["target_hz", "condition", "multiplier"])[cols].mean().round(2)


def condition_means(d, scaled):
    s = d[(d.scaled == scaled) | (d.condition == "baseline")]
    key = "multiplier" if scaled else "tis_peak_V_per_m"
    rows = []
    for m, name in MEASURES.items():
        g = s.groupby(["target_hz", "condition", key])[m].mean()
        for (fr, cond, a), v in g.items():
            rows.append(dict(measure=name, target_hz=fr, column="Baseline" if cond == "baseline" else
                             f"{cond} {a:g}{'x' if scaled else ' V/m'}", value=v))
    t = pd.DataFrame(rows).pivot_table(index=["measure", "target_hz"], columns="column", values="value", sort=False)
    return t.reindex(list(MEASURES.values()), level=0).round(3)


def fixed_at(g, cond, peak, col):
    return g[(g.condition == cond) & ~g.scaled & np.isclose(g.tis_peak_V_per_m, peak)].set_index("cell_id")[col]


def ppc_reference(d):
    """Largest |change in PPC| between baseline and TIS at the lowest fixed field, in any neuron."""
    base = d[d.condition == "baseline"].set_index(["cell_id", "target_hz"]).ppc
    low = d[(d.condition == "TIS") & ~d.scaled & np.isclose(d.tis_peak_V_per_m, min(config.FIXED_TIS_PEAKS_V_PER_M))]
    low = low.set_index(["cell_id", "target_hz"]).ppc
    return float((low - base.reindex(low.index)).abs().max())


def tableS8(d):
    """Fixed fields by type: PPC at baseline and under TIS, neurons whose PPC rose by more than the
    reference at the highest field, and changes from baseline (HFS at the highest field as control)."""
    fixed = config.FIXED_TIS_PEAKS_V_PER_M
    top = max(fixed)
    ref = ppc_reference(d)
    rows = []
    for (ct, fr), g in d.groupby(["cell_type", "target_hz"]):
        base = g[g.condition == "baseline"].set_index("cell_id")
        rise = int(((fixed_at(g, "TIS", top, "ppc") - base.ppc) > ref).sum())
        rows.append({"cell_type": ct, "n": len(base), "target_hz": fr, "PPC baseline": base.ppc.mean(),
                     **{f"PPC TIS {p:g}": fixed_at(g, "TIS", p, "ppc").mean() for p in fixed},
                     f"Rise TIS {top:g}": f"{rise}/{len(base)}",
                     f"dPPC HFS {top:g}": (fixed_at(g, "HFS", top, "ppc") - base.ppc).mean(),
                     f"dPLV TIS {top:g}": (fixed_at(g, "TIS", top, "plv") - base.plv).mean(),
                     f"d rate TIS {top:g}": (fixed_at(g, "TIS", top, "rate_hz") - base.rate_hz).mean(),
                     f"d rate HFS {top:g}": (fixed_at(g, "HFS", top, "rate_hz") - base.rate_hz).mean(),
                     f"d Vm TIS {top:g}": (fixed_at(g, "TIS", top, "vm_mV") - base.vm_mV).mean()})
    t = pd.DataFrame(rows)
    t["_o"] = t.cell_type.map(ca.TYPE_ORDER.index)
    return t.sort_values(["_o", "target_hz"]).drop(columns="_o").round(4)


def main():
    d = ca.load_records()
    OUT.mkdir(parents=True, exist_ok=True)
    per_cell = ca.matched_fields(d)
    onsets = ca.onsets(d)
    tables = {
        "table2_baseline_rates": table2(d),
        "tableS1_thresholds": tableS1(),
        "tableS2_rate_TIS_minus_HFS": tableS2(d),
        "tableS3_plv_ppc_matched_fields": matched_table(per_cell, ["plv", "ppc"], 2),
        "tableS4_rate_vm_matched_fields": matched_table(per_cell, ["delta_rate_hz", "vm_mV"], 2),
        "tableS5_onset_field": tableS5(onsets),
        "tableS6_beat_cycles": tableS6(d),
        "tableS7_fixed_fields": condition_means(d, scaled=False),
        "tableS8_fixed_fields_by_type": tableS8(d),
        "tableS9_threshold_scaled": condition_means(d, scaled=True),
    }
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=name not in ("tableS1_thresholds", "tableS5_onset_field", "tableS8_fixed_fields_by_type"))
    per_cell.to_csv(OUT / "matched_fields_per_neuron.csv", index=False)
    text_numbers.compute(d, per_cell, onsets).to_csv(OUT / "text_numbers.csv", index=False)
    print(f"{len(tables)} tables -> {OUT}")


if __name__ == "__main__":
    main()
