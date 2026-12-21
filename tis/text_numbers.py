"""Every number quoted in the Methods, Results and Discussion that is not read directly from a table.

compute() returns one row per number (section, key, value, definition); tables/make_tables.py writes it to
results/tables/text_numbers.csv.
"""
import numpy as np
import pandas as pd
from scipy import stats

import config
from tis import cell_analysis as ca

MULTS = [0.25, 0.5, 0.8, 1.0]
TARGETS = [5.0, 10.0, 30.0]
BEAT_MS = 1000.0 / (config.F2_HZ - config.F1_HZ)


class Numbers:
    def __init__(self):
        self.rows = []

    def add(self, section, key, value, note=""):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.rows.append(dict(section=section, key=key, value=value, definition=note))

    def frame(self):
        return pd.DataFrame(self.rows)


def scaled(d, cond, mult, fr=None):
    q = d[(d.condition == cond) & d.scaled & np.isclose(d.multiplier.fillna(-1), mult)]
    return q if fr is None else q[q.target_hz == fr]


def fixed(d, cond, peak, fr=None):
    q = d[(d.condition == cond) & ~d.scaled & np.isclose(d.tis_peak_V_per_m, peak)]
    return q if fr is None else q[q.target_hz == fr]


def base(d, fr=None):
    q = d[d.condition == "baseline"]
    return q if fr is None else q[q.target_hz == fr]


def by_cell(q, col):
    return q.set_index(["cell_id", "target_hz"])[col]


def circ_mean_deg(a):
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.asarray(a))))))


def resultant(a):
    return float(np.abs(np.mean(np.exp(1j * np.asarray(a)))))


def type_range(series, digits=2):
    s = series.dropna()
    return f"{s.min():.{digits}f}-{s.max():.{digits}f} ({s.idxmin()} to {s.idxmax()})"


def compute(d, per_cell, onsets):
    n = Numbers()
    thr = ca.thresholds()
    study = [c for c in config.STUDY_CELL_IDS if c not in config.EXCLUDED_FROM_ANALYSIS]
    tm = ca.type_means(per_cell)

    def matched(measure, fr, field):
        q = tm[(tm.measure == measure) & (tm.target_hz == fr) & (tm.field == field)]
        return q.set_index("cell_type")["mean"].reindex(ca.TYPE_ORDER)

    # 2.2 baseline
    for fr in TARGETS:
        b = base(d, fr)
        n.add("2.2", f"baseline_rate_{fr:g}Hz", f"{b.rate_hz.mean():.2f} ({b.rate_hz.min():.1f}-{b.rate_hz.max():.1f})",
              "mean (range) across neurons")
    b30 = base(d, 30.0)
    w = b30.loc[(b30.rate_hz - 30).abs().idxmax()]
    n.add("2.2", "largest_deviation_30Hz", f"{w.cell_type} {w.rate_hz:.1f} Hz", "neuron farthest from 30 Hz")

    # 2.4 exclusion rule: 0.25x amplitude above every other neuron's threshold
    t = thr.reindex(config.STUDY_CELL_IDS)
    excl = [c for c in t.index if 0.25 * t[c] > t.drop(c).max()]
    n.add("2.4", "excluded_by_rule", excl, "0.25 x threshold above the threshold of every other neuron")
    for c in excl:
        same = [o for o in t.index if config.cell_type(o) == config.cell_type(c) and o != c]
        n.add("2.4", f"excluded_{c}", f"{t[c]:.1f} V/m; others of type {t[same].min():.1f}-{t[same].max():.1f}")

    # 2.6 removed fraction: range of group means (type x condition x amplitude) per target
    s = d[d.scaled | (d.condition == "baseline")]
    for fr in TARGETS:
        g = s[s.target_hz == fr].groupby(["cell_type", "condition", "multiplier"]).removed_fraction.mean()
        n.add("2.6", f"removed_fraction_{fr:g}Hz", f"{g.min():.2f}-{g.max():.2f}", "range of type x condition x amplitude means")
    for fr in TARGETS:
        n.add("2.6", f"vm_baseline_{fr:g}Hz", round(base(d, fr).vm_mV.mean(), 3), "mean phase-coherent 20 Hz Vm at baseline")

    # 3.1 thresholds (analysed neurons)
    ts = t[study]
    n.add("3.1", "threshold_range", f"{ts.min():.1f}-{ts.max():.1f}; median {ts.median():.1f}")
    typ = ts.groupby(ts.index.map(config.cell_type)).mean()
    n.add("3.1", "threshold_type_means", "; ".join(f"{k} {v:.1f}" for k, v in typ.sort_values().items()))
    n.add("3.1", "threshold_type_ratio", round(typ.max() / typ.min(), 2))
    for ct in ("L2/3 LBC", "L2/3 ChC"):
        q = ts[[c for c in ts.index if config.cell_type(c) == ct]]
        n.add("3.1", f"subthreshold_range_{ct}", f"{0.25 * q.min():.1f}-{0.8 * q.max():.1f}")
    n.add("3.1", "subthreshold_range_all", f"{0.25 * ts.min():.1f}-{0.8 * ts.max():.1f}")
    top = max(config.FIXED_TIS_PEAKS_V_PER_M)
    n.add("3.1", f"fixed_{top:g}_as_fraction", f"{top / ts.max():.3f}-{top / ts.min():.3f}")
    second = sorted(config.FIXED_TIS_PEAKS_V_PER_M)[-2]
    n.add("3.1", f"fixed_{second:g}_max_fraction", round(second / ts.min(), 3))

    # 3.2 rate, PLV, PPC, phase, cycles, Vm
    for fr in TARGETS:
        for m in MULTS[:3]:
            for cond in ("TIS", "HFS"):
                q = scaled(d, cond, m, fr)
                n.add("3.2", f"d_rate_{cond}_{m:g}x_{fr:g}Hz", round(q.delta_rate_hz.mean(), 2))
            diff = by_cell(scaled(d, "TIS", m, fr), "rate_hz") - by_cell(scaled(d, "HFS", m, fr), "rate_hz")
            n.add("3.2", f"rate_TIS_minus_HFS_{m:g}x_{fr:g}Hz", round(diff.mean(), 2))
    h = d[(d.condition == "HFS") & d.scaled].groupby(["target_hz", "multiplier"]).plv.mean()
    n.add("3.2", "HFS_PLV_group_means", f"{h.min():.3f}-{h.max():.3f}")
    h = d[(d.condition == "HFS") & d.scaled].groupby(["target_hz", "multiplier"]).ppc.mean()
    n.add("3.2", "HFS_PPC_group_max", round(h.max(), 3))
    for fr in TARGETS:
        n.add("3.2", f"TIS_PLV_{fr:g}Hz", ", ".join(f"{scaled(d, 'TIS', m, fr).plv.mean():.2f}" for m in MULTS),
              "0.25x, 0.5x, 0.8x, 1.0x")
        n.add("3.2", f"TIS_PPC_{fr:g}Hz", ", ".join(f"{scaled(d, 'TIS', m, fr).ppc.mean():.2f}" for m in MULTS))
    cnt = []
    for fr in TARGETS:
        for m in MULTS[1:]:
            diff = by_cell(scaled(d, "TIS", m, fr), "plv") - by_cell(scaled(d, "HFS", m, fr), "plv")
            cnt.append((diff > 0).sum())
    n.add("3.2", "min_neurons_TIS_PLV_above_HFS_from_0.5x", int(min(cnt)), "minimum over targets and 0.5-1.0x")
    for m in (0.5, 0.8):
        for fr in TARGETS:
            q = scaled(d, "TIS", m, fr)
            res = q.groupby("cell_type").preferred_phase_rad.apply(resultant)
            tp = q.groupby("cell_type").preferred_phase_rad.apply(circ_mean_deg)
            n.add("3.2", f"phase_{m:g}x_{fr:g}Hz", f"{circ_mean_deg(q.preferred_phase_rad):+.0f} deg; type means "
                  f"{tp.min():+.0f} to {tp.max():+.0f}; min within-type resultant {res.min():.2f}")
    for m in (0.5, 0.8):
        p5 = by_cell(scaled(d, "TIS", m, 5.0), "preferred_phase_rad").droplevel(1)
        p30 = by_cell(scaled(d, "TIS", m, 30.0), "preferred_phase_rad").droplevel(1)
        dd = np.angle(np.exp(1j * (p30 - p5.reindex(p30.index))))
        n.add("3.2", f"phase_30_earlier_than_5_{m:g}x", f"{(dd < 0).sum()}/{len(dd)}")
    q = scaled(d, "TIS", 0.5, 5.0)
    n.add("3.2", "cycles_empty_TIS_0.5x_5Hz", round(q.frac_cycles_0.mean(), 2))
    n.add("3.2", "cycles_empty_baseline_5Hz", round(base(d, 5.0).frac_cycles_0.mean(), 2))
    n.add("3.2", "isi_multiple_TIS_0.5x_5Hz", round(q.isi_beat_multiple_fraction.mean(), 2))
    n.add("3.2", "isi_multiple_baseline_5Hz", round(base(d, 5.0).isi_beat_multiple_fraction.mean(), 2))
    n.add("3.2", "isi_multiple_HFS_0.5x_5Hz", round(scaled(d, "HFS", 0.5, 5.0).isi_beat_multiple_fraction.mean(), 2))
    vb = base(d).groupby("target_hz").vm_mV.mean()
    n.add("3.2", "vm_baseline_range", f"{vb.min():.3f}-{vb.max():.3f}")
    vh = d[(d.condition == "HFS") & d.scaled].groupby(["target_hz", "multiplier"]).vm_mV.mean()
    n.add("3.2", "vm_HFS_range", f"{vh.min():.3f}-{vh.max():.3f}")
    for fr in TARGETS:
        n.add("3.2", f"vm_TIS_{fr:g}Hz", ", ".join(f"{scaled(d, 'TIS', m, fr).vm_mV.mean():.2f}" for m in MULTS))
        n.add("3.2", f"dB_target_0.8x_{fr:g}Hz", f"TIS {scaled(d, 'TIS', 0.8, fr).delta_db_target.mean():.1f}, "
              f"HFS {scaled(d, 'HFS', 0.8, fr).delta_db_target.mean():.1f}")
    for fr in TARGETS:
        p8 = scaled(d, "TIS", 0.8, fr).groupby("cell_type").plv.mean()
        p1 = scaled(d, "TIS", 1.0, fr).groupby("cell_type").plv.mean()
        dl = (p1 - p8).reindex(ca.TYPE_ORDER)
        n.add("3.2", f"typePLV_change_0.8_to_1.0_{fr:g}Hz",
              "; ".join(f"{k} {v:+.2f}" for k, v in dl.items()))
        f8 = scaled(d, "TIS", 0.8, fr).frac_cycles_2plus.mean()
        f1 = scaled(d, "TIS", 1.0, fr).frac_cycles_2plus.mean()
        n.add("3.2", f"frac_2plus_0.8_1.0_{fr:g}Hz", f"{f8:.2f} -> {f1:.2f}")
        a = by_cell(scaled(d, "TIS", 1.0, fr), "plv") - by_cell(scaled(d, "TIS", 0.8, fr), "plv")
        b_ = by_cell(scaled(d, "TIS", 1.0, fr), "frac_cycles_2plus") - by_cell(scaled(d, "TIS", 0.8, fr), "frac_cycles_2plus")
        r, lo, hi, k = ca.pearson_ci(a.values, b_.reindex(a.index).values)
        n.add("3.2", f"r_dPLV_dfrac2plus_{fr:g}Hz", f"{r:.2f} (95% CI {lo:.2f} to {hi:.2f}), n = {k}")

    # 3.3 matched fields
    for fr in (5.0, 10.0, 30.0):
        for E in ca.MATCHED_FIELDS:
            n.add("3.3", f"PLV_{E}Vm_{fr:g}Hz", "; ".join(f"{k} {v:.2f}" for k, v in matched("plv", fr, E).items() if np.isfinite(v)))
            n.add("3.3", f"drate_{E}Vm_{fr:g}Hz", "; ".join(f"{k} {v:.1f}" for k, v in matched("delta_rate_hz", fr, E).items() if np.isfinite(v)))
            n.add("3.3", f"vm_{E}Vm_{fr:g}Hz", "; ".join(f"{k} {v:.2f}" for k, v in matched("vm_mV", fr, E).items() if np.isfinite(v)))
    bt = base(d, 5.0).groupby("cell_type").plv.mean()
    n.add("3.3", "baseline_PLV_types_5Hz", type_range(bt))
    for m in MULTS:
        for fr in (5.0, 30.0):
            q = scaled(d, "TIS", m, fr)
            n.add("3.3", f"typePLV_{m:g}x_{fr:g}Hz", "; ".join(f"{k} {v:.2f}" for k, v in q.groupby("cell_type").plv.mean().reindex(ca.TYPE_ORDER).items()))
    q = scaled(d, "TIS", 0.25, 5.0)
    k = q.assign(c=q.plv > 0.2).groupby("cell_type").c.agg(lambda x: f"{x.sum()}/{len(x)}")
    n.add("3.3", "neurons_PLV_above_0.2_at_0.25x_5Hz", "; ".join(f"{a} {b}" for a, b in k.reindex(ca.TYPE_ORDER).items()),
          "PLV > 0.2 (twice the reference level)")
    for fr in (5.0, 30.0):
        q = scaled(d, "TIS", 0.8, fr)
        tp = q.groupby("cell_type").preferred_phase_rad.apply(circ_mean_deg)
        n.add("3.3", f"type_phase_0.8x_{fr:g}Hz", f"{tp.min():+.0f} to {tp.max():+.0f}")

    # 3.4-3.5 onset
    o = onsets[onsets.cell_id.isin(study)]
    for fr in TARGETS:
        q = o[o.target_hz == fr]
        ok = q.dropna(subset=["onset_field"])
        n.add("3.4", f"onset_reached_{fr:g}Hz", f"{len(ok)}/{len(q)}")
        tmn = ok.groupby("cell_type").onset_field.mean()
        n.add("3.4", f"onset_type_means_{fr:g}Hz", "; ".join(f"{k} {v:.1f}" for k, v in tmn.sort_values().items()))
        if len(ok) > 3:
            r, lo, hi, k = ca.pearson_ci(ok.threshold.values, ok.onset_fraction.values)
            s_, slo, shi = ca.slope_ci(np.log(ok.threshold.values), np.log(ok.onset_field.values))
            n.add("3.4", f"onset_fraction_{fr:g}Hz", f"{ok.onset_fraction.mean():.2f} +/- {ok.onset_fraction.std(ddof=1):.2f}; "
                  f"r = {r:.2f} (95% CI {lo:.2f} to {hi:.2f}); slope {s_:.2f} (95% CI {slo:.2f} to {shi:.2f}); n = {k}")
            n.add("3.4", f"onset_mean_field_{fr:g}Hz", round(ok.onset_field.mean(), 1))
        tf = ok.groupby("cell_type").onset_fraction.agg(["mean", "count"])
        tf = tf[tf["count"] >= ca.MIN_CELLS]["mean"]
        n.add("3.4", f"onset_fraction_type_means_{fr:g}Hz", "; ".join(f"{k} {v:.2f}" for k, v in tf.sort_values().items()))
        between = ((ok.onset_fraction > 0.25) & (ok.onset_fraction <= 0.5)).sum()
        n.add("3.4", f"onsets_between_0.25_0.5x_{fr:g}Hz", f"{between}/{len(ok)}")
        n.add("3.4", f"onsets_below_0.25x_{fr:g}Hz", f"{(ok.onset_fraction <= 0.25).sum()}/{len(ok)}",
              "onset between the highest fixed field and 0.25x, where nothing was simulated")
        miss = q[q.onset_field.isna()].groupby("cell_type").size()
        n.add("3.4", f"not_reached_by_type_{fr:g}Hz", "; ".join(f"{k} {v}" for k, v in miss.items()))
    o5 = o[o.target_hz == 5.0].set_index("cell_id").onset_field
    o30 = o[o.target_hz == 30.0].set_index("cell_id").onset_field.dropna()
    n.add("3.5", "onset_same_neurons_5Hz_vs_30Hz", f"{o5.reindex(o30.index).mean():.1f} vs {o30.mean():.1f} V/m (n = {len(o30)})")
    n.add("3.4", "min_single_neuron_onset", f"{o.onset_field.min():.1f}")
    r100 = (matched("plv", 5.0, 100) / matched("plv", 30.0, 100)).dropna()
    n.add("3.5", "PLV_ratio_5_vs_30Hz_at_100Vm", type_range(r100))
    for fr in TARGETS:
        g = base(d, fr)
        n.add("3.5", f"baseline_cycles_{fr:g}Hz", f"empty {g.frac_cycles_0.mean():.2f}; >=2 {g.frac_cycles_2plus.mean():.2f}; "
              f"spikes/active {g.spikes_per_active_cycle.mean():.2f}")
    n.add("3.5", "frac_2plus_0.8x_30Hz", f"TIS {scaled(d, 'TIS', 0.8, 30.0).frac_cycles_2plus.mean():.2f}, "
          f"HFS {scaled(d, 'HFS', 0.8, 30.0).frac_cycles_2plus.mean():.2f}")
    v100 = (matched("vm_mV", 30.0, 100) / matched("vm_mV", 5.0, 100)).dropna()
    n.add("3.5", "vm_ratio_30_vs_5Hz_at_100Vm", "; ".join(f"{k} {v:.2f}" for k, v in v100.items()))
    q = d[(d.condition == "TIS") & d.scaled]
    prod = q.rate_hz * q.plv
    n.add("3.5", "spearman_vm_rate_x_plv_all", round(stats.spearmanr(q.vm_mV, prod)[0], 2))
    within = [stats.spearmanr(g.vm_mV, g.rate_hz * g.plv)[0] for _, g in q.groupby("multiplier")]
    n.add("3.5", "spearman_vm_rate_x_plv_within_amplitude", f"{min(within):.2f}-{max(within):.2f}")
    for fr in TARGETS:
        g = scaled(d, "TIS", 0.8, fr)
        n.add("4.4", f"rate_x_PLV_0.8x_{fr:g}Hz", round((g.rate_hz * g.plv).mean(), 1), "mean of per-neuron products")

    # 3.6 fixed fields
    peaks = sorted(config.FIXED_TIS_PEAKS_V_PER_M)
    bb = base(d).set_index(["cell_id", "target_hz"])
    for p in peaks:
        for cond in ("TIS", "HFS"):
            q = fixed(d, cond, p).set_index(["cell_id", "target_hz"])
            dn = q.n_spikes_total - bb.n_spikes_total.reindex(q.index)
            n.add("3.6", f"spike_count_changed_{cond}_{p:g}", f"{(dn != 0).sum()}/{len(dn)}; added in {(dn > 0).sum()}; "
                  f"max |diff| {dn.abs().max()}")
            drate = q.rate_hz - bb.rate_hz.reindex(q.index)
            n.add("3.6", f"max_neuron_rate_change_{cond}_{p:g}", round(drate.abs().max(), 3))
            for col, lab in (("plv", "PLV"), ("ppc", "PPC"), ("rate_hz", "rate"), ("vm_mV", "Vm")):
                ch = (q[col] - bb[col].reindex(q.index)).groupby(q.cell_type).mean()
                n.add("3.6", f"max_abs_typemean_change_{lab}_{cond}_{p:g}", round(ch.abs().max(), 4))
            for fr in TARGETS:
                qq = q.xs(fr, level="target_hz")
                n.add("3.6", f"d_rate_{cond}_{p:g}_{fr:g}Hz", round((qq.rate_hz - bb.xs(fr, level="target_hz").rate_hz.reindex(qq.index)).mean(), 3))
    ref = None
    lowq = fixed(d, "TIS", peaks[0]).set_index(["cell_id", "target_hz"])
    ref = float((lowq.ppc - bb.ppc.reindex(lowq.index)).abs().max())
    n.add("2.7", "ppc_reference_lowest_field", round(ref, 4), "largest |dPPC| between baseline and TIS at the lowest fixed field")
    tq = fixed(d, "TIS", peaks[-1]).set_index(["cell_id", "target_hz"])
    hq = fixed(d, "HFS", peaks[-1]).set_index(["cell_id", "target_hz"])
    for fr in TARGETS:
        dt = (tq.ppc - bb.ppc.reindex(tq.index)).xs(fr, level="target_hz")
        dh = (hq.ppc - bb.ppc.reindex(hq.index)).xs(fr, level="target_hz")
        n.add("3.6", f"PPC_rise_fall_TIS_{peaks[-1]:g}_{fr:g}Hz", f"rise {(dt > ref).sum()}, fall {(dt < -ref).sum()} of {len(dt)}")
        n.add("3.6", f"PPC_rise_fall_HFS_{peaks[-1]:g}_{fr:g}Hz", f"rise {(dh > ref).sum()}, fall {(dh < -ref).sum()}")
        bq = bb.xs(fr, level="target_hz")
        n.add("3.6", f"mean_PPC_base_to_TIS_{peaks[-1]:g}_{fr:g}Hz", f"{bq.ppc.mean():.4f} -> {tq.xs(fr, level='target_hz').ppc.mean():.4f}")
        n.add("3.6", f"mean_PLV_base_to_TIS_{peaks[-1]:g}_{fr:g}Hz", f"{bq.plv.mean():.4f} -> {tq.xs(fr, level='target_hz').plv.mean():.4f}")
        n.add("3.6", f"mean_dPPC_HFS_{peaks[-1]:g}_{fr:g}Hz", round(dh.mean(), 4))
        big_t = (dt.abs() > 0.01)
        big_h = (dh.abs() > 0.01)
        n.add("3.6", f"changes_above_0.01_{fr:g}Hz", f"TIS rises {((dt > 0.01)).sum()} falls {((dt < -0.01)).sum()}; "
              f"HFS rises {((dh > 0.01)).sum()} falls {((dh < -0.01)).sum()}")
        tt = (tq.ppc - bb.ppc.reindex(tq.index)).xs(fr, level="target_hz").groupby(lambda c: config.cell_type(c)).mean()
        n.add("3.6", f"typemean_dPPC_TIS_{peaks[-1]:g}_{fr:g}Hz", "; ".join(f"{k} {v:+.4f}" for k, v in tt.reindex(ca.TYPE_ORDER).items()))
        th = dh.groupby(lambda c: config.cell_type(c)).mean()
        n.add("3.6", f"max_typemean_dPPC_HFS_{peaks[-1]:g}_{fr:g}Hz", round(th.abs().max(), 4))
        top3 = dt.sort_values(ascending=False).head(3)
        n.add("3.6", f"largest_dPPC_TIS_{peaks[-1]:g}_{fr:g}Hz",
              "; ".join(f"cell {c} ({config.cell_type(c)}) {v:+.4f} (HFS {dh.get(c, np.nan):+.4f})" for c, v in top3.items()))
    for fr in (5.0,):
        q = scaled(d, "TIS", 0.25, fr).groupby("cell_type").plv.mean()
        h = scaled(d, "HFS", 0.25, fr).groupby("cell_type").plv.mean()
        n.add("3.6", f"typePLV_0.25x_{fr:g}Hz", f"TIS {q.min():.2f}-{q.max():.2f}; HFS {h.min():.2f}-{h.max():.2f}")

    # 4.x
    g = scaled(d, "TIS", 0.8, 5.0)
    n.add("4.6", "max_rate_0.8x_5Hz", f"{g.loc[g.rate_hz.idxmax(), 'cell_type']} {base(d, 5.0).set_index('cell_id').rate_hz[g.loc[g.rate_hz.idxmax(), 'cell_id']]:.1f} -> {g.rate_hz.max():.1f} Hz")
    tmr = g.groupby("cell_type").apply(lambda x: (x.rate_hz / x.base_rate_hz).mean())
    n.add("4.0", "rate_ratio_0.8x_5Hz_type_means", type_range(tmr))
    n.add("4.3", "min_typePLV_0.8x_5Hz", type_range(g.groupby("cell_type").plv.mean()))
    return n.frame()
