"""Cell-level analyses (Methods 2.7): matched absolute fields, locking onset, group summaries."""
import numpy as np
import pandas as pd
from scipy import stats

import config

TYPE_ORDER = ["L1 NGC-DA", "L2/3 ChC", "L2/3 LBC", "L2/3 PC", "L4 LBC", "L5 TTPC1", "L5 TTPC2", "L6 TPC (L4)"]
PYRAMIDAL = ["L2/3 PC", "L5 TTPC1", "L5 TTPC2", "L6 TPC (L4)"]
INTERNEURON = ["L1 NGC-DA", "L2/3 ChC", "L2/3 LBC", "L4 LBC"]
MATCHED_FIELDS = [50, 100, 150, 200, 250]
MIN_CELLS = 3
ONSET_PLV = 0.5


def records_path():
    own = config.RESULTS_DIR / "records.csv"
    return own if own.exists() else config.DATA_DIR / "published" / "records.csv"


def phases_path():
    own = config.RESULTS_DIR / "spike_phases.npz"
    return own if own.exists() else config.DATA_DIR / "published" / "spike_phases.npz"


def thresholds():
    """Activation threshold of each cell as a TIS peak field (V/m)."""
    t = pd.read_csv(config.THRESHOLDS_CSV)
    t = t[t.myelin.astype(str) == "True"]
    return 2.0 * t.set_index("cell_id")["amp_threshold"]


def load_records(include_excluded=False):
    d = pd.read_csv(records_path())
    d = d[d.target_hz.isin(config.TARGET_RATES_HZ)]
    if not include_excluded:
        d = d[~d.excluded]
    d = d.copy()
    d["threshold_V_per_m"] = d.cell_id.map(thresholds())
    d["scaled"] = d.multiplier.notna()
    d["vm_mV"] = d[config.FIG_VM_MEASURE]
    return d


def mean_ci(x):
    """Mean and 95 % t-based confidence interval of the mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, n


def tis_curve(g):
    """One cell and target rate: TIS outcomes on the absolute-field axis, baseline at 0 V/m."""
    base = g[g.condition == "baseline"]
    tis = g[g.condition == "TIS"]
    cur = pd.concat([base.assign(tis_peak_V_per_m=0.0), tis]).sort_values("tis_peak_V_per_m")
    thr = g.threshold_V_per_m.iloc[0]
    return cur[cur.tis_peak_V_per_m <= thr * 1.001]  # folder amplitudes are rounded to 0.01 V/m


def outcome(cur, measure):
    if measure == "delta_rate_hz":
        return (cur.rate_hz - cur.rate_hz[cur.tis_peak_V_per_m == 0].iloc[0]).to_numpy(float)
    return cur[measure].to_numpy(float)


def matched_fields(d, measures=("plv", "ppc", "delta_rate_hz", "vm_mV"), fields=MATCHED_FIELDS):
    """Each cell's TIS outcome linearly interpolated at matched fields at or below its threshold."""
    rows = []
    for (cid, ctype, fr), g in d.groupby(["cell_id", "cell_type", "target_hz"]):
        cur = tis_curve(g)
        x = cur.tis_peak_V_per_m.to_numpy(float)
        thr = g.threshold_V_per_m.iloc[0]
        for m in measures:
            y = outcome(cur, m)
            for E in fields:
                if E <= thr:
                    rows.append(dict(cell_id=cid, cell_type=ctype, target_hz=fr, measure=m, field=E,
                                     value=float(np.interp(E, x, y))))
    return pd.DataFrame(rows)


def type_means(per_cell, by=("measure", "target_hz", "cell_type", "field"), min_cells=MIN_CELLS):
    g = per_cell.groupby(list(by)).value.agg(["mean", "count"]).reset_index()
    g.loc[g["count"] < min_cells, "mean"] = np.nan
    return g


def onset_field(x, y, level=ONSET_PLV):
    """Lowest field at which the piecewise-linear PLV curve reaches level; NaN if it does not."""
    for i in range(1, len(x)):
        if y[i - 1] < level <= y[i]:
            return float(x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return np.nan


def onsets(d):
    rows = []
    for (cid, ctype, fr), g in d.groupby(["cell_id", "cell_type", "target_hz"]):
        cur = tis_curve(g)
        thr = g.threshold_V_per_m.iloc[0]
        on = onset_field(cur.tis_peak_V_per_m.to_numpy(float), cur.plv.to_numpy(float))
        rows.append(dict(cell_id=cid, cell_type=ctype, target_hz=fr, threshold=thr,
                         onset_field=on, onset_fraction=on / thr))
    return pd.DataFrame(rows)


def pearson_ci(x, y):
    """Pearson r with a 95 % CI from the Fisher z transform."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[ok], np.asarray(y)[ok]
    r = stats.pearsonr(x, y)[0]
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    return r, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), len(x)


def slope_ci(x, y):
    """OLS slope with a 95 % t-based CI."""
    ok = np.isfinite(x) & np.isfinite(y)
    res = stats.linregress(np.asarray(x)[ok], np.asarray(y)[ok])
    h = stats.t.ppf(0.975, ok.sum() - 2) * res.stderr
    return res.slope, res.slope - h, res.slope + h
