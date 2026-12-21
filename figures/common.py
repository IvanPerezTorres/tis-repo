"""Shared style and helpers for the manuscript figures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from tis import cell_analysis as ca  # noqa: E402

COND_COLOR = {"TIS": "#D55E00", "HFS": "#0072B2", "baseline": "0.45"}
TARGET_COLOR = {5.0: "#1b9e77", 10.0: "#7570b3", 30.0: "#e7298a"}
TYPE_COLOR = dict(zip(ca.TYPE_ORDER, ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#D55E00", "#8C564B", "#000000"]))
MULTS = [0.25, 0.5, 0.8, 1.0]
TARGETS = [float(t) for t in config.TARGET_RATES_HZ]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "pdf.fonttype": 42})


def save(fig, name):
    out = config.RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in config.FIG_FORMATS:
        fig.savefig(out / f"{name}.{ext}", dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"{name} -> {out}")


def is_pyramidal(cell_type):
    return cell_type in ca.PYRAMIDAL


def matrix(d, condition, measure, mults=MULTS):
    """Neurons x amplitudes matrix of a measure under one condition (threshold-scaled runs)."""
    s = d[(d.condition == condition) & d.scaled]
    return s.pivot_table(index="cell_id", columns="multiplier", values=measure).reindex(columns=mults)


def band(ax, x, Y, color, label=None, marker="o", ls="-"):
    """Mean across neurons with a shaded 95 % CI band."""
    stats_ = [ca.mean_ci(Y[:, j]) for j in range(Y.shape[1])]
    m = np.array([s[0] for s in stats_])
    lo = np.array([s[1] for s in stats_])
    hi = np.array([s[2] for s in stats_])
    ax.fill_between(x, lo, hi, color=color, alpha=0.2, lw=0)
    ax.plot(x, m, color=color, marker=marker, ms=3.5, lw=1.4, ls=ls, label=label)
    return m


def field_axis(ax):
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.4)
    ax.set_xlim(-0.1, 420)
    fixed = config.FIXED_TIS_PEAKS_V_PER_M
    ticks = [0] + [f for f in fixed] + [100, 400]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.axvspan(min(fixed), max(fixed), color="0.92", zorder=0, lw=0)
