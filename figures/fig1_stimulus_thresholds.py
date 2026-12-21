"""Figure 1: TIS and RMS-matched HFS waveforms; activation thresholds and the fields tested."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import TYPE_COLOR, ca, config, is_pyramidal, plt, save
from tis import stimulus

ORDER = ["L1 NGC-DA", "L2/3 ChC", "L2/3 LBC", "L4 LBC", "L2/3 PC", "L5 TTPC1", "L5 TTPC2", "L6 TPC (L4)"]
TIS_COLOR, HFS_COLOR = "#D55E00", "#0072B2"
YTICKS = [-2, -np.sqrt(2), 0, np.sqrt(2), 2]
YLABELS = ["−2A", "−√2A", "0", "√2A", "2A"]


def panel_waveforms(ax_tis, ax_hfs):
    t = np.arange(0, 100.0, 0.001)                      # two beat cycles, 1 us steps (ms)
    env = 2 * np.abs(np.cos(np.pi * (config.F2_HZ - config.F1_HZ) * t * 1e-3))
    ax_tis.plot(t, stimulus.tis(t, 1.0), color="0.75", lw=0.3)
    ax_tis.plot(t, env, color=TIS_COLOR, lw=1.3)
    ax_tis.plot(t, -env, color=TIS_COLOR, lw=1.3)
    ax_tis.set_title("TIS: 2000 + 2020 Hz, 20 Hz envelope", loc="left")
    ax_hfs.plot(t, stimulus.hfs(t, 1.0), color="0.75", lw=0.3)
    for s in (1, -1):
        ax_hfs.axhline(s * np.sqrt(2), color=HFS_COLOR, lw=1.3)
    ax_hfs.set_title("HFS: 2000 Hz, RMS-matched", loc="left")
    for ax in (ax_tis, ax_hfs):
        ax.set_xlim(0, 100)
        ax.set_ylim(-2.3, 2.3)
        ax.set_yticks(YTICKS)
        ax.set_yticklabels(YLABELS)
        ax.set_ylabel("Field")
    ax_tis.set_xticklabels([])
    ax_hfs.set_xlabel("Time (ms)")


def panel_thresholds(ax):
    thr = ca.thresholds()
    ids = [c for c in config.STUDY_CELL_IDS if c not in config.EXCLUDED_FROM_ANALYSIS]
    fixed = config.FIXED_TIS_PEAKS_V_PER_M
    ax.axvspan(min(fixed), max(fixed), facecolor="0.92", edgecolor="0.75", hatch="....", lw=0, zorder=0)
    for f in fixed:
        ax.axvline(f, color="0.45", ls=":", lw=0.7, zorder=1)
    for i, ct in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        v = np.array([thr[c] for c in ids if config.cell_type(c) == ct])
        m = v.mean()
        col = TYPE_COLOR[ct]
        ls = "-" if is_pyramidal(ct) else "--"
        ax.plot([0.25 * m, m], [y, y], ls=ls, color=col, lw=1.2, zorder=2)
        ax.plot([0.25 * m, 0.5 * m, 0.8 * m], [y] * 3, "o", mfc="white", mec=col, mew=1.5, ms=7, zorder=3)
        ax.scatter(v, [y] * len(v), s=10, color=col, zorder=4)
        ax.plot([m, m], [y - 0.32, y + 0.32], color="k", lw=2.5, zorder=5)
        ax.text(m + 4, y + 0.2, f"{m:.0f}", fontsize=7, weight="bold", va="bottom")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER[::-1])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlim(0, 380)
    ax.set_xlabel("TIS peak amplitude (V/m)")
    ax.text(max(fixed) + 4, len(ORDER) - 0.55, "dotted lines: " + ", ".join(f"{f:g}" for f in fixed[:-1])
            + f" and {fixed[-1]:g} V/m", fontsize=6.5, color="0.35", va="center")
    handles = [Line2D([], [], marker="o", ls="", color="0.4", ms=3.5, label="threshold of each neuron"),
               Line2D([], [], color="k", lw=2.5, label="type-mean threshold (1.0×)"),
               Line2D([], [], marker="o", ls="", mfc="white", mec="0.4", mew=1.5, ms=6, label="0.25×, 0.5×, 0.8× (type mean)"),
               Patch(facecolor="0.92", edgecolor="0.75", hatch="....", lw=0, label=f"fixed fields ({min(fixed):g}–{max(fixed):g} V/m)")]
    ax.legend(handles=handles, ncol=4, fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
              handletextpad=0.3, columnspacing=1.0)


def main():
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 0.28, 2.2], hspace=0.45)
    ax_tis, ax_hfs = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    panel_waveforms(ax_tis, ax_hfs)
    ax_b = fig.add_subplot(gs[3])
    panel_thresholds(ax_b)
    for ax, label in ((ax_tis, "A"), (ax_b, "B")):
        fig.text(0.03, ax.get_position().y1 + 0.035, label, fontsize=11, weight="bold")
    save(fig, "figure1_stimulus_thresholds")


if __name__ == "__main__":
    main()
