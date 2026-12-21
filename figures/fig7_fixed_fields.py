"""Figure 7: changes under TIS at the fixed fields (config.FIXED_TIS_PEAKS_V_PER_M) in each neuron type."""
import numpy as np

from common import TARGETS, TYPE_COLOR, ca, config, plt, save

ROWS = [("plv", "Δ PLV"), ("ppc", "Δ PPC"), ("rate_hz", "Δ firing rate (Hz)"), ("vm_mV", "Δ 20 Hz Vm (mV)")]
FIXED = config.FIXED_TIS_PEAKS_V_PER_M


def main():
    d = ca.load_records()
    fig, axes = plt.subplots(len(ROWS), len(TARGETS), figsize=(7.2, 8.4), sharex=True)
    x = np.arange(len(FIXED))
    for j, fr in enumerate(TARGETS):
        q = d[d.target_hz == fr]
        base = q[q.condition == "baseline"].set_index("cell_id")
        tis = q[(q.condition == "TIS") & ~q.scaled]
        for i, (col, label) in enumerate(ROWS):
            ax = axes[i, j]
            for ct in ca.TYPE_ORDER:
                ys = []
                for f in FIXED:
                    r = tis[(tis.cell_type == ct) & np.isclose(tis.tis_peak_V_per_m, f)].set_index("cell_id")
                    ys.append((r[col] - base[col].reindex(r.index)).mean())
                ax.plot(x, ys, marker="o", ms=3, lw=1, color=TYPE_COLOR[ct], label=ct)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{f:g}" for f in FIXED])
            if i == 0:
                ax.set_title(f"{fr:g} Hz target")
            if j == 0:
                ax.set_ylabel(label)
            if i == len(ROWS) - 1:
                ax.set_xlabel("TIS peak field (V/m)")
    for i in range(len(ROWS)):
        lo = min(a.get_ylim()[0] for a in axes[i])
        hi = max(a.get_ylim()[1] for a in axes[i])
        for a in axes[i]:
            a.set_ylim(lo, hi)
        axes[i, 0].text(-0.38, 1.02, "ABCD"[i], transform=axes[i, 0].transAxes, fontsize=11, weight="bold")
    axes[0, -1].legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "figure7_fixed_fields")


if __name__ == "__main__":
    main()
